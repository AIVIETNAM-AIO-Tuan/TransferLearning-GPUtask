# -*- coding: utf-8 -*-
"""Gộp hộp theo bác sĩ cho bài toán phát hiện tổn thương trên VinDr-CXR (ArrE R6 §2A.3):
  - Khử dòng trùng tuyệt đối của cùng một bác sĩ.
  - Phân cụm liên kết đầy đủ (complete-linkage) với ràng buộc tập bác sĩ rời nhau và mọi cặp bắc qua hai cụm có IoU >= ngưỡng.
  - Thứ tự gộp hoàn toàn tất định và bất biến khi xáo trộn dòng đầu vào.
  - Cụm >= 2 bác sĩ -> 1 instance dương (hộp đại diện = trung vị từng toạ độ); cụm 1 bác sĩ -> vùng chưa chắc chắn (singleton).
  - Tập test đồng thuận đi thẳng qua không gộp lần hai."""
import numpy as np

from . import config as C


def pairwise_iou_matrix(a, b):
    '''a [M, 4], b [N, 4] dạng xyxy liên tục -> ma trận IoU [M, N] float64.'''
    a = np.asarray(a, dtype='float64').reshape(-1, 4)
    b = np.asarray(b, dtype='float64').reshape(-1, 4)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype='float64')
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def _canonical_box_key(item):
    return (str(item['rad_id']), round(float(item['box'][0]), 9), round(float(item['box'][1]), 9),
            round(float(item['box'][2]), 9), round(float(item['box'][3]), 9))


def fuse_image_class_boxes(raw_items, iou_thr=C.FUSION_IOU_MAIN):
    '''Gộp danh sách hộp của một (image_id, class_name) trên train/val (§2A.3 mục 1–2).
       raw_items: iterable của dict(rad_id=str, box=[x1, y1, x2, y2]).
       Trả về dict(instances, singletons, clusters, n_raw, n_dedup, n_exact_dup_removed, n_same_reader_multi).'''
    # 1. Sắp xếp chuẩn tắc và khử dòng trùng tuyệt đối của cùng một bác sĩ
    canon_sorted = sorted(
        [dict(rad_id=str(it['rad_id']), box=np.asarray(it['box'], dtype='float64').reshape(4)) for it in raw_items],
        key=_canonical_box_key,
    )
    dedup = []
    seen_exact = set()
    for it in canon_sorted:
        k = _canonical_box_key(it)
        if k in seen_exact:
            continue
        seen_exact.add(k)
        dedup.append(it)
    n_exact_dup = len(canon_sorted) - len(dedup)

    # Đếm bác sĩ vẽ >= 2 ổ trên cùng phim
    by_reader = {}
    for it in dedup:
        by_reader[it['rad_id']] = by_reader.get(it['rad_id'], 0) + 1
    n_same_reader_multi = sum(1 for c in by_reader.values() if c >= 2)

    m = len(dedup)
    if m == 0:
        return dict(
            instances=np.zeros((0, 4), dtype='float64'),
            instance_support=[],
            singletons=np.zeros((0, 4), dtype='float64'),
            singleton_readers=[],
            clusters=[],
            within_cluster_ious=[],
            n_raw=0, n_dedup=0, n_exact_dup_removed=0, n_same_reader_multi=0,
        )

    boxes = np.stack([it['box'] for it in dedup], axis=0)
    iou_mat = pairwise_iou_matrix(boxes, boxes)
    # Mỗi cụm giữ danh sách chỉ số tăng dần của dedup (đã chuẩn tắc!)
    clusters = [[idx] for idx in range(m)]
    thr = float(iou_thr)

    while len(clusters) >= 2:
        best_pair = None
        best_iou = -1.0
        best_tie_key = None
        nc = len(clusters)
        for a in range(nc):
            ca = clusters[a]
            ra = {dedup[i]['rad_id'] for i in ca}
            for b in range(a + 1, nc):
                cb = clusters[b]
                rb = {dedup[j]['rad_id'] for j in cb}
                if ra & rb:
                    continue
                min_iou = float(iou_mat[np.ix_(ca, cb)].min())
                if min_iou < thr:
                    continue
                ka = tuple(_canonical_box_key(dedup[i]) for i in ca)
                kb = tuple(_canonical_box_key(dedup[j]) for j in cb)
                tie_key = (ka, kb) if ka <= kb else (kb, ka)
                if (best_pair is None
                        or min_iou > best_iou + 1e-12
                        or (abs(min_iou - best_iou) <= 1e-12 and tie_key < best_tie_key)):
                    best_pair = (a, b)
                    best_iou = min_iou
                    best_tie_key = tie_key
        if best_pair is None:
            break
        a, b = best_pair
        merged = sorted(clusters[a] + clusters[b])
        clusters = [clusters[k] for k in range(nc) if k not in (a, b)] + [merged]
        clusters.sort(key=lambda cl: tuple(_canonical_box_key(dedup[i]) for i in cl))

    instances = []
    instance_support = []
    singletons = []
    singleton_readers = []
    cluster_records = []
    within_ious = []

    for cl in clusters:
        cl_boxes = boxes[cl]
        cl_readers = [dedup[i]['rad_id'] for i in cl]
        rep = np.median(cl_boxes, axis=0)
        assert rep[2] > rep[0] and rep[3] > rep[1], f'hop trung vi suy bien: {rep.tolist()} -> DUNG'
        pair_ious = []
        for u_idx in range(len(cl)):
            for v_idx in range(u_idx + 1, len(cl)):
                pair_ious.append(float(iou_mat[cl[u_idx], cl[v_idx]]))
        within_ious.extend(pair_ious)
        if len(cl) >= 2:
            instances.append(rep)
            instance_support.append(len(cl))
        else:
            singletons.append(cl_boxes[0])
            singleton_readers.append(cl_readers[0])
        cluster_records.append(dict(
            support=len(cl),
            readers=sorted(cl_readers),
            box=rep.tolist(),
            pair_ious=pair_ious,
        ))

    return dict(
        instances=(np.stack(instances, axis=0) if instances else np.zeros((0, 4), dtype='float64')),
        instance_support=instance_support,
        singletons=(np.stack(singletons, axis=0) if singletons else np.zeros((0, 4), dtype='float64')),
        singleton_readers=singleton_readers,
        clusters=cluster_records,
        within_cluster_ious=within_ious,
        n_raw=len(canon_sorted),
        n_dedup=m,
        n_exact_dup_removed=n_exact_dup,
        n_same_reader_multi=n_same_reader_multi,
    )


def pass_through_test_consensus(consensus_boxes_518):
    '''Tập test hội chẩn chính thức (§2A.3 mục 2 & 4): giữ nguyên từng bbox hội chẩn, kể cả nhiều ổ, tuyệt đối KHÔNG gộp lần hai.'''
    b = np.asarray(consensus_boxes_518, dtype='float64').reshape(-1, 4) if len(consensus_boxes_518) else np.zeros((0, 4), dtype='float64')
    return dict(
        instances=b.copy(),
        instance_support=[5] * int(b.shape[0]),
        singletons=np.zeros((0, 4), dtype='float64'),
        singleton_readers=[],
        fused=False,
    )


def fuse_split_class(clean_boxes_df, image_ids_in_split, vote_ge2_images, class_name, iou_thr=C.FUSION_IOU_MAIN, patch=C.PATCH, grid=C.GRID):
    '''Áp luật gộp hộp cho một lớp trên toàn bộ danh sách ảnh của một split (fit hoặc val) và thống kê đầy đủ cho reader_agreement.csv.'''
    sub = clean_boxes_df[(clean_boxes_df['class_name'] == class_name) & (clean_boxes_df['image_id'].isin(set(image_ids_in_split)))]
    grouped = {}
    for row in sub.itertuples(index=False):
        grouped.setdefault(str(row.image_id), []).append(dict(
            rad_id=str(row.rad_id),
            box=[row.x1_518, row.y1_518, row.x2_518, row.y2_518],
        ))

    per_image = {}
    n_cl_1 = n_cl_2 = n_cl_3plus = 0
    n_raw_total = n_exact_dup_total = n_same_reader_multi_pairs = n_same_reader_multi_images = 0
    n_pos_images = n_singleton_only_images = n_clean_neg_images = 0
    n_vote_ge2_no_cluster = 0
    n_cell_collision_images = n_cell_collision_extra_boxes = 0
    all_within_ious = []
    all_instances_list = []
    all_instance_img_ids = []

    vote_set = set(vote_ge2_images)
    for iid in image_ids_in_split:
        items = grouped.get(iid, [])
        res = fuse_image_class_boxes(items, iou_thr=iou_thr)
        per_image[iid] = res
        n_raw_total += res['n_raw']
        n_exact_dup_total += res['n_exact_dup_removed']
        if res['n_same_reader_multi'] > 0:
            n_same_reader_multi_pairs += res['n_same_reader_multi']
            n_same_reader_multi_images += 1
        for sup in res['instance_support']:
            if sup == 2:
                n_cl_2 += 1
            elif sup >= 3:
                n_cl_3plus += 1
        n_cl_1 += len(res['singleton_readers'])
        all_within_ious.extend(res['within_cluster_ious'])

        inst = res['instances']
        sing = res['singletons']
        if inst.shape[0] > 0:
            n_pos_images += 1
            all_instances_list.append(inst)
            all_instance_img_ids.extend([iid] * int(inst.shape[0]))
            # Kiểm đụng ô tâm patch 37x37 giữa các instance dương trong cùng một phim
            cx = 0.5 * (inst[:, 0] + inst[:, 2])
            cy = 0.5 * (inst[:, 1] + inst[:, 3])
            cj = np.clip(np.floor(cx / float(patch)).astype('int64'), 0, int(grid) - 1)
            ci = np.clip(np.floor(cy / float(patch)).astype('int64'), 0, int(grid) - 1)
            cells = ci * int(grid) + cj
            uniq_cells = len(set(cells.tolist()))
            if uniq_cells < int(inst.shape[0]):
                n_cell_collision_images += 1
                n_cell_collision_extra_boxes += int(inst.shape[0]) - uniq_cells
        elif sing.shape[0] > 0:
            n_singleton_only_images += 1
            if iid in vote_set:
                n_vote_ge2_no_cluster += 1
        else:
            n_clean_neg_images += 1
            if iid in vote_set:
                n_vote_ge2_no_cluster += 1

    all_instances = np.concatenate(all_instances_list, axis=0) if all_instances_list else np.zeros((0, 4), dtype='float64')
    iou_arr = np.asarray(all_within_ious, dtype='float64')
    summary = dict(
        class_name=class_name,
        iou_threshold=float(iou_thr),
        n_images_total=len(image_ids_in_split),
        n_vote_ge2_images=len(vote_set & set(image_ids_in_split)),
        n_pos_images_fused=n_pos_images,
        n_singleton_only_images=n_singleton_only_images,
        n_clean_neg_images=n_clean_neg_images,
        n_vote_ge2_without_cluster_ge2=n_vote_ge2_no_cluster,
        n_raw_boxes=n_raw_total,
        n_exact_dup_removed=n_exact_dup_total,
        n_clusters_1_reader=n_cl_1,
        n_clusters_2_readers=n_cl_2,
        n_clusters_3plus_readers=n_cl_3plus,
        n_fused_instances=int(all_instances.shape[0]),
        n_same_reader_multi_pairs=n_same_reader_multi_pairs,
        n_same_reader_multi_images=n_same_reader_multi_images,
        n_cell_collision_images=n_cell_collision_images,
        n_cell_collision_extra_boxes=n_cell_collision_extra_boxes,
        pair_iou_min=(float(iou_arr.min()) if iou_arr.size else float('nan')),
        pair_iou_p10=(float(np.percentile(iou_arr, 10)) if iou_arr.size else float('nan')),
        pair_iou_p50=(float(np.percentile(iou_arr, 50)) if iou_arr.size else float('nan')),
        pair_iou_p90=(float(np.percentile(iou_arr, 90)) if iou_arr.size else float('nan')),
    )
    return dict(
        per_image=per_image,
        all_instances=all_instances,
        all_instance_image_ids=all_instance_img_ids,
        summary=summary,
    )
