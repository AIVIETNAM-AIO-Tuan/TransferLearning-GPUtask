# -*- coding: utf-8 -*-
"""Lõi biểu diễn lưới `37x37`, mã hoá / giải mã hộp liên tục, NMS tất định và bộ chấm phát hiện một lớp (ArrE R6 §2A.4, §2B.2–§2B.3):
  - Dùng chung một mặt nạ ô ứng viên, một hàm decode + NMS và một hàm chấm AP50 / AP75 / FROC cho cả sàn, oracle và đầu dò `Linear(768, 5)`.
  - Xử lý hoà điểm theo nhóm điểm (`score group`) trên toàn tập -> bất biến tuyệt đối khi xáo trộn thứ tự ảnh.
  - Trên `val` nội bộ: ưu tiên khớp GT dương (>= 2 bác sĩ); chưa khớp mà IoU >= ngưỡng với singleton (1 bác sĩ) thì bỏ khỏi cả TP lẫn FP.
  - Bootstrap theo ảnh (hoặc bệnh nhân nếu có khoá): mỗi lần rút lặp gán ID tạm độc lập cho bản sao và tính lại trọn vẹn đường PR / AP."""
import math
import numpy as np

from . import config as C
from . import fusion as FUS
from . import geometry as GEO


def candidate_mask(W, H, patch=C.PATCH, grid=C.GRID):
    '''Mặt nạ [grid, grid] bool: một ô (i, j) là ứng viên khi có diện tích giao DƯƠNG với trường ảnh thật [vx1, vy1, vx2, vy2].'''
    vf = GEO.valid_frame_518(W, H)
    edges = float(patch) * np.arange(int(grid) + 1, dtype='float64')
    x0, x1 = edges[:-1], edges[1:]
    y0, y1 = edges[:-1], edges[1:]
    ox = np.minimum(x1, vf[2]) - np.maximum(x0, vf[0]) > 0.0
    oy = np.minimum(y1, vf[3]) - np.maximum(y0, vf[1]) > 0.0
    return oy[:, None] & ox[None, :]


def encode_image_targets(gt_boxes_518, singleton_boxes_518, W, H, patch=C.PATCH, grid=C.GRID):
    '''Mã hoá đích trên lưới 37x37 cho một phim (§2B.2 mục 2–3):
       - Nếu nhiều instance dương cùng rơi tâm vào một ô: giữ hộp có tâm gần tâm ô nhất; hoà thì diện tích nhỏ hơn, rồi thứ tự toạ độ.
       - Ô ứng viên: 1 cho ô tâm đích; -1 (ignore) cho ô có tâm patch nằm trong bbox singleton HOẶC ô chứa tâm singleton; 0 cho ô âm còn lại.
         Nếu trùng ô, dương (+1) ưu tiên hơn ignore (-1). Ô ngoài trường ảnh thật mang -2 (không phải ứng viên).'''
    cand = candidate_mask(W, H, patch=patch, grid=grid)
    cls_map = np.where(cand, np.int8(0), np.int8(-2))
    reg_map = np.zeros((int(grid), int(grid), 4), dtype='float64')

    sings = np.asarray(singleton_boxes_518, dtype='float64').reshape(-1, 4) if len(singleton_boxes_518) else np.zeros((0, 4), dtype='float64')
    if sings.shape[0] > 0:
        centers_1d = 7.0 + float(patch) * np.arange(int(grid), dtype='float64')
        for sx1, sy1, sx2, sy2 in sings:
            mx = (centers_1d >= sx1) & (centers_1d <= sx2)
            my = (centers_1d >= sy1) & (centers_1d <= sy2)
            in_box = (my[:, None] & mx[None, :]) & cand
            cls_map[in_box] = np.int8(-1)
            scx, scy = 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)
            sj = int(np.clip(math.floor(scx / float(patch)), 0, int(grid) - 1))
            si = int(np.clip(math.floor(scy / float(patch)), 0, int(grid) - 1))
            if cand[si, sj]:
                cls_map[si, sj] = np.int8(-1)

    gts = np.asarray(gt_boxes_518, dtype='float64').reshape(-1, 4) if len(gt_boxes_518) else np.zeros((0, 4), dtype='float64')
    by_cell = {}
    for g_idx, (x1, y1, x2, y2) in enumerate(gts):
        bw, bh = x2 - x1, y2 - y1
        assert bw > 0.0 and bh > 0.0, f'GT suy bien khi encode: {(x1, y1, x2, y2)} -> DUNG'
        bx, by = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        j = int(np.clip(math.floor(bx / float(patch)), 0, int(grid) - 1))
        i = int(np.clip(math.floor(by / float(patch)), 0, int(grid) - 1))
        assert bool(cand[i, j]), f'tam GT ({bx:.2f},{by:.2f}) roi ngoai o ung vien -> DUNG'
        cx, cy = 7.0 + float(patch) * j, 7.0 + float(patch) * i
        dist2 = (bx - cx) ** 2 + (by - cy) ** 2
        area = bw * bh
        prio = (round(dist2, 12), round(area, 12), round(x1, 9), round(y1, 9), round(x2, 9), round(y2, 9))
        by_cell.setdefault((i, j), []).append((prio, g_idx, bx, by, bw, bh, cx, cy))

    kept_gt_indices = []
    dropped_collision_gt_indices = []
    for (i, j), items in sorted(by_cell.items()):
        items.sort(key=lambda t: t[0])
        win = items[0]
        _, g_idx, bx, by, bw, bh, cx, cy = win
        kept_gt_indices.append(int(g_idx))
        for lost in items[1:]:
            dropped_collision_gt_indices.append(int(lost[1]))
        cls_map[i, j] = np.int8(1)     # dương ưu tiên đè lên ignore (-1)
        reg_map[i, j, 0] = (bx - cx) / float(patch)
        reg_map[i, j, 1] = (by - cy) / float(patch)
        reg_map[i, j, 2] = math.log(bw / float(patch))
        reg_map[i, j, 3] = math.log(bh / float(patch))

    return dict(
        cand_mask=cand,
        cls_target=cls_map,
        reg_target=reg_map,
        kept_gt_indices=sorted(kept_gt_indices),
        dropped_collision_gt_indices=sorted(dropped_collision_gt_indices),
    )


def decode_and_nms(cand_mask, scores_or_logits, reg_pred, W, H, scores_are_probs=False,
                   nms_iou=C.NMS_IOU, max_dets=C.MAX_DETS_PER_IMAGE, patch=C.PATCH, grid=C.GRID):
    '''Giải mã các ô ứng viên thành hộp xyxy liên tục, clip vào trường ảnh thật, bỏ hộp diện tích <= 0,
       sắp theo (-score, cell_id theo hàng) và chạy NMS lớp ở ngưỡng IoU 0,50 (giữ tối đa 100 detection/ảnh).'''
    cand = np.asarray(cand_mask, dtype=bool).reshape(int(grid), int(grid))
    raw_s = np.asarray(scores_or_logits, dtype='float64').reshape(int(grid), int(grid))
    reg = np.asarray(reg_pred, dtype='float64').reshape(int(grid), int(grid), 4)
    vf = GEO.valid_frame_518(W, H)

    ys, xs = np.nonzero(cand)
    if ys.size == 0:
        return dict(boxes=np.zeros((0, 4), dtype='float64'), scores=np.zeros(0, dtype='float64'),
                    cell_ids=np.zeros(0, dtype='int64'), n_candidates=0, n_after_clip=0, n_suppressed_nms=0, n_dropped_topk=0)

    cell_ids = (ys * int(grid) + xs).astype('int64')
    s_vec = raw_s[ys, xs]
    if scores_are_probs:
        keep_pos = s_vec > 0.0
        ys, xs, cell_ids, s_vec = ys[keep_pos], xs[keep_pos], cell_ids[keep_pos], s_vec[keep_pos]
    else:
        # Sigmoid ổn định số học
        s_vec = np.where(s_vec >= 0.0, 1.0 / (1.0 + np.exp(-s_vec)), np.exp(s_vec) / (1.0 + np.exp(s_vec)))

    n_cand_active = int(s_vec.size)
    if n_cand_active == 0:
        return dict(boxes=np.zeros((0, 4), dtype='float64'), scores=np.zeros(0, dtype='float64'),
                    cell_ids=np.zeros(0, dtype='int64'), n_candidates=0, n_after_clip=0, n_suppressed_nms=0, n_dropped_topk=0)

    r_sub = reg[ys, xs]
    cx = 7.0 + float(patch) * xs.astype('float64')
    cy = 7.0 + float(patch) * ys.astype('float64')
    px = cx + float(patch) * r_sub[:, 0]
    py = cy + float(patch) * r_sub[:, 1]
    pw = float(patch) * np.exp(np.clip(r_sub[:, 2], -10.0, 6.0))
    ph = float(patch) * np.exp(np.clip(r_sub[:, 3], -10.0, 6.0))

    x1 = np.clip(px - 0.5 * pw, vf[0], vf[2])
    y1 = np.clip(py - 0.5 * ph, vf[1], vf[3])
    x2 = np.clip(px + 0.5 * pw, vf[0], vf[2])
    y2 = np.clip(py + 0.5 * ph, vf[1], vf[3])
    valid_area = (x2 > x1) & (y2 > y1)
    boxes = np.stack([x1[valid_area], y1[valid_area], x2[valid_area], y2[valid_area]], axis=-1)
    scores = s_vec[valid_area]
    cids = cell_ids[valid_area]
    n_after_clip = int(boxes.shape[0])
    if n_after_clip == 0:
        return dict(boxes=np.zeros((0, 4), dtype='float64'), scores=np.zeros(0, dtype='float64'),
                    cell_ids=np.zeros(0, dtype='int64'), n_candidates=n_cand_active, n_after_clip=0, n_suppressed_nms=0, n_dropped_topk=0)

    # Sắp giảm dần theo score; hoà điểm trong cùng ảnh -> ưu tiên cell_id theo hàng nhỏ hơn
    order = np.lexsort((cids, -scores))
    boxes = boxes[order]
    scores = scores[order]
    cids = cids[order]

    kept = []
    suppressed = np.zeros(n_after_clip, dtype=bool)
    iou_mat = FUS.pairwise_iou_matrix(boxes, boxes)
    thr = float(nms_iou)
    for idx in range(n_after_clip):
        if suppressed[idx]:
            continue
        kept.append(idx)
        suppressed[(idx + 1):] |= (iou_mat[idx, (idx + 1):] > thr)

    n_supp_nms = n_after_clip - len(kept)
    if max_dets is not None and len(kept) > int(max_dets):
        n_drop_topk = len(kept) - int(max_dets)
        kept = kept[:int(max_dets)]
    else:
        n_drop_topk = 0

    kept_idx = np.asarray(kept, dtype='int64')
    return dict(
        boxes=boxes[kept_idx],
        scores=scores[kept_idx],
        cell_ids=cids[kept_idx],
        n_candidates=n_cand_active,
        n_after_clip=n_after_clip,
        n_suppressed_nms=int(n_supp_nms),
        n_dropped_topk=int(n_drop_topk),
    )


def match_single_image(pred_boxes, pred_scores, gt_boxes, singleton_boxes=None, iou_thr=C.EVAL_IOU_50,
                       ignore_singletons=True, pred_tie_ids=None):
    '''Khớp dự đoán trong MỘT phim ở ngưỡng IoU `iou_thr`:
       - Sắp dự đoán theo (-score, pred_tie_ids hoặc thứ tự sẵn có).
       - Mỗi dự đoán chỉ khớp 1 GT chưa dùng có IoU cao nhất >= iou_thr (hoà IoU lấy chỉ số GT nhỏ hơn).
       - Nếu chưa khớp GT và `ignore_singletons=True` mà có singleton đạt IoU >= iou_thr -> đánh dấu ignore.
       - Còn lại -> FP (kể cả dự đoán trùng lặp vào cùng 1 GT đã khớp!).'''
    pb = np.asarray(pred_boxes, dtype='float64').reshape(-1, 4) if len(pred_boxes) else np.zeros((0, 4), dtype='float64')
    ps = np.asarray(pred_scores, dtype='float64').reshape(-1) if len(pred_scores) else np.zeros(0, dtype='float64')
    assert pb.shape[0] == ps.shape[0], (pb.shape, ps.shape)
    gb = np.asarray(gt_boxes, dtype='float64').reshape(-1, 4) if len(gt_boxes) else np.zeros((0, 4), dtype='float64')
    sb = np.asarray(singleton_boxes, dtype='float64').reshape(-1, 4) if (singleton_boxes is not None and len(singleton_boxes)) else np.zeros((0, 4), dtype='float64')

    n_p, n_g = int(pb.shape[0]), int(gb.shape[0])
    if n_p == 0:
        return dict(
            scores=np.zeros(0, dtype='float64'),
            is_tp=np.zeros(0, dtype=bool),
            is_fp=np.zeros(0, dtype=bool),
            is_ignore=np.zeros(0, dtype=bool),
            matched_gt=np.full(0, -1, dtype='int64'),
            gt_matched=np.zeros(n_g, dtype=bool),
        )

    ties = np.arange(n_p, dtype='int64') if pred_tie_ids is None else np.asarray(pred_tie_ids, dtype='int64').reshape(n_p)
    order = np.lexsort((ties, -ps))
    pb_s, ps_s = pb[order], ps[order]

    iou_pg = FUS.pairwise_iou_matrix(pb_s, gb) if n_g > 0 else np.zeros((n_p, 0), dtype='float64')
    iou_ps = FUS.pairwise_iou_matrix(pb_s, sb) if (ignore_singletons and sb.shape[0] > 0) else np.zeros((n_p, 0), dtype='float64')

    gt_used = np.zeros(n_g, dtype=bool)
    is_tp = np.zeros(n_p, dtype=bool)
    is_fp = np.zeros(n_p, dtype=bool)
    is_ig = np.zeros(n_p, dtype=bool)
    matched_gt = np.full(n_p, -1, dtype='int64')
    thr = float(iou_thr)

    for k in range(n_p):
        best_g = -1
        best_iou = thr - 1e-15
        for g in range(n_g):
            if gt_used[g]:
                continue
            val = float(iou_pg[k, g])
            if val >= thr and val > best_iou + 1e-15:
                best_iou = val
                best_g = g
        if best_g >= 0:
            gt_used[best_g] = True
            is_tp[k] = True
            matched_gt[k] = best_g
        elif iou_ps.shape[1] > 0 and float(iou_ps[k].max()) >= thr:
            is_ig[k] = True
        else:
            is_fp[k] = True

    return dict(
        scores=ps_s,
        is_tp=is_tp,
        is_fp=is_fp,
        is_ignore=is_ig,
        matched_gt=matched_gt,
        gt_matched=gt_used,
    )


def _ap101_and_froc_from_Arrays(scores, tp_weights, fp_weights, n_gt, n_images, recall_points=C.RECALL_POINTS):
    '''Tính AP 101 mốc nội suy kiểu COCO và Recall tại <= 1 FP/ảnh bằng cách gộp theo từng mức điểm duy nhất (score group).'''
    if float(n_gt) <= 0.0:
        return dict(ap=float('nan'), recall_at_1fp=float('nan'), max_recall=float('nan'), n_score_groups=0)
    mask = (tp_weights > 0.0) | (fp_weights > 0.0)
    s = scores[mask]
    tp = tp_weights[mask]
    fp = fp_weights[mask]
    if s.size == 0:
        return dict(ap=0.0, recall_at_1fp=0.0, max_recall=0.0, n_score_groups=0)

    # Gộp tất cả dự đoán có cùng mức điểm s trên toàn tập trước khi cộng dồn TP / FP
    neg_s = -s
    uniq_neg_s, inv = np.unique(neg_s, return_inverse=True)
    n_grp = int(uniq_neg_s.size)
    grp_tp = np.bincount(inv, weights=tp, minlength=n_grp)
    grp_fp = np.bincount(inv, weights=fp, minlength=n_grp)

    cum_tp = np.cumsum(grp_tp)
    cum_fp = np.cumsum(grp_fp)
    rec = cum_tp / float(n_gt)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # Envelope precision không tăng từ phải sang trái để nội suy nhanh tại 101 mốc recall 0.00..1.00
    prec_env = np.maximum.accumulate(prec[::-1])[::-1]
    r_grid = np.linspace(0.0, 1.0, int(recall_points))
    idx = np.searchsorted(rec, r_grid, side='left')
    ap_vals = np.where(idx < n_grp, prec_env[np.minimum(idx, n_grp - 1)], 0.0)
    ap = float(ap_vals.mean())

    fppi = cum_fp / max(float(n_images), 1.0)
    ok_1fp = fppi <= 1.0 + 1e-12
    rec_1fp = float(rec[ok_1fp].max()) if bool(ok_1fp.any()) else 0.0
    return dict(ap=ap, recall_at_1fp=rec_1fp, max_recall=float(rec[-1]), n_score_groups=n_grp)


def evaluate_detections(image_ids, gt_by_img, pred_by_img, singletons_by_img=None,
                        iou_thr=C.EVAL_IOU_50, ignore_singletons=True):
    '''Chấm phát hiện một lớp trên danh sách `image_ids` (gồm cả ảnh âm) -> AP, Recall@1FP/ảnh, và Recall theo 3 nhóm cạnh ngắn.'''
    n_images = len(image_ids)
    all_scores = []
    all_tp = []
    all_fp = []
    n_gt_total = 0
    n_ignored_total = 0

    bucket_gt_total = {b: 0 for b in C.SIZE_BUCKETS}
    # Lưu (score_cua_det_khop, bucket) cho mỗi GT được khớp để tính recall theo nhóm cỡ ở cả toàn bộ lẫn ngưỡng <= 1 FP/ảnh
    matched_gt_scores_by_bucket = {b: [] for b in C.SIZE_BUCKETS}

    for iid in image_ids:
        gb = np.asarray(gt_by_img.get(iid, np.zeros((0, 4))), dtype='float64').reshape(-1, 4)
        sb = None if singletons_by_img is None else singletons_by_img.get(iid)
        pr = pred_by_img.get(iid) or {}
        pb = pr.get('boxes', np.zeros((0, 4)))
        ps = pr.get('scores', np.zeros(0))
        ptie = pr.get('cell_ids', None)

        m = match_single_image(pb, ps, gb, sb, iou_thr=iou_thr, ignore_singletons=ignore_singletons, pred_tie_ids=ptie)
        n_gt_total += int(gb.shape[0])
        n_ignored_total += int(m['is_ignore'].sum())
        if m['scores'].size > 0:
            all_scores.append(m['scores'])
            all_tp.append(m['is_tp'].astype('float64'))
            all_fp.append(m['is_fp'].astype('float64'))

        if gb.shape[0] > 0:
            bm = GEO.box_patch_metrics(gb)
            det_score_for_gt = np.full(gb.shape[0], -np.inf, dtype='float64')
            for d_idx, g_idx in enumerate(m['matched_gt'].tolist()):
                if g_idx >= 0:
                    det_score_for_gt[g_idx] = float(m['scores'][d_idx])
            for g_idx, bname in enumerate(bm['buckets']):
                bucket_gt_total[bname] += 1
                if np.isfinite(det_score_for_gt[g_idx]):
                    matched_gt_scores_by_bucket[bname].append(float(det_score_for_gt[g_idx]))

    s_cat = np.concatenate(all_scores) if all_scores else np.zeros(0, dtype='float64')
    tp_cat = np.concatenate(all_tp) if all_tp else np.zeros(0, dtype='float64')
    fp_cat = np.concatenate(all_fp) if all_fp else np.zeros(0, dtype='float64')
    core = _ap101_and_froc_from_Arrays(s_cat, tp_cat, fp_cat, n_gt=n_gt_total, n_images=n_images)

    # Tìm ngưỡng điểm thấp nhất vẫn thoả FP / n_images <= 1.0 để tính recall tại 1 FP/ảnh cho từng nhóm cỡ
    thr_1fp = np.inf
    active = (tp_cat > 0.0) | (fp_cat > 0.0)
    if bool(active.any()) and n_images > 0:
        sa, fpa = s_cat[active], fp_cat[active]
        uniq_ns, inv = np.unique(-sa, return_inverse=True)
        cum_fp = np.cumsum(np.bincount(inv, weights=fpa, minlength=uniq_ns.size))
        ok_idx = np.nonzero(cum_fp / float(n_images) <= 1.0 + 1e-12)[0]
        if ok_idx.size > 0:
            thr_1fp = float(-uniq_ns[ok_idx[-1]])

    size_recall_max = {}
    size_recall_1fp = {}
    size_recalled_counts = {}
    for b in C.SIZE_BUCKETS:
        tot = bucket_gt_total[b]
        ms = np.asarray(matched_gt_scores_by_bucket[b], dtype='float64')
        n_rec_all = int(ms.size)
        n_rec_1fp = int((ms >= thr_1fp - 1e-15).sum()) if np.isfinite(thr_1fp) else 0
        size_recalled_counts[b] = dict(n_gt=tot, n_recalled_all=n_rec_all, n_recalled_at_1fp=n_rec_1fp)
        size_recall_max[b] = float(n_rec_all / tot) if tot > 0 else float('nan')
        size_recall_1fp[b] = float(n_rec_1fp / tot) if tot > 0 else float('nan')

    return dict(
        evaluator_version=C.EVALUATOR_VERSION,
        iou_threshold=float(iou_thr),
        n_images=n_images,
        n_gt=n_gt_total,
        n_detections_total=int(s_cat.size),
        n_tp_total=int(tp_cat.sum()),
        n_fp_total=int(fp_cat.sum()),
        n_ignored_singleton=n_ignored_total,
        ap=core['ap'],
        recall_at_1fp=core['recall_at_1fp'],
        max_recall=core['max_recall'],
        size_recall_max=size_recall_max,
        size_recall_at_1fp=size_recall_1fp,
        size_counts=size_recalled_counts,
    )


def coco_reference_ap101(image_ids, gt_by_img, pred_by_img, iou_thr=C.EVAL_IOU_50):
    '''Đối chứng độc lập theo đúng thuật toán `COCOeval.accumulate` (101 mốc recall, không ignore, không gộp tie liên ảnh)
       dùng để xác nhận bộ chấm trên fixture không có điểm hoà liên ảnh (§2A.4).'''
    n_gt = 0
    records = []
    for img_ord, iid in enumerate(image_ids):
        gb = np.asarray(gt_by_img.get(iid, np.zeros((0, 4))), dtype='float64').reshape(-1, 4)
        n_gt += int(gb.shape[0])
        pr = pred_by_img.get(iid) or {}
        pb = np.asarray(pr.get('boxes', np.zeros((0, 4))), dtype='float64').reshape(-1, 4)
        ps = np.asarray(pr.get('scores', np.zeros(0)), dtype='float64').reshape(-1)
        if pb.shape[0] == 0:
            continue
        order = np.argsort(-ps, kind='mergesort')
        pb, ps = pb[order], ps[order]
        used = np.zeros(gb.shape[0], dtype=bool)
        ious = FUS.pairwise_iou_matrix(pb, gb) if gb.shape[0] > 0 else np.zeros((pb.shape[0], 0))
        for k in range(pb.shape[0]):
            bg, bi = -1, float(iou_thr) - 1e-15
            for g in range(gb.shape[0]):
                if not used[g] and ious[k, g] >= float(iou_thr) and ious[k, g] > bi + 1e-15:
                    bi, bg = float(ious[k, g]), g
            if bg >= 0:
                used[bg] = True
                records.append((-float(ps[k]), img_ord, k, 1.0, 0.0))
            else:
                records.append((-float(ps[k]), img_ord, k, 0.0, 1.0))
    if n_gt == 0:
        return float('nan')
    if not records:
        return 0.0
    records.sort(key=lambda t: (t[0], t[1], t[2]))
    tp = np.cumsum([r[3] for r in records])
    fp = np.cumsum([r[4] for r in records])
    rec = tp / float(n_gt)
    prec = tp / np.maximum(tp + fp, 1e-12)
    for i in range(len(prec) - 2, -1, -1):
        if prec[i + 1] > prec[i]:
            prec[i] = prec[i + 1]
    inds = np.searchsorted(rec, np.linspace(0.0, 1.0, 101), side='left')
    q = np.array([prec[idx] if idx < len(prec) else 0.0 for idx in inds], dtype='float64')
    return float(q.mean())


def bootstrap_ap(image_ids, gt_by_img, pred_by_img_map, singletons_by_img=None,
                 iou_thr=C.EVAL_IOU_50, ignore_singletons=True, n_boot=C.N_BOOT, seed=C.BOOT_SEED, pairs=()):
    '''Bootstrap ghép cặp theo ảnh (gán ID tạm riêng cho mỗi bản sao khi rút hoàn lại, tương đương nhân trọng số w_i vào TP/FP từng ảnh
       vì phép khớp xảy ra độc lập trong từng ảnh!) -> CI95 của từng hàng và các hiệu ghép cặp `pairs` = ((a, b), ...).'''
    n_img = len(image_ids)
    assert n_img > 0, 'bootstrap_ap: danh sach anh rong -> DUNG'
    gt_counts = np.array([int(np.asarray(gt_by_img.get(iid, np.zeros((0, 4)))).reshape(-1, 4).shape[0]) for iid in image_ids], dtype='float64')

    pre = {}
    for name, pred_by_img in pred_by_img_map.items():
        s_list, tp_list, fp_list, img_idx_list = [], [], [], []
        for idx_i, iid in enumerate(image_ids):
            gb = np.asarray(gt_by_img.get(iid, np.zeros((0, 4))), dtype='float64').reshape(-1, 4)
            sb = None if singletons_by_img is None else singletons_by_img.get(iid)
            pr = pred_by_img.get(iid) or {}
            m = match_single_image(
                pr.get('boxes', np.zeros((0, 4))), pr.get('scores', np.zeros(0)),
                gb, sb, iou_thr=iou_thr, ignore_singletons=ignore_singletons, pred_tie_ids=pr.get('cell_ids', None),
            )
            act = m['is_tp'] | m['is_fp']
            if bool(act.any()):
                s_list.append(m['scores'][act])
                tp_list.append(m['is_tp'][act].astype('float64'))
                fp_list.append(m['is_fp'][act].astype('float64'))
                img_idx_list.append(np.full(int(act.sum()), idx_i, dtype='int64'))
        if s_list:
            pre[name] = dict(
                scores=np.concatenate(s_list),
                tp=np.concatenate(tp_list),
                fp=np.concatenate(fp_list),
                img_idx=np.concatenate(img_idx_list),
            )
        else:
            pre[name] = dict(scores=np.zeros(0), tp=np.zeros(0), fp=np.zeros(0), img_idx=np.zeros(0, dtype='int64'))

    rng = np.random.default_rng(int(seed))
    draws = {name: [] for name in pred_by_img_map}
    pair_draws = {f'{a}_minus_{b}': [] for a, b in pairs}
    n_zero_pos_draws = 0

    for _ in range(int(n_boot)):
        w = np.bincount(rng.integers(0, n_img, size=n_img), minlength=n_img).astype('float64')
        n_gt_b = float(w @ gt_counts)
        if n_gt_b <= 0.0:
            n_zero_pos_draws += 1
            continue
        cur = {}
        for name, p in pre.items():
            if p['scores'].size == 0:
                cur[name] = 0.0
            else:
                mult = w[p['img_idx']]
                cur[name] = _ap101_and_froc_from_Arrays(
                    p['scores'], p['tp'] * mult, p['fp'] * mult, n_gt=n_gt_b, n_images=n_img,
                )['ap']
            draws[name].append(cur[name])
        for a, b in pairs:
            pair_draws[f'{a}_minus_{b}'].append(cur[a] - cur[b])

    ci_models = {
        name: ([float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None)
        for name, vals in draws.items()
    }
    ci_pairs = {
        k: ([float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None)
        for k, vals in pair_draws.items()
    }
    return dict(
        cluster_unit='image_id',
        n_boot=int(n_boot),
        seed=int(seed),
        n_boot_used=int(n_boot) - n_zero_pos_draws,
        n_boot_dropped_no_pos=n_zero_pos_draws,
        ci95=ci_models,
        pair_ci95=ci_pairs,
    )


# ---- 0.14.0 (Bước 2B): decode + NMS "lười" cho đầu dò (val mỗi epoch, test) — CÙNG kết quả với decode_and_nms, nhanh hơn nhiều ----

def _iou_one_to_many(box, boxes):
    '''IoU của MỘT hộp với [N, 4] hộp — cùng thứ tự phép tính với fusion.pairwise_iou_matrix (một hàng) để kết quả trùng từng bit.'''
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)


def decode_and_nms_fast(cand_mask, scores_or_logits, reg_pred, W, H, scores_are_probs=False,
                        nms_iou=C.NMS_IOU, max_dets=C.MAX_DETS_PER_IMAGE, patch=C.PATCH, grid=C.GRID):
    '''= decode_and_nms (giải mã, clip vào trường ảnh thật, sắp (-score, cell_id), NMS tham lam IoU > 0,50, giữ tối đa 100) nhưng NMS "lười":
       chỉ tính IoU của hộp vừa giữ với các hộp sau nó và DỪNG khi đủ `max_dets` hộp. NMS tham lam giữ hộp theo thứ tự nên 100 hộp đầu giữ được
       không phụ thuộc phần sau -> boxes / scores / cell_ids trùng từng bit với decode_and_nms (bộ kiểm so trên dữ liệu ngẫu nhiên + hoà điểm).
       Hai bộ đếm chẩn đoán n_suppressed_nms / n_dropped_topk KHÔNG tính (-1); oracle (b) của 2A vẫn dùng decode_and_nms.'''
    cand = np.asarray(cand_mask, dtype=bool).reshape(int(grid), int(grid))
    raw_s = np.asarray(scores_or_logits, dtype='float64').reshape(int(grid), int(grid))
    reg = np.asarray(reg_pred, dtype='float64').reshape(int(grid), int(grid), 4)
    vf = GEO.valid_frame_518(W, H)
    empty = dict(boxes=np.zeros((0, 4), dtype='float64'), scores=np.zeros(0, dtype='float64'), cell_ids=np.zeros(0, dtype='int64'),
                 n_candidates=0, n_after_clip=0, n_suppressed_nms=-1, n_dropped_topk=-1)
    ys, xs = np.nonzero(cand)
    if ys.size == 0:
        return empty
    cell_ids = (ys * int(grid) + xs).astype('int64')
    s_vec = raw_s[ys, xs]
    if scores_are_probs:
        keep_pos = s_vec > 0.0
        ys, xs, cell_ids, s_vec = ys[keep_pos], xs[keep_pos], cell_ids[keep_pos], s_vec[keep_pos]
    else:
        s_vec = np.where(s_vec >= 0.0, 1.0 / (1.0 + np.exp(-s_vec)), np.exp(s_vec) / (1.0 + np.exp(s_vec)))
    n_cand_active = int(s_vec.size)
    if n_cand_active == 0:
        return empty
    r_sub = reg[ys, xs]
    cx = 7.0 + float(patch) * xs.astype('float64')
    cy = 7.0 + float(patch) * ys.astype('float64')
    px = cx + float(patch) * r_sub[:, 0]
    py = cy + float(patch) * r_sub[:, 1]
    pw = float(patch) * np.exp(np.clip(r_sub[:, 2], -10.0, 6.0))
    ph = float(patch) * np.exp(np.clip(r_sub[:, 3], -10.0, 6.0))
    x1 = np.clip(px - 0.5 * pw, vf[0], vf[2])
    y1 = np.clip(py - 0.5 * ph, vf[1], vf[3])
    x2 = np.clip(px + 0.5 * pw, vf[0], vf[2])
    y2 = np.clip(py + 0.5 * ph, vf[1], vf[3])
    valid_area = (x2 > x1) & (y2 > y1)
    boxes = np.stack([x1[valid_area], y1[valid_area], x2[valid_area], y2[valid_area]], axis=-1)
    scores = s_vec[valid_area]
    cids = cell_ids[valid_area]
    n_after_clip = int(boxes.shape[0])
    if n_after_clip == 0:
        return dict(empty, n_candidates=n_cand_active)
    order = np.lexsort((cids, -scores))
    boxes, scores, cids = boxes[order], scores[order], cids[order]

    alive = np.ones(n_after_clip, dtype=bool)
    kept = []
    thr = float(nms_iou)
    cap = None if max_dets is None else int(max_dets)
    for idx in range(n_after_clip):
        if not alive[idx]:
            continue
        kept.append(idx)
        if cap is not None and len(kept) >= cap:
            break
        if idx + 1 < n_after_clip:
            alive[(idx + 1):] &= ~(_iou_one_to_many(boxes[idx], boxes[(idx + 1):]) > thr)
    kept_idx = np.asarray(kept, dtype='int64')
    return dict(boxes=boxes[kept_idx], scores=scores[kept_idx], cell_ids=cids[kept_idx], n_candidates=n_cand_active,
                n_after_clip=n_after_clip, n_suppressed_nms=-1, n_dropped_topk=-1)


# ---- 0.14.0 (Bước 2B): đóng gói dự đoán theo CHỈ SỐ ảnh (không mã ảnh) — dùng chung cho lượt encoder (G4) và lượt chấm (CPU) ----

def pack_predictions(preds_by_run, ids):
    '''{run_key: {iid: pred}} -> dict mảng cho np.savez: <run>__counts [n] int32, __boxes [M, 4] f64, __scores [M] f64, __cell_ids [M] int16.'''
    arrs = {}
    for rk, preds in preds_by_run.items():
        counts = np.zeros(len(ids), dtype='int32')
        bx, sc, ci = [], [], []
        for k, iid in enumerate(ids):
            p = preds[iid]
            counts[k] = int(len(p['scores']))
            bx.append(np.asarray(p['boxes'], dtype='float64').reshape(-1, 4))
            sc.append(np.asarray(p['scores'], dtype='float64').reshape(-1))
            ci.append(np.asarray(p['cell_ids'], dtype='int16').reshape(-1))
        arrs[f'{rk}__counts'] = counts
        arrs[f'{rk}__boxes'] = np.concatenate(bx) if bx else np.zeros((0, 4))
        arrs[f'{rk}__scores'] = np.concatenate(sc) if sc else np.zeros(0)
        arrs[f'{rk}__cell_ids'] = np.concatenate(ci) if ci else np.zeros(0, dtype='int16')
    return arrs


def unpack_predictions(arrs, ids):
    '''Ngược của pack_predictions -> {run_key: {iid: dict(boxes, scores, cell_ids)}}; kiểm tổng số = độ dài mảng.'''
    keys = sorted({k.split('__')[0] for k in arrs.keys()})
    out = {}
    for rk in keys:
        counts = np.asarray(arrs[f'{rk}__counts'])
        assert counts.shape == (len(ids),), f'{rk}: so anh {counts.shape} != {len(ids)} -> DUNG'
        bx, sc, ci = (np.asarray(arrs[f'{rk}__{s}']) for s in ('boxes', 'scores', 'cell_ids'))
        assert int(counts.sum()) == len(sc) == len(bx) == len(ci), f'{rk}: mang du doan lech do dai -> DUNG'
        ends = np.cumsum(counts)
        starts = ends - counts
        out[rk] = {iid: dict(boxes=bx[s:e].astype('float64'), scores=sc[s:e].astype('float64'), cell_ids=ci[s:e].astype('int64'))
                   for iid, s, e in zip(ids, starts, ends)}
    return out
