# -*- coding: utf-8 -*-
"""Điều phối trọn vẹn Bước 2A — Kiểm toán VinDr-CXR trên CPU trước khi dựng đầu dò patch (ArrE R6 §2A.1–§2A.5):
  - Sinh đủ 5 tệp bàn giao: `vindr_audit.json`, `box_size.csv`, `reader_agreement.csv`, `spatial_baselines.csv`, `vindr_protocol.lock.json`.
  - TUYỆT ĐỐI KHÔNG gọi bộ nạp encoder hay mở nhãn/hộp test.
  - Tuyệt đối không ghi `image_id` / `khoa` hay ảnh bệnh nhân vào tệp công bố và log stdout."""
import hashlib
import json
import math
import os
import time

import numpy as np
import pandas as pd

from .. import __version__
from . import config as C
from . import data as D
from . import detection as DET
from . import fusion as FUS
from . import geometry as GEO


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def canonical_json_bytes(obj):
    return json.dumps(_jsonable(obj), sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('utf-8')


def canonical_sha256(obj):
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def r6_code_sha256():
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    entries = []
    for root, dirs, files in os.walk(pkg_dir):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__')
        for f in sorted(files):
            if f.endswith('.py'):
                full = os.path.join(root, f)
                rel = os.path.relpath(full, pkg_dir).replace(os.sep, '/')
                b = open(full, 'rb').read().replace(b'\r\n', b'\n')
                entries.append((rel, hashlib.sha256(b).hexdigest()))
    for rel, dg in sorted(entries):
        h.update(f'{rel}:{dg}\n'.encode('utf-8'))
    return h.hexdigest()


def write_atomic_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f'{path}.tmp.{os.getpid()}'
    txt = json.dumps(_jsonable(obj), indent=2, sort_keys=True, ensure_ascii=False) + '\n'
    with open(tmp, 'wb') as f:
        f.write(txt.encode('utf-8'))
    os.replace(tmp, path)


def write_atomic_csv(path, df):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f'{path}.tmp.{os.getpid()}'
    df.to_csv(tmp, index=False, encoding='utf-8', lineterminator='\n')
    os.replace(tmp, path)


# ---- Bốn sàn / oracle không dùng pixel ảnh trên fit -> val (§2A.4) ----

def build_center_box_predictions(fit_instances_518, val_ids, size_map):
    '''Hàng 1 (§2A.4): Một hộp mỗi phim ở tâm trường ảnh thật, rộng/cao bằng trung vị hộp fit trong hệ 518, cùng score = 1.0.'''
    inst = np.asarray(fit_instances_518, dtype='float64').reshape(-1, 4)
    if inst.shape[0] > 0:
        med_w = float(np.median(inst[:, 2] - inst[:, 0]))
        med_h = float(np.median(inst[:, 3] - inst[:, 1]))
    else:
        med_w = med_h = float(2 * C.PATCH)

    preds = {}
    for iid in val_ids:
        W, H = size_map[iid]
        vf = GEO.valid_frame_518(W, H)
        cx, cy = 0.5 * (vf[0] + vf[2]), 0.5 * (vf[1] + vf[3])
        x1 = min(max(cx - 0.5 * med_w, vf[0]), vf[2])
        y1 = min(max(cy - 0.5 * med_h, vf[1]), vf[3])
        x2 = min(max(cx + 0.5 * med_w, vf[0]), vf[2])
        y2 = min(max(cy + 0.5 * med_h, vf[1]), vf[3])
        j = int(np.clip(math.floor(cx / float(C.PATCH)), 0, C.GRID - 1))
        i = int(np.clip(math.floor(cy / float(C.PATCH)), 0, C.GRID - 1))
        preds[iid] = dict(
            boxes=np.array([[x1, y1, x2, y2]], dtype='float64'),
            scores=np.array([1.0], dtype='float64'),
            cell_ids=np.array([i * C.GRID + j], dtype='int64'),
        )
    return preds, dict(med_w518=med_w, med_h518=med_h)


def _union_lesion_grid_mask_518(boxes_518, patch=C.PATCH, grid=C.GRID):
    '''Mặt nạ hợp 37x37 (tâm ô + fallback từng trục khi hộp < 14 px) trên hệ 518 để đo hit tâm cùng quy ước với MS-CXR.'''
    b = np.asarray(boxes_518, dtype='float64').reshape(-1, 4)
    out = np.zeros((int(grid), int(grid)), dtype=bool)
    c = 7.0 + float(patch) * np.arange(int(grid), dtype='float64')
    for x1, y1, x2, y2 in b:
        mx = (c >= x1) & (c <= x2)
        my = (c >= y1) & (c <= y2)
        if not bool(mx.any()):
            mx[int(np.clip(math.floor(0.5 * (x1 + x2) / float(patch)), 0, int(grid) - 1))] = True
        if not bool(my.any()):
            my[int(np.clip(math.floor(0.5 * (y1 + y2) / float(patch)), 0, int(grid) - 1))] = True
        out |= my[:, None] & mx[None, :]
    return out


def fit_and_predict_train_grid_prior(fit_ids, fit_gt_by_img, val_ids, val_gt_by_img, size_map, patch=C.PATCH, grid=C.GRID):
    '''Hàng 2 (§2A.4): Sàn vị trí theo train trên lưới 37x37, đi qua đúng `decode_and_nms` của đầu dò, kèm hit tâm trên ảnh dương val.'''
    g = int(grid)
    n_valid = np.zeros((g, g), dtype='float64')
    n_pos_img = np.zeros((g, g), dtype='float64')
    cell_offsets = {}

    for iid in fit_ids:
        W, H = size_map[iid]
        cand = DET.candidate_mask(W, H, patch=patch, grid=g)
        n_valid += cand.astype('float64')
        gts = np.asarray(fit_gt_by_img.get(iid, np.zeros((0, 4))), dtype='float64').reshape(-1, 4)
        if gts.shape[0] == 0:
            continue
        touched = set()
        for x1, y1, x2, y2 in gts:
            bw, bh = x2 - x1, y2 - y1
            bx, by = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            j = int(np.clip(math.floor(bx / float(patch)), 0, g - 1))
            i = int(np.clip(math.floor(by / float(patch)), 0, g - 1))
            assert bool(cand[i, j]), 'fit GT roi ngoai candidate_mask -> DUNG'
            touched.add((i, j))
            cx, cy = 7.0 + float(patch) * j, 7.0 + float(patch) * i
            cell_offsets.setdefault((i, j), []).append([
                (bx - cx) / float(patch),
                (by - cy) / float(patch),
                math.log(bw / float(patch)),
                math.log(bh / float(patch)),
            ])
        for ij in touched:
            n_pos_img[ij] += 1.0

    score_grid = np.zeros((g, g), dtype='float64')
    reg_grid = np.zeros((g, g, 4), dtype='float64')
    for (i, j), offs in cell_offsets.items():
        denom = float(n_valid[i, j])
        assert denom > 0.0, (i, j)
        score_grid[i, j] = float(n_pos_img[i, j] / denom)
        reg_grid[i, j] = np.median(np.asarray(offs, dtype='float64'), axis=0)

    preds = {}
    pos_hits_mscxr_like = []
    pos_hits_cont_box = []
    for iid in val_ids:
        W, H = size_map[iid]
        cand = DET.candidate_mask(W, H, patch=patch, grid=g)
        preds[iid] = DET.decode_and_nms(cand, score_grid, reg_grid, W, H, scores_are_probs=True, patch=patch, grid=g)
        gts_v = np.asarray(val_gt_by_img.get(iid, np.zeros((0, 4))), dtype='float64').reshape(-1, 4)
        if gts_v.shape[0] > 0:
            eff_s = np.where(cand, score_grid, -1.0)
            mx_s = float(eff_s.max())
            if mx_s <= 0.0:
                pos_hits_mscxr_like.append(0.0)
                pos_hits_cont_box.append(0.0)
            else:
                top_cells = (eff_s == mx_s) & cand
                u_mask = _union_lesion_grid_mask_518(gts_v, patch=patch, grid=g)
                pos_hits_mscxr_like.append(float((top_cells & u_mask).sum() / top_cells.sum()))
                # Đối chiếu tâm ô (7+14j, 7+14i) nằm trực tiếp trong hộp liên tục
                ty, tx = np.nonzero(top_cells)
                cx_t = 7.0 + float(patch) * tx.astype('float64')
                cy_t = 7.0 + float(patch) * ty.astype('float64')
                in_any = np.zeros(ty.size, dtype=bool)
                for gx1, gy1, gx2, gy2 in gts_v:
                    in_any |= (cx_t >= gx1) & (cx_t <= gx2) & (cy_t >= gy1) & (cy_t <= gy2)
                pos_hits_cont_box.append(float(in_any.mean()))

    meta = dict(
        n_fit_images=len(fit_ids),
        n_nonempty_cells=int((score_grid > 0.0).sum()),
        max_cell_score=float(score_grid.max()),
        val_pos_center_hit_grid37=(float(np.mean(pos_hits_mscxr_like)) if pos_hits_mscxr_like else float('nan')),
        val_pos_center_hit_continuous_box=(float(np.mean(pos_hits_cont_box)) if pos_hits_cont_box else float('nan')),
        val_pos_center_hit_denominator_images=len(pos_hits_mscxr_like),
    )
    return preds, meta


def build_oracle_a_predictions(val_ids, val_gt_by_img):
    '''Hàng 3a (§2A.4): Nạp thẳng mọi hộp GT dương thành dự đoán với score = 1.0.'''
    preds = {}
    for iid in val_ids:
        gb = np.asarray(val_gt_by_img.get(iid, np.zeros((0, 4))), dtype='float64').reshape(-1, 4)
        n = int(gb.shape[0])
        preds[iid] = dict(
            boxes=gb.copy(),
            scores=np.ones(n, dtype='float64'),
            cell_ids=np.arange(n, dtype='int64'),
        )
    return preds


def build_oracle_b_predictions(val_ids, val_gt_by_img, val_singletons_by_img, size_map, patch=C.PATCH, grid=C.GRID):
    '''Hàng 3b (§2A.4): Giữ tối đa 1 hộp GT mỗi ô chứa tâm theo đúng luật xung đột của 2B, truyền qua decode + clip + NMS (tối đa 100).
       Báo chi tiết số GT mất ở từng khâu (đụng ô, decode/clip, NMS, giới hạn top-100) và theo 3 nhóm cỡ.'''
    preds = {}
    n_gt_total = 0
    n_lost_collision = 0
    n_lost_clip = 0
    n_lost_nms = 0
    n_lost_topk = 0
    lost_collision_by_bucket = {b: 0 for b in C.SIZE_BUCKETS}

    for iid in val_ids:
        W, H = size_map[iid]
        gb = np.asarray(val_gt_by_img.get(iid, np.zeros((0, 4))), dtype='float64').reshape(-1, 4)
        sb = np.asarray(val_singletons_by_img.get(iid, np.zeros((0, 4))), dtype='float64').reshape(-1, 4)
        n_gt_total += int(gb.shape[0])
        enc = DET.encode_image_targets(gb, sb, W, H, patch=patch, grid=grid)
        dropped_idx = enc['dropped_collision_gt_indices']
        n_lost_collision += len(dropped_idx)
        if dropped_idx:
            bm_lost = GEO.box_patch_metrics(gb[dropped_idx], patch=patch, grid=grid)
            for bname in bm_lost['buckets']:
                lost_collision_by_bucket[bname] += 1

        scores_grid = (enc['cls_target'] == 1).astype('float64')
        dec = DET.decode_and_nms(enc['cand_mask'], scores_grid, enc['reg_target'], W, H, scores_are_probs=True, patch=patch, grid=grid)
        n_kept_cells = len(enc['kept_gt_indices'])
        n_lost_clip += max(0, n_kept_cells - dec['n_after_clip'])
        n_lost_nms += dec['n_suppressed_nms']
        n_lost_topk += dec['n_dropped_topk']
        preds[iid] = dec

    ev50 = DET.evaluate_detections(val_ids, val_gt_by_img, preds, singletons_by_img=val_singletons_by_img,
                                   iou_thr=C.EVAL_IOU_50, ignore_singletons=True)
    n_rec50 = ev50['n_tp_total']
    n_lost_total = n_gt_total - n_rec50
    loss_frac = float(n_lost_total / n_gt_total) if n_gt_total > 0 else 0.0
    breakdown = dict(
        n_gt_total=n_gt_total,
        n_recalled_iou50=n_rec50,
        n_lost_total_iou50=n_lost_total,
        loss_fraction_iou50=loss_frac,
        n_lost_cell_collision=n_lost_collision,
        n_lost_decode_clip=n_lost_clip,
        n_lost_nms=n_lost_nms,
        n_lost_topk=n_lost_topk,
        lost_cell_collision_by_size=lost_collision_by_bucket,
        size_counts_iou50=ev50['size_counts'],
    )
    return preds, breakdown


def verify_coco_fixture():
    '''Đối chiếu bộ chấm `evaluate_detections` với `coco_reference_ap101` trên fixture không có ties liên ảnh / không có singleton (§2A.4).'''
    img_ids = ['f0', 'f1', 'f2', 'f3']
    gt = {
        'f0': np.array([[20.0, 20.0, 80.0, 80.0], [200.0, 200.0, 260.0, 260.0]]),
        'f1': np.array([[100.0, 100.0, 150.0, 150.0]]),
        'f2': np.zeros((0, 4)),
        'f3': np.array([[300.0, 300.0, 360.0, 360.0]]),
    }
    pred = {
        'f0': dict(boxes=np.array([[22.0, 22.0, 78.0, 78.0], [21.0, 21.0, 79.0, 79.0]]), scores=np.array([0.95, 0.85])),   # duplicate -> 1 TP + 1 FP
        'f1': dict(boxes=np.array([[102.0, 102.0, 148.0, 148.0]]), scores=np.array([0.70])),                               # 1 TP
        'f2': dict(boxes=np.array([[50.0, 50.0, 100.0, 100.0]]), scores=np.array([0.80])),                                 # FP trên ảnh âm
        'f3': dict(boxes=np.zeros((0, 4)), scores=np.zeros(0)),                                                            # sót nốt
    }
    ours = DET.evaluate_detections(img_ids, gt, pred, singletons_by_img=None, iou_thr=0.50, ignore_singletons=False)
    ref = DET.coco_reference_ap101(img_ids, gt, pred, iou_thr=0.50)
    diff = abs(float(ours['ap']) - float(ref))
    assert diff <= 1e-12, f'evaluator lech COCO reference tren fixture: {ours["ap"]} vs {ref} -> DUNG'
    # Kiểm bất biến khi đảo ngược danh sách ảnh
    ours_rev = DET.evaluate_detections(list(reversed(img_ids)), gt, pred, singletons_by_img=None, iou_thr=0.50, ignore_singletons=False)
    assert abs(float(ours['ap']) - float(ours_rev['ap'])) <= 1e-15, 'evaluator phu thuoc thu tu anh -> DUNG'
    return dict(ap50=ours['ap'], coco_ref_ap50=ref, abs_diff=diff, passed=True)


def compute_storage_budget(n_fit=C.SPLIT_COUNTS['fit'], n_val=C.SPLIT_COUNTS['val'], n_test=C.SPLIT_COUNTS['test'],
                           n_patches=C.GRID * C.GRID, dim=768):
    '''Tính dung lượng bộ nhớ đệm patch FP16 thực tế cho Bước 2B (§2A.5 & §2B.2 mục 4).'''
    bytes_per_img = int(n_patches) * int(dim) * 2
    gib = float(1 << 30)
    n_fit_val = int(n_fit) + int(n_val)
    n_all = n_fit_val + int(n_test)
    full_18k = sum(C.SPLIT_COUNTS.values())
    return dict(
        bytes_per_image_fp16=bytes_per_img,
        one_encoder_current_fit_val_gib=round(n_fit_val * bytes_per_img / gib, 2),
        one_encoder_current_total_gib=round(n_all * bytes_per_img / gib, 2),
        one_encoder_all_18k_gib=round(full_18k * bytes_per_img / gib, 2),
        five_encoders_all_18k_gib=round(5 * full_18k * bytes_per_img / gib, 2),
        strategy='sequential_one_encoder_at_a_time_streaming_or_single_encoder_shard',
    )


def decide_2b_readiness(unresolved_primary_count, fit_pos_images, fit_neg_images, val_pos_images, val_neg_images,
                        coco_check, eval_oracle_a_50, oracle_b_breakdown, jpeg_check=None):
    '''Quy tắc 3 trạng thái của §2A.5: DỰNG / SỬA TRÊN CPU / (THIẾU ĐẦU VÀO xử lý khi thiếu tệp/khóa).
       jpeg_check: kết quả `verify_sample_jpegs_internal` (lệch hình học trên JPEG 518 thật -> SỬA TRÊN CPU, lý do riêng).'''
    reasons = []
    if int(unresolved_primary_count) > 0:
        reasons.append(f'con {unresolved_primary_count} anh co hop/nhan Nodule/Mass loi chua giai quyet')
    if jpeg_check and jpeg_check.get('checked') and int(jpeg_check.get('n_anomalies', 0)) > 0:
        reasons.append(f"mau JPEG 518 noi bo lech hinh hoc: {jpeg_check['n_anomalies']} bat thuong "
                       f"{dict(sorted(jpeg_check.get('anomalies', {}).items()))} tren {jpeg_check.get('n_checked')} phim")
    if int(fit_pos_images) <= 0 or int(fit_neg_images) <= 0 or int(val_pos_images) <= 0 or int(val_neg_images) <= 0:
        reasons.append(f'fit/val thieu anh duong hoac anh am (fit +:{fit_pos_images}/-:{fit_neg_images}, val +:{val_pos_images}/-:{val_neg_images})')
    if not bool(coco_check.get('passed')):
        reasons.append('evaluator khong khop COCO fixture')
    ap_oa = eval_oracle_a_50.get('ap')
    if ap_oa is None or not np.isfinite(ap_oa) or abs(float(ap_oa) - 1.0) > 1e-9:
        reasons.append(f'oracle_a AP50 = {ap_oa} != 1.0')
    loss_ob = float(oracle_b_breakdown['loss_fraction_iou50'])
    if loss_ob > C.ORACLE_B_MAX_LOSS_FRAC + 1e-12:
        reasons.append(f'oracle_b mat {loss_ob:.1%} instance val (> ngan sach {C.ORACLE_B_MAX_LOSS_FRAC:.0%})')
    for bname, sc in oracle_b_breakdown['size_counts_iou50'].items():
        if int(sc['n_gt']) > 0 and int(sc['n_recalled_all']) == 0:
            reasons.append(f'nhom co {bname} co {sc["n_gt"]} GT val nhung oracle_b khong thu hoi duoc o nao')

    verdict = 'DỰNG' if not reasons else 'SỬA TRÊN CPU'
    return dict(verdict=verdict, reasons=reasons)


def make_protocol_lock(code_sha, fingerprints, audit_verdict, primary_stats, fit_pos_weight):
    '''Ghi `vindr_protocol.lock.json` khoá chặt toàn bộ giao thức trước Bước 2B.'''
    payload = dict(
        schema_version=C.SCHEMA_VERSION,
        package_version=__version__,
        evaluator_version=C.EVALUATOR_VERSION,
        code_sha256=str(code_sha),
        audit_completed=True,
        audit_verdict=audit_verdict['verdict'],
        audit_reasons=list(audit_verdict['reasons']),
        store=C.STORE,
        image_size=C.SIZE,
        letterbox_mid_size=C.MID_SIZE,
        patch_size=C.PATCH,
        grid_size=C.GRID,
        primary_class=C.PRIMARY_CLASS,
        reference_classes=list(C.REF_CLASSES),
        fusion_rule=dict(
            method='complete_linkage_disjoint_radiologist_clusters',
            iou_threshold_main=C.FUSION_IOU_MAIN,
            iou_thresholds_sensitivity=list(C.FUSION_IOU_SENSITIVITY),
            min_readers_positive=2,
            representative_box='coordinate_median',
            singleton_policy='ignore_in_background_loss_and_ignore_unmatched_in_internal_val_eval',
            test_consensus_policy='keep_official_consensus_boxes_unfused',
        ),
        grid_and_decode=dict(
            candidate_rule='positive_intersection_area_with_valid_letterbox_frame',
            collision_rule='closest_center_to_cell_center_then_smaller_area_then_coord_order',
            nms_iou=C.NMS_IOU,
            max_dets_per_image=C.MAX_DETS_PER_IMAGE,
            tie_break_in_image='row_major_cell_id',
            score_tie_across_dataset='score_group_simultaneous_tp_fp_accumulation',
        ),
        probe_spec=dict(
            encoders=list(C.PROBE_ENCODERS),
            primary_comparison=list(C.PRIMARY_PAIR),
            recipe=dict(C.PROBE_RECIPE),
            fit_pos_weight=fit_pos_weight,
        ),
        bootstrap=dict(
            cluster_unit='image_id',
            n_boot=C.N_BOOT,
            seed=C.BOOT_SEED,
            duplicate_draw_rule='distinct_temp_image_id_per_draw_recompute_ap',
        ),
        split_fingerprints=fingerprints,
        audit_primary_summary=primary_stats,
    )
    payload['lock_sha256'] = canonical_sha256(payload)
    return payload


def run_audit(cfg, out_dir, log=print, allow_missing_verdict=False):
    '''Chạy toàn bộ kiểm toán VinDr-CXR trên CPU và xuất 5 tệp bàn giao của §2A.5.'''
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    code_sha = r6_code_sha256()
    check_pinned = bool(cfg.get('check_pinned', True))
    n_boot = int(cfg.get('n_boot', C.N_BOOT))
    boot_seed = int(cfg.get('boot_seed', C.BOOT_SEED))

    try:
        idx_info = D.load_index_and_splits(cfg)
        ann_info = D.load_and_audit_train_annotations(
            cfg['annotations_train_csv'], cfg['image_labels_train_csv'],
            idx_info['train_all_ids'], check_pinned=check_pinned,
        )
    except D.InputMissingError as e:
        if not allow_missing_verdict:
            raise
        missing_payload = dict(
            schema_version=C.SCHEMA_VERSION,
            package_version=__version__,
            code_sha256=code_sha,
            verdict='THIẾU ĐẦU VÀO',
            reasons=[str(e)],
            storage_budget=compute_storage_budget(),
        )
        p_aud = os.path.join(out_dir, C.AUDIT_JSON)
        write_atomic_json(p_aud, missing_payload)
        log(f'audit DUNG o trang thai THIEU DAU VAO: {e}')
        return dict(verdict='THIẾU ĐẦU VÀO', audit=missing_payload, files=dict(audit_json=p_aud))

    fit_ids = idx_info['fit_ids']
    val_ids = idx_info['val_ids']
    size_map = idx_info['size_map']

    # 1. Kiểm toán biên & chuyển hộp sang hệ 518 liên tục
    clean_boxes_df, oob_stats, unresolved_oob_by_cls = GEO.audit_and_clip_raw_boxes(
        ann_info['boxes_raw_df'], size_map, oob_tol_px=C.OOB_CLIP_TOL_PX,
    )
    marker_check = GEO.verify_synthetic_markers()

    sample_jpegs = cfg.get('_sample_jpeg_paths') or {}
    prim_boxes_by_img_raw = {}
    for r in clean_boxes_df[clean_boxes_df['class_name'] == C.PRIMARY_CLASS].itertuples(index=False):
        prim_boxes_by_img_raw.setdefault(str(r.image_id), []).append([r.x1_518, r.y1_518, r.x2_518, r.y2_518])
    jpeg_check = GEO.verify_sample_jpegs_internal(sample_jpegs, size_map, prim_boxes_by_img_raw)
    # Lệch hình học trên JPEG 518 thật là lý do RIÊNG của quyết định 2A.5 (geometry sai), không cộng vào số ảnh lỗi Nodule/Mass

    # Tập ảnh lỗi chưa giải quyết của lớp chính (hộp suy biến/tiêu biến hoặc bất nhất nhãn <-> hộp)
    unresolved_primary_imgs = (
        set(unresolved_oob_by_cls.get(C.PRIMARY_CLASS, set()))
        | set(ann_info['inconsistent_images_by_class'].get(C.PRIMARY_CLASS, set()))
    )

    # 2. Gộp hộp theo bác sĩ ở 3 ngưỡng (0.20, 0.30 chính, 0.50) và thống kê kích thước cho 3 lớp audit
    agreement_rows = []
    size_rows = []
    fused_main = {}     # {(split_name, cls): fuse_split_class output at 0.30}

    for cls in C.AUDIT_CLASSES:
        vote_ge2 = ann_info['vote_ge2_images_by_class'][cls]
        for sp_name, sp_ids in (('fit', fit_ids), ('val', val_ids), ('fit+val', fit_ids + val_ids)):
            # Thống kê hộp thô từng bác sĩ
            sub_raw = clean_boxes_df[(clean_boxes_df['class_name'] == cls) & (clean_boxes_df['image_id'].isin(set(sp_ids)))]
            raw_b518 = sub_raw[['x1_518', 'y1_518', 'x2_518', 'y2_518']].to_numpy('float64') if len(sub_raw) else np.zeros((0, 4))
            sz_raw = GEO.summarize_box_sizes(raw_b518, sub_raw['image_id'].astype(str).tolist(), len(sp_ids))
            size_rows.append(dict(class_name=cls, role=('primary' if cls == C.PRIMARY_CLASS else 'reference'),
                                  split=sp_name, box_stage='raw_reader', fusion_iou=float('nan'), **sz_raw))

            for thr in C.FUSION_IOU_SENSITIVITY:
                f_res = FUS.fuse_split_class(clean_boxes_df, sp_ids, vote_ge2, cls, iou_thr=thr)
                agreement_rows.append(dict(
                    role=('primary' if cls == C.PRIMARY_CLASS else 'reference'),
                    split=sp_name, **f_res['summary'],
                ))
                if abs(thr - C.FUSION_IOU_MAIN) < 1e-9:
                    fused_main[(sp_name, cls)] = f_res
                    sz_fus = GEO.summarize_box_sizes(f_res['all_instances'], f_res['all_instance_image_ids'], len(sp_ids))
                    size_rows.append(dict(class_name=cls, role=('primary' if cls == C.PRIMARY_CLASS else 'reference'),
                                          split=sp_name, box_stage='fused_consensus_ge2', fusion_iou=thr, **sz_fus))

    # 3. Chuẩn bị đích fit / val của Nodule/Mass ở ngưỡng chính 0.30 + tính pos_weight cho 2B
    fit_prim = fused_main[('fit', C.PRIMARY_CLASS)]
    val_prim = fused_main[('val', C.PRIMARY_CLASS)]
    fit_gt_by_img = {iid: fit_prim['per_image'][iid]['instances'] for iid in fit_ids}
    fit_sing_by_img = {iid: fit_prim['per_image'][iid]['singletons'] for iid in fit_ids}
    val_gt_by_img = {iid: val_prim['per_image'][iid]['instances'] for iid in val_ids}
    val_sing_by_img = {iid: val_prim['per_image'][iid]['singletons'] for iid in val_ids}

    n_pos_cells_fit = 0
    n_neg_cells_fit = 0
    n_ign_cells_fit = 0
    n_fit_cell_collisions = 0
    for iid in fit_ids:
        W, H = size_map[iid]
        enc_f = DET.encode_image_targets(fit_gt_by_img[iid], fit_sing_by_img[iid], W, H)
        ct = enc_f['cls_target']
        n_pos_cells_fit += int((ct == 1).sum())
        n_neg_cells_fit += int((ct == 0).sum())
        n_ign_cells_fit += int((ct == -1).sum())
        n_fit_cell_collisions += len(enc_f['dropped_collision_gt_indices'])
    fit_pos_weight = float(n_neg_cells_fit / max(1, n_pos_cells_fit))

    # 4. Chạy 4 sàn / oracle trên fit -> val + kiểm đối chiếu COCO fixture + bootstrap CI95 trên val
    coco_check = verify_coco_fixture()
    pred_center, center_meta = build_center_box_predictions(fit_prim['all_instances'], val_ids, size_map)
    pred_prior, prior_meta = fit_and_predict_train_grid_prior(fit_ids, fit_gt_by_img, val_ids, val_gt_by_img, size_map)
    pred_ora_a = build_oracle_a_predictions(val_ids, val_gt_by_img)
    pred_ora_b, ora_b_breakdown = build_oracle_b_predictions(val_ids, val_gt_by_img, val_sing_by_img, size_map)

    pred_map = {
        'center_box': pred_center,
        'train_grid_prior': pred_prior,
        'oracle_a': pred_ora_a,
        'oracle_b': pred_ora_b,
    }
    boot_val = DET.bootstrap_ap(
        val_ids, val_gt_by_img, pred_map, singletons_by_img=val_sing_by_img,
        iou_thr=C.EVAL_IOU_50, ignore_singletons=True, n_boot=n_boot, seed=boot_seed,
        pairs=(('oracle_b', 'train_grid_prior'), ('train_grid_prior', 'center_box')),
    )

    baseline_rows = []
    baseline_summaries = {}
    descriptions = {
        'center_box': '1 hop tam truong anh that moi phim (rong/cao = trung vi fit 518), cung score 1.0',
        'train_grid_prior': 'tan suat tam not tren luoi 37x37 tu fit + offset trung vi o -> decode + NMS 0.50',
        'oracle_a': 'nap thang moi hop GT duong cua val thanh du doan score 1.0 (kiem bo cham)',
        'oracle_b': 'toi da 1 GT/o chua tam theo luat xung dot 2B -> decode + clip + NMS 0.50 (tran bieu dien luoi)',
    }
    for bkey in ('center_box', 'train_grid_prior', 'oracle_a', 'oracle_b'):
        ev50 = DET.evaluate_detections(val_ids, val_gt_by_img, pred_map[bkey], singletons_by_img=val_sing_by_img,
                                       iou_thr=C.EVAL_IOU_50, ignore_singletons=True)
        ev75 = DET.evaluate_detections(val_ids, val_gt_by_img, pred_map[bkey], singletons_by_img=val_sing_by_img,
                                       iou_thr=C.EVAL_IOU_75, ignore_singletons=True)
        ci = boot_val['ci95'][bkey] or [float('nan'), float('nan')]
        baseline_summaries[bkey] = dict(ap50=ev50['ap'], ap50_ci95=ci, ap75=ev75['ap'],
                                        recall_at_1fp=ev50['recall_at_1fp'], max_recall=ev50['max_recall'],
                                        size_recall_at_1fp=ev50['size_recall_at_1fp'], size_recall_max=ev50['size_recall_max'],
                                        n_detections_total=ev50['n_detections_total'], n_ignored_singleton=ev50['n_ignored_singleton'])
        baseline_rows.append(dict(
            baseline=bkey,
            description=descriptions[bkey],
            split='val',
            class_name=C.PRIMARY_CLASS,
            n_images=ev50['n_images'],
            n_gt=ev50['n_gt'],
            ap50=ev50['ap'],
            ap50_ci95_lo=ci[0],
            ap50_ci95_hi=ci[1],
            ap75=ev75['ap'],
            recall_at_1fp=ev50['recall_at_1fp'],
            max_recall_iou50=ev50['max_recall'],
            recall_1fp_lt_1_patch=ev50['size_recall_at_1fp']['lt_1_patch'],
            recall_1fp_1_to_2_patch=ev50['size_recall_at_1fp']['1_to_2_patch'],
            recall_1fp_ge_2_patch=ev50['size_recall_at_1fp']['ge_2_patch'],
            recall_max_lt_1_patch=ev50['size_recall_max']['lt_1_patch'],
            recall_max_1_to_2_patch=ev50['size_recall_max']['1_to_2_patch'],
            recall_max_ge_2_patch=ev50['size_recall_max']['ge_2_patch'],
            val_pos_center_hit_grid37=(prior_meta['val_pos_center_hit_grid37'] if bkey == 'train_grid_prior' else float('nan')),
            n_ignored_singleton=ev50['n_ignored_singleton'],
        ))

    # 5. Quyết định 2A.5 (DỰNG / SỬA TRÊN CPU)
    fit_pos_imgs = fit_prim['summary']['n_pos_images_fused']
    fit_neg_imgs = fit_prim['summary']['n_clean_neg_images']
    val_pos_imgs = val_prim['summary']['n_pos_images_fused']
    val_neg_imgs = val_prim['summary']['n_clean_neg_images']

    decision = decide_2b_readiness(
        unresolved_primary_count=len(unresolved_primary_imgs),
        fit_pos_images=fit_pos_imgs,
        fit_neg_images=fit_neg_imgs,
        val_pos_images=val_pos_imgs,
        val_neg_images=val_neg_imgs,
        coco_check=coco_check,
        eval_oracle_a_50=dict(ap=baseline_summaries['oracle_a']['ap50']),
        oracle_b_breakdown=ora_b_breakdown,
        jpeg_check=jpeg_check,
    )

    storage_budget = compute_storage_budget(
        n_fit=len(fit_ids), n_val=len(val_ids),
        n_test=(len(idx_info['test_ids']) if idx_info['test_index_checked'] else C.SPLIT_COUNTS['test']),
    )

    primary_stats = dict(
        fit_images=len(fit_ids),
        fit_pos_images=fit_pos_imgs,
        fit_singleton_only_images=fit_prim['summary']['n_singleton_only_images'],
        fit_clean_neg_images=fit_neg_imgs,
        fit_fused_instances=fit_prim['summary']['n_fused_instances'],
        fit_pos_cells=n_pos_cells_fit,
        fit_neg_cells=n_neg_cells_fit,
        fit_ignore_cells=n_ign_cells_fit,
        fit_cell_collisions=n_fit_cell_collisions,
        fit_pos_weight=fit_pos_weight,
        val_images=len(val_ids),
        val_pos_images=val_pos_imgs,
        val_singleton_only_images=val_prim['summary']['n_singleton_only_images'],
        val_clean_neg_images=val_neg_imgs,
        val_fused_instances=val_prim['summary']['n_fused_instances'],
        oracle_b_recall_iou50=float(1.0 - ora_b_breakdown['loss_fraction_iou50']),
        oracle_b_loss_fraction_iou50=ora_b_breakdown['loss_fraction_iou50'],
    )

    audit_obj = dict(
        schema_version=C.SCHEMA_VERSION,
        package_version=__version__,
        evaluator_version=C.EVALUATOR_VERSION,
        code_sha256=code_sha,
        verdict=decision['verdict'],
        verdict_reasons=decision['reasons'],
        note='VinDr-CXR da tung duoc dung cho bai toan phan loai trong du an; o Buoc 2A chi doc CSV train (fit + val), KHONG mo annotations_test.csv.',
        bootstrap_cluster_unit='image_id',
        patient_id_linkage_verified=False,
        patient_columns_found=sorted(set(idx_info['patient_columns_found'] + ann_info['consistency']['patient_columns_found'])),
        split_fingerprints=idx_info['fingerprints'],
        annotation_consistency=ann_info['consistency'],
        historical_comparison=dict(
            measured_train_nodule_mass_raw_boxes=ann_info['consistency']['raw_box_counts_audit_classes'][C.PRIMARY_CLASS],
            historical_train_nodule_mass_raw_boxes=C.HISTORICAL_REFS['train_nodule_mass_raw_boxes'],
            measured_train_oob_gt_1px_all_classes=oob_stats['n_oob_gt_1px'],
            historical_85a_train_oob_gt_1px=C.HISTORICAL_REFS['train_gt1px_oob_all_classes_85a'],
            historical_test_consensus_boxes_ref_only=C.HISTORICAL_REFS['test_nodule_mass_consensus_boxes'],
        ),
        boundary_and_clip_audit=oob_stats,
        unresolved_primary_images=len(unresolved_primary_imgs),
        geometry_checks=dict(
            synthetic_markers=marker_check,
            internal_sample_jpegs=jpeg_check,
        ),
        primary_summary=primary_stats,
        baselines=dict(
            coco_fixture_check=coco_check,
            center_box_meta=center_meta,
            train_grid_prior_meta=prior_meta,
            oracle_b_breakdown=ora_b_breakdown,
            bootstrap=boot_val,
            metrics=baseline_summaries,
        ),
        storage_budget=storage_budget,
        elapsed_seconds=round(time.time() - t0, 2),
    )

    lock_obj = make_protocol_lock(code_sha, idx_info['fingerprints'], decision, primary_stats, fit_pos_weight)
    audit_obj['protocol_lock_sha256'] = lock_obj['lock_sha256']

    df_size = pd.DataFrame(size_rows)
    df_agree = pd.DataFrame(agreement_rows)
    df_base = pd.DataFrame(baseline_rows)

    # Cổng bảo mật PhysioNet: không một mã ảnh `khoa` / `image_id` nào được phép xuất hiện trong cả 5 tệp bàn giao!
    forbid_sample = set(fit_ids[:200]) | set(val_ids[:200]) | set(prim_boxes_by_img_raw.keys())
    for fname, txt_check in (
        (C.AUDIT_JSON, json.dumps(_jsonable(audit_obj))),
        (C.PROTOCOL_LOCK_JSON, json.dumps(_jsonable(lock_obj))),
        (C.BOX_SIZE_CSV, df_size.to_csv(index=False)),
        (C.READER_AGREEMENT_CSV, df_agree.to_csv(index=False)),
        (C.SPATIAL_BASELINES_CSV, df_base.to_csv(index=False)),
    ):
        assert not any(k in txt_check for k in forbid_sample), f'{fname} chua image_id VinDr -> VI PHAM LUAT PHYSIONET, DUNG'

    p_aud = os.path.join(out_dir, C.AUDIT_JSON)
    p_siz = os.path.join(out_dir, C.BOX_SIZE_CSV)
    p_agr = os.path.join(out_dir, C.READER_AGREEMENT_CSV)
    p_bas = os.path.join(out_dir, C.SPATIAL_BASELINES_CSV)
    p_lck = os.path.join(out_dir, C.PROTOCOL_LOCK_JSON)
    write_atomic_json(p_aud, audit_obj)
    write_atomic_csv(p_siz, df_size)
    write_atomic_csv(p_agr, df_agree)
    write_atomic_csv(p_bas, df_base)
    write_atomic_json(p_lck, lock_obj)

    ob_ci = baseline_summaries['oracle_b']['ap50_ci95']
    pr_ci = baseline_summaries['train_grid_prior']['ap50_ci95']
    cb_ci = baseline_summaries['center_box']['ap50_ci95']
    log(f"VinDr 2A audit XONG ({audit_obj['elapsed_seconds']:.1f}s) | split fit={len(fit_ids):,} / val={len(val_ids):,} "
        f"/ test_idx={len(idx_info['test_ids']):,}")
    log(f"  Nodule/Mass raw={ann_info['consistency']['raw_box_counts_audit_classes'][C.PRIMARY_CLASS]:,} hop | "
        f"oob>1px tat ca lop={oob_stats['n_oob_gt_1px']} | anh loi Nodule/Mass chua xu ly={len(unresolved_primary_imgs)}")
    log(f"  Gop IoU>=0.30: fit {fit_prim['summary']['n_fused_instances']} o ({fit_pos_imgs} phim +, "
        f"{fit_prim['summary']['n_singleton_only_images']} phim chi singleton) | "
        f"val {val_prim['summary']['n_fused_instances']} o ({val_pos_imgs} phim +, "
        f"{val_prim['summary']['n_singleton_only_images']} phim chi singleton)")
    log(f"  San giua anh    : AP50={baseline_summaries['center_box']['ap50']:.4f} [{cb_ci[0]:.4f}; {cb_ci[1]:.4f}] | "
        f"R@1FP={baseline_summaries['center_box']['recall_at_1fp']:.3f}")
    log(f"  San vi tri train: AP50={baseline_summaries['train_grid_prior']['ap50']:.4f} [{pr_ci[0]:.4f}; {pr_ci[1]:.4f}] | "
        f"R@1FP={baseline_summaries['train_grid_prior']['recall_at_1fp']:.3f} | "
        f"hit_tam(val+, n={prior_meta['val_pos_center_hit_denominator_images']})={prior_meta['val_pos_center_hit_grid37']:.3f}")
    log(f"  Oracle (a)      : AP50={baseline_summaries['oracle_a']['ap50']:.4f} | R@1FP={baseline_summaries['oracle_a']['recall_at_1fp']:.3f}")
    log(f"  Oracle (b)      : AP50={baseline_summaries['oracle_b']['ap50']:.4f} [{ob_ci[0]:.4f}; {ob_ci[1]:.4f}] | "
        f"thu hoi={1.0 - ora_b_breakdown['loss_fraction_iou50']:.1%} "
        f"(mat {ora_b_breakdown['n_lost_total_iou50']}/{ora_b_breakdown['n_gt_total']}: "
        f"dung_o={ora_b_breakdown['n_lost_cell_collision']}, nms={ora_b_breakdown['n_lost_nms']}, topk={ora_b_breakdown['n_lost_topk']})")
    log(f"  Du toan cache FP16 2B: {storage_budget['one_encoder_all_18k_gib']} GiB / 1 encoder (18.000 anh) -> chay tuan tu tung encoder")
    log(f"  => QUYET DINH 2A.5: {decision['verdict']}" + (f" ({'; '.join(decision['reasons'])})" if decision['reasons'] else ''))

    return dict(
        verdict=decision['verdict'],
        audit=audit_obj,
        lock=lock_obj,
        files=dict(audit_json=p_aud, box_size_csv=p_siz, reader_agreement_csv=p_agr,
                   spatial_baselines_csv=p_bas, protocol_lock_json=p_lck),
    )
