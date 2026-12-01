# -*- coding: utf-8 -*-
"""Hình học khung `kcb` 518 của VinDr-CXR (ArrE R6 §2A.2):
  - Biến đổi letterbox 1022 -> 518 khớp `vindr_bench.data.crop_store.letterbox` và `to_frame * 518`.
  - Kiểm tra hộp vượt biên / suy biến trước và sau khi clip.
  - Thống kê kích thước theo đơn vị patch 14 px và số tâm patch nằm trong hộp.
  - Kiểm thực nghiệm bằng marker tổng hợp qua đúng chuỗi giải mã của kho 85 + kiểm mẫu JPEG 518 nội bộ (không xuất ảnh/ID)."""
import numpy as np
from PIL import Image

from ..data import crop_store as CS
from . import config as C


def letterbox_params(W, H, mid_size=C.MID_SIZE, out_size=C.SIZE):
    '''Trả về tham số letterbox (s, nw, nh, ox, oy, vx1, vy1, vx2, vy2) cho ảnh gốc rộng W, cao H.'''
    W_f, H_f = float(W), float(H)
    assert np.isfinite(W_f) and np.isfinite(H_f) and W_f > 0.0 and H_f > 0.0, f'kich thuoc anh khong hop le ({W}, {H}) -> DUNG'
    s = float(mid_size) / max(W_f, H_f)
    nw = max(1, int(round(W_f * s)))
    nh = max(1, int(round(H_f * s)))
    ox = (int(mid_size) - nw) // 2
    oy = (int(mid_size) - nh) // 2
    scale_out = float(out_size) / float(mid_size)
    vx1 = ox * scale_out
    vy1 = oy * scale_out
    vx2 = (ox + nw) * scale_out
    vy2 = (oy + nh) * scale_out
    return dict(s=s, nw=nw, nh=nh, ox=ox, oy=oy, vx1=vx1, vy1=vy1, vx2=vx2, vy2=vy2)


def valid_frame_518(W, H):
    '''Khung ảnh thật [vx1, vy1, vx2, vy2] liên tục trong hệ 518x518 (loại dải đệm đen letterbox).'''
    p = letterbox_params(W, H)
    return np.array([p['vx1'], p['vy1'], p['vx2'], p['vy2']], dtype='float64')


def to_frame_normalized(x1, y1, x2, y2, W, H, mid_size=C.MID_SIZE):
    '''= geometry.to_frame chuẩn hoá [0, 1] trên khung letterbox 1022.'''
    x1, y1 = np.asarray(x1, dtype='float64'), np.asarray(y1, dtype='float64')
    x2, y2 = np.asarray(x2, dtype='float64'), np.asarray(y2, dtype='float64')
    W_a, H_a = np.asarray(W, dtype='float64'), np.asarray(H, dtype='float64')
    s = float(mid_size) / np.maximum(W_a, H_a)
    nw = np.maximum(1.0, np.rint(W_a * s))
    nh = np.maximum(1.0, np.rint(H_a * s))
    ox = np.floor((float(mid_size) - nw) / 2.0)
    oy = np.floor((float(mid_size) - nh) / 2.0)
    fx1 = (ox + x1 * nw / W_a) / float(mid_size)
    fy1 = (oy + y1 * nh / H_a) / float(mid_size)
    fx2 = (ox + x2 * nw / W_a) / float(mid_size)
    fy2 = (oy + y2 * nh / H_a) / float(mid_size)
    return np.stack([fx1, fy1, fx2, fy2], axis=-1)


def boxes_orig_to_518(boxes_xyxy, W, H, mid_size=C.MID_SIZE, out_size=C.SIZE):
    '''Biến đổi mảng hộp [N, 4] từ pixel gốc (W=cols, H=rows) sang toạ độ liên tục hệ 518 theo công thức §2A.2 mục 1.'''
    b = np.asarray(boxes_xyxy, dtype='float64').reshape(-1, 4)
    if b.shape[0] == 0:
        return np.zeros((0, 4), dtype='float64')
    p = letterbox_params(W, H, mid_size=mid_size, out_size=out_size)
    scale_out = float(out_size) / float(mid_size)
    x1 = (p['ox'] + b[:, 0] * p['nw'] / float(W)) * scale_out
    y1 = (p['oy'] + b[:, 1] * p['nh'] / float(H)) * scale_out
    x2 = (p['ox'] + b[:, 2] * p['nw'] / float(W)) * scale_out
    y2 = (p['oy'] + b[:, 3] * p['nh'] / float(H)) * scale_out
    out = np.stack([x1, y1, x2, y2], axis=-1)
    # Đối chiếu trực tiếp với to_frame() * 518 trên mọi hộp hữu hạn
    if bool(np.isfinite(b).all()):
        ref = to_frame_normalized(b[:, 0], b[:, 1], b[:, 2], b[:, 3], W, H, mid_size=mid_size) * float(out_size)
        assert float(np.max(np.abs(out - ref))) <= 1e-11, 'boxes_orig_to_518 lech to_frame()*518 -> DUNG'
    return out


def audit_and_clip_raw_boxes(df_boxes, size_map, oob_tol_px=C.OOB_CLIP_TOL_PX):
    '''Kiểm tra toàn bộ dòng hộp thô trước khi clip (§2A.2 mục 2).
       df_boxes: DataFrame có image_id, rad_id, class_name, x_min, y_min, x_max, y_max.
       size_map: {image_id: (W, H)}.
       Trả về (valid_df_with_518, summary_dict, unresolved_images_by_class).'''
    n_rows = int(len(df_boxes))
    stats = dict(
        n_rows_total=n_rows,
        n_missing_size=0,
        n_nonfinite=0,
        n_inverted=0,
        n_zero_size_raw=0,
        n_in_bounds=0,
        n_oob_le_1px=0,
        n_oob_gt_1px=0,
        n_vanished_after_clip=0,
        oob_gt_1px_by_class={},
        oob_gt_1px_images_by_class={},
        kept_area_ratio_gt_1px=[],
    )
    unresolved_by_cls = {}
    oob_imgs_by_cls = {}
    clean_rows = []

    for row in df_boxes.itertuples(index=False):
        iid = str(row.image_id)
        cls = str(row.class_name)
        rid = str(row.rad_id)
        wh = size_map.get(iid)
        if wh is None or wh[0] <= 0 or wh[1] <= 0:
            stats['n_missing_size'] += 1
            unresolved_by_cls.setdefault(cls, set()).add(iid)
            continue
        W, H = float(wh[0]), float(wh[1])
        vals = np.array([row.x_min, row.y_min, row.x_max, row.y_max], dtype='float64')
        if not bool(np.isfinite(vals).all()):
            stats['n_nonfinite'] += 1
            unresolved_by_cls.setdefault(cls, set()).add(iid)
            continue
        x1, y1, x2, y2 = float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])
        if x2 < x1 or y2 < y1:
            stats['n_inverted'] += 1
            unresolved_by_cls.setdefault(cls, set()).add(iid)
            continue
        raw_w, raw_h = x2 - x1, y2 - y1
        if raw_w <= 0.0 or raw_h <= 0.0:
            stats['n_zero_size_raw'] += 1
            unresolved_by_cls.setdefault(cls, set()).add(iid)
            continue
        over = max(0.0, -x1, -y1, x2 - W, y2 - H)
        if over == 0.0:
            stats['n_in_bounds'] += 1
            cx1, cy1, cx2, cy2 = x1, y1, x2, y2
            kept_ratio = 1.0
        else:
            cx1 = min(max(x1, 0.0), W)
            cy1 = min(max(y1, 0.0), H)
            cx2 = min(max(x2, 0.0), W)
            cy2 = min(max(y2, 0.0), H)
            kept_w, kept_h = max(0.0, cx2 - cx1), max(0.0, cy2 - cy1)
            kept_ratio = float((kept_w * kept_h) / (raw_w * raw_h))
            if over <= float(oob_tol_px):
                stats['n_oob_le_1px'] += 1
            else:
                stats['n_oob_gt_1px'] += 1
                stats['oob_gt_1px_by_class'][cls] = stats['oob_gt_1px_by_class'].get(cls, 0) + 1
                oob_imgs_by_cls.setdefault(cls, set()).add(iid)
                stats['kept_area_ratio_gt_1px'].append(kept_ratio)
            if kept_w <= 0.0 or kept_h <= 0.0:
                stats['n_vanished_after_clip'] += 1
                unresolved_by_cls.setdefault(cls, set()).add(iid)
                continue

        b518 = boxes_orig_to_518([[cx1, cy1, cx2, cy2]], W, H)[0]
        vf = valid_frame_518(W, H)
        b518 = np.array([
            min(max(b518[0], vf[0]), vf[2]),
            min(max(b518[1], vf[1]), vf[3]),
            min(max(b518[2], vf[0]), vf[2]),
            min(max(b518[3], vf[1]), vf[3]),
        ], dtype='float64')
        if b518[2] <= b518[0] or b518[3] <= b518[1]:
            stats['n_vanished_after_clip'] += 1
            unresolved_by_cls.setdefault(cls, set()).add(iid)
            continue
        clean_rows.append(dict(
            image_id=iid, rad_id=rid, class_name=cls,
            W=int(W), H=int(H),
            orig_x1=cx1, orig_y1=cy1, orig_x2=cx2, orig_y2=cy2,
            x1_518=float(b518[0]), y1_518=float(b518[1]), x2_518=float(b518[2]), y2_518=float(b518[3]),
            over_px=float(over), kept_area_ratio=kept_ratio,
        ))

    stats['oob_gt_1px_images_by_class'] = {k: len(v) for k, v in sorted(oob_imgs_by_cls.items())}
    ratios = stats.pop('kept_area_ratio_gt_1px')
    stats['oob_gt_1px_kept_area_min'] = float(min(ratios)) if ratios else None
    stats['oob_gt_1px_kept_area_median'] = float(np.median(ratios)) if ratios else None
    stats['unresolved_images_by_class'] = {k: len(v) for k, v in sorted(unresolved_by_cls.items())}
    import pandas as pd
    cols = ['image_id', 'rad_id', 'class_name', 'W', 'H', 'orig_x1', 'orig_y1', 'orig_x2', 'orig_y2',
            'x1_518', 'y1_518', 'x2_518', 'y2_518', 'over_px', 'kept_area_ratio']
    out_df = pd.DataFrame(clean_rows, columns=cols) if clean_rows else pd.DataFrame(columns=cols)
    return out_df, stats, unresolved_by_cls


def size_bucket_name(short_patch):
    v = float(short_patch)
    if v < 1.0:
        return 'lt_1_patch'
    if v < 2.0:
        return '1_to_2_patch'
    return 'ge_2_patch'


def box_patch_metrics(boxes_518, patch=C.PATCH, grid=C.GRID):
    '''Cho mảng hộp liên tục [N, 4] trên khung 518 -> dict các mảng w_patch, h_patch, short_patch, area_patch2, n_centers, zero_center, bucket.'''
    b = np.asarray(boxes_518, dtype='float64').reshape(-1, 4)
    n = int(b.shape[0])
    if n == 0:
        return dict(
            w_patch=np.zeros(0, dtype='float64'), h_patch=np.zeros(0, dtype='float64'),
            short_patch=np.zeros(0, dtype='float64'), area_patch2=np.zeros(0, dtype='float64'),
            n_centers=np.zeros(0, dtype='int64'), zero_center=np.zeros(0, dtype=bool),
            buckets=[],
        )
    w_p = (b[:, 2] - b[:, 0]) / float(patch)
    h_p = (b[:, 3] - b[:, 1]) / float(patch)
    s_p = np.minimum(w_p, h_p)
    a_p = w_p * h_p
    centers = 7.0 + float(patch) * np.arange(int(grid), dtype='float64')
    # Đếm số tâm patch (7 + 14j, 7 + 14i) nằm trong từng hộp [x1, y1, x2, y2]
    nx = ((centers[None, :] >= b[:, 0:1]) & (centers[None, :] <= b[:, 2:3])).sum(axis=1)
    ny = ((centers[None, :] >= b[:, 1:2]) & (centers[None, :] <= b[:, 3:4])).sum(axis=1)
    n_c = (nx * ny).astype('int64')
    z_c = (n_c == 0)
    buckets = [size_bucket_name(v) for v in s_p.tolist()]
    return dict(w_patch=w_p, h_patch=h_p, short_patch=s_p, area_patch2=a_p,
                n_centers=n_c, zero_center=z_c, buckets=buckets)


def summarize_box_sizes(boxes_518, image_ids_per_box, n_total_images_in_split):
    '''Tổng hợp P10/P25/P50/P75/P90, tỷ lệ 3 nhóm cạnh ngắn, tỷ lệ không chứa tâm patch, số ảnh dương và số ảnh nhiều ổ.'''
    m = box_patch_metrics(boxes_518)
    n_boxes = int(len(m['short_patch']))
    img_counts = {}
    for iid in image_ids_per_box:
        img_counts[iid] = img_counts.get(iid, 0) + 1
    n_pos_images = len(img_counts)
    n_multi_images = sum(1 for c in img_counts.values() if c >= 2)
    if n_boxes == 0:
        return dict(
            n_total_images=int(n_total_images_in_split),
            n_pos_images=0, n_multi_box_images=0, n_boxes=0,
            short_p10=float('nan'), short_p25=float('nan'), short_p50=float('nan'),
            short_p75=float('nan'), short_p90=float('nan'),
            area_p10=float('nan'), area_p50=float('nan'), area_p90=float('nan'),
            w_p50_px518=float('nan'), h_p50_px518=float('nan'),
            share_lt_1_patch=float('nan'), share_1_to_2_patch=float('nan'), share_ge_2_patch=float('nan'),
            n_lt_1_patch=0, n_1_to_2_patch=0, n_ge_2_patch=0,
            share_zero_patch_center=float('nan'), n_zero_patch_center=0,
        )
    qs_s = np.percentile(m['short_patch'], [10, 25, 50, 75, 90])
    qs_a = np.percentile(m['area_patch2'], [10, 50, 90])
    n_lt1 = sum(1 for b in m['buckets'] if b == 'lt_1_patch')
    n_1to2 = sum(1 for b in m['buckets'] if b == '1_to_2_patch')
    n_ge2 = sum(1 for b in m['buckets'] if b == 'ge_2_patch')
    n_zc = int(m['zero_center'].sum())
    return dict(
        n_total_images=int(n_total_images_in_split),
        n_pos_images=int(n_pos_images),
        n_multi_box_images=int(n_multi_images),
        n_boxes=n_boxes,
        short_p10=float(qs_s[0]), short_p25=float(qs_s[1]), short_p50=float(qs_s[2]),
        short_p75=float(qs_s[3]), short_p90=float(qs_s[4]),
        area_p10=float(qs_a[0]), area_p50=float(qs_a[1]), area_p90=float(qs_a[2]),
        w_p50_px518=float(np.median(m['w_patch']) * C.PATCH),
        h_p50_px518=float(np.median(m['h_patch']) * C.PATCH),
        share_lt_1_patch=float(n_lt1 / n_boxes),
        share_1_to_2_patch=float(n_1to2 / n_boxes),
        share_ge_2_patch=float(n_ge2 / n_boxes),
        n_lt_1_patch=int(n_lt1), n_1_to_2_patch=int(n_1to2), n_ge_2_patch=int(n_ge2),
        share_zero_patch_center=float(n_zc / n_boxes),
        n_zero_patch_center=n_zc,
    )


def verify_synthetic_markers():
    '''Kiểm thực nghiệm geometry (§2A.2 mục 4): đặt marker sáng ở góc, sát biên đệm, nốt nhỏ <14 px, trên ảnh ngang / dọc / kích thước lẻ,
       chạy qua đúng chuỗi resize letterbox của kho 85 (`crop_store.letterbox` 1022 -> 518) và đối chiếu tâm sáng thực tế với hộp biến đổi.'''
    cases = [
        ('landscape_corner', 3056, 2446, (0.0, 0.0, 90.0, 90.0)),
        ('landscape_pad_border', 3056, 2000, (1200.0, 0.0, 1320.0, 80.0)),
        ('portrait_pad_border', 2100, 2950, (0.0, 1400.0, 85.0, 1500.0)),
        ('sub_14px_nodule', 2800, 2400, (1610.0, 1130.0, 1650.0, 1170.0)),     # ~40 px gốc -> ~7,4 px trên khung 518 (< 14 px)
        ('odd_dimensions', 2789, 2387, (1901.0, 1703.0, 1985.0, 1791.0)),
    ]
    results = []
    max_center_err = 0.0
    for name, W, H, (x1, y1, x2, y2) in cases:
        u8 = np.full((H, W), 20, dtype='uint8')
        ix1, iy1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        ix2, iy2 = min(W, max(ix1 + 1, int(np.ceil(x2)))), min(H, max(iy1 + 1, int(np.ceil(y2))))
        u8[iy1:iy2, ix1:ix2] = 245
        # Chạy chuỗi letterbox 1022 -> 518 BICUBIC của kho 85 (không cần cv2 để chạy mọi môi trường CPU)
        im_mid = CS.letterbox(Image.fromarray(u8, mode='L'), C.MID_SIZE)
        im_518 = np.asarray(im_mid.resize((C.SIZE, C.SIZE), Image.BICUBIC), dtype='float64')
        bright = im_518 > 100.0
        assert bool(bright.any()), f'marker {name} bien mat sau resize -> DUNG'
        ys, xs = np.nonzero(bright)
        weights = im_518[ys, xs] - 20.0
        meas_cx = float(np.average(xs + 0.5, weights=weights))
        meas_cy = float(np.average(ys + 0.5, weights=weights))
        b518 = boxes_orig_to_518([[ix1, iy1, ix2, iy2]], W, H)[0]
        pred_cx = 0.5 * (b518[0] + b518[2])
        pred_cy = 0.5 * (b518[1] + b518[3])
        err = float(np.hypot(meas_cx - pred_cx, meas_cy - pred_cy))
        max_center_err = max(max_center_err, err)
        assert err <= 1.5, f'marker {name}: tam thuc ({meas_cx:.2f},{meas_cy:.2f}) lech hop 518 ({pred_cx:.2f},{pred_cy:.2f}) = {err:.2f} px -> DUNG'
        results.append(dict(case=name, W=W, H=H, short_px518=float(min(b518[2] - b518[0], b518[3] - b518[1])), center_err_px=err))
    return dict(n_cases=len(results), max_center_err_px=max_center_err, cases=results, passed=True)


def verify_sample_jpegs_internal(sample_jpeg_paths, size_map, boxes_518_by_image):
    '''Kiểm nội bộ vài phim train đại diện trên JPEG 518 thật (§2A.2 mục 4):
       xác nhận ảnh đúng 518x518, dải đệm letterbox bên ngoài khung ảnh thật tối (mean <= 8), vùng ảnh thật có độ tương phản,
       và mọi hộp biến đổi nằm trọn trong khung ảnh thật. Tuyệt đối KHÔNG trả về ảnh hay mã bệnh nhân/image_id.'''
    if not sample_jpeg_paths:
        return dict(checked=False, n_checked=0, n_anomalies=0, anomalies={})
    anomalies = {}
    pad_means = []
    inside_stds = []
    n_boxes_checked = 0
    for iid, jpath in sample_jpeg_paths.items():
        arr = np.asarray(Image.open(jpath).convert('L'), dtype='float64')
        if arr.shape != (C.SIZE, C.SIZE):
            anomalies['wrong_shape'] = anomalies.get('wrong_shape', 0) + 1
            continue
        W, H = size_map[iid]
        vf = valid_frame_518(W, H)
        ix1 = int(np.ceil(vf[0])) + 2
        iy1 = int(np.ceil(vf[1])) + 2
        ix2 = int(np.floor(vf[2])) - 2
        iy2 = int(np.floor(vf[3])) - 2
        inside = arr[max(0, iy1):min(C.SIZE, iy2), max(0, ix1):min(C.SIZE, ix2)]
        istd = float(inside.std()) if inside.size else 0.0
        inside_stds.append(istd)
        if istd < 5.0:
            anomalies['flat_inside'] = anomalies.get('flat_inside', 0) + 1
        # Nếu ảnh không vuông đủ rộng để có dải đệm >= 4 px, kiểm tra dải đệm thực sự là nền đen letterbox
        pad_vals = []
        if int(np.floor(vf[0])) >= 4:
            pad_vals.append(arr[:, :int(np.floor(vf[0])) - 1].ravel())
        if C.SIZE - int(np.ceil(vf[2])) >= 4:
            pad_vals.append(arr[:, int(np.ceil(vf[2])) + 1:].ravel())
        if int(np.floor(vf[1])) >= 4:
            pad_vals.append(arr[:int(np.floor(vf[1])) - 1, :].ravel())
        if C.SIZE - int(np.ceil(vf[3])) >= 4:
            pad_vals.append(arr[int(np.ceil(vf[3])) + 1:, :].ravel())
        if pad_vals:
            pm = float(np.concatenate(pad_vals).mean())
            pad_means.append(pm)
            if pm > 8.0:
                anomalies['bright_letterbox_pad'] = anomalies.get('bright_letterbox_pad', 0) + 1
        for b in boxes_518_by_image.get(iid, ()):
            n_boxes_checked += 1
            if not (b[0] >= vf[0] - 1e-6 and b[1] >= vf[1] - 1e-6 and b[2] <= vf[2] + 1e-6 and b[3] <= vf[3] + 1e-6 and b[2] > b[0] and b[3] > b[1]):
                anomalies['box_outside_valid_frame'] = anomalies.get('box_outside_valid_frame', 0) + 1
    return dict(
        checked=True,
        n_checked=len(sample_jpeg_paths),
        n_boxes_checked=n_boxes_checked,
        n_anomalies=int(sum(anomalies.values())),
        anomalies=anomalies,
        pad_mean_max=(float(max(pad_means)) if pad_means else None),
        inside_std_min=(float(min(inside_stds)) if inside_stds else None),
    )
