# -*- coding: utf-8 -*-
"""Hai sàn định vị cho P4 (ArrE R6 §1.3):
  1. Sàn toàn ảnh (frequency map 37x37 theo từng dấu hiệu, trọng số mỗi đơn vị train bằng nhau).
  2. Sàn trong vùng giải phẫu (histogram 16x16 theo toạ độ tương đối (u, v) trong bbox ROI chung của Loc, chỉ fit trên ROI train có P và N)."""
import numpy as np

from . import config as C
from . import data as D


def _assert_no_leakage(fit_units, eval_units, what):
    assert len(fit_units) > 0, f'{what}: tap fit prior rong -> DUNG'
    if eval_units is not None and len(eval_units) > 0:
        fit_subj = {u['subject_id'] for u in fit_units}
        ev_subj = {u['subject_id'] for u in eval_units}
        inter_s = fit_subj & ev_subj
        assert not inter_s, f'{what}: prior fit trung {len(inter_s)} benh nhan voi tap cham -> RO RI DU LIEU, DUNG'
        fit_ids = {u['dicom_id'] for u in fit_units}
        ev_ids = {u['dicom_id'] for u in eval_units}
        inter_d = fit_ids & ev_ids
        assert not inter_d, f'{what}: prior fit trung {len(inter_d)} anh voi tap cham -> RO RI DU LIEU, DUNG'


def fit_whole_image_prior(fit_units, eval_units=None, findings=C.FINDINGS, grid=C.GRID):
    '''Trung bình mặt nạ hợp L [grid, grid] của từng cặp (ảnh, finding) ở tập fit, trọng số mỗi cặp bằng nhau.
       Không dùng kết quả T/C, không làm trơn hay chọn ngưỡng.'''
    _assert_no_leakage(fit_units, eval_units, 'whole_image_prior')
    by_f = {f: [] for f in findings}
    for u in fit_units:
        if u['finding'] in by_f:
            by_f[u['finding']].append(np.asarray(u['mask'], dtype='float64'))
    maps = {}
    meta = {}
    for f in findings:
        ms = by_f[f]
        if not ms:
            m = np.full((int(grid), int(grid)), 1.0 / float(int(grid) * int(grid)), dtype='float64')
            maps[f] = m
            meta[f] = dict(n_units=0, constant_fallback=True, max_freq=float(m.max()), sum_freq=1.0)
        else:
            raw = np.mean(np.stack(ms, axis=0), axis=0)
            tot = float(raw.sum())
            assert tot > 0.0 and np.isfinite(tot), f'whole_image_prior {f}: tong bang 0 -> DUNG'
            maps[f] = raw
            meta[f] = dict(n_units=len(ms), constant_fallback=False, max_freq=float(raw.max()), sum_freq=tot)
    return dict(maps=maps, meta=meta, grid=int(grid), n_fit_units=len(fit_units),
                n_fit_patients=len({u['subject_id'] for u in fit_units}))


def _cell_uv_bins(roi_xyxy, mask_R, grid=C.GRID, bins=C.ROI_HIST_BINS):
    '''Cho mặt nạ ROI R [grid, grid] bool và hộp liên tục roi_xyxy [4], trả về toạ độ bin (iy, ix, bv, bu) của mọi ô trong R.'''
    ys, xs = np.nonzero(mask_R)
    if ys.size == 0:
        return ys, xs, np.zeros(0, dtype='int64'), np.zeros(0, dtype='int64')
    x1, y1, x2, y2 = [float(v) for v in np.asarray(roi_xyxy, dtype='float64').reshape(4)]
    cx = (xs.astype('float64') + 0.5) / float(grid)
    cy = (ys.astype('float64') + 0.5) / float(grid)
    w = max(x2 - x1, 1e-12)
    h = max(y2 - y1, 1e-12)
    u = np.clip((cx - x1) / w, 0.0, 1.0 - 1e-12)
    v = np.clip((cy - y1) / h, 0.0, 1.0 - 1e-12)
    bu = np.clip(np.floor(u * int(bins)).astype('int64'), 0, int(bins) - 1)
    bv = np.clip(np.floor(v * int(bins)).astype('int64'), 0, int(bins) - 1)
    return ys, xs, bv, bu


def fit_within_roi_prior(fit_units, roi_boxes_by_dicom, region_names, eval_units=None, findings=C.FINDINGS,
                         roi_map=C.ROI_MAP, grid=C.GRID, bins=C.ROI_HIST_BINS):
    '''Dựng histogram 16x16 theo toạ độ tương đối (u, v) trong bbox giải phẫu cho từng (finding, tên ROI).
       Chỉ dùng các ROI ở train có cả P (nP > 0) và N (nN > 0). Bin trống nhận tỷ lệ dương gộp của ROI đó trên train;
       nếu cả nhóm thiếu mẫu (0 ROI hợp lệ), dùng prior hằng 0,5 và ghi cờ constant_fallback=True.'''
    _assert_no_leakage(fit_units, eval_units, 'within_roi_prior')
    reg_idx = {name: i for i, name in enumerate(region_names)}
    pos_acc = {}
    tot_acc = {}
    n_rois_used = {}
    n_rois_skipped = {}
    for f in findings:
        for rname in roi_map[f]:
            assert rname in reg_idx, f'ROI {rname!r} khong co trong 36 vung {region_names} -> DUNG'
            key = (f, rname)
            pos_acc[key] = np.zeros((int(bins), int(bins)), dtype='float64')
            tot_acc[key] = np.zeros((int(bins), int(bins)), dtype='float64')
            n_rois_used[key] = 0
            n_rois_skipped[key] = 0

    for u in fit_units:
        f = u['finding']
        if f not in roi_map:
            continue
        assert u['dicom_id'] in roi_boxes_by_dicom, f"thieu ROI chung cho anh fit {u['dicom_id']} -> DUNG"
        boxes36 = roi_boxes_by_dicom[u['dicom_id']]
        L = np.asarray(u['mask'], dtype=bool)
        for rname in roi_map[f]:
            key = (f, rname)
            rbox = boxes36[reg_idx[rname]]
            R = D.roi_mask(rbox, u['W'], u['H'], grid=grid)
            nP = int((L & R).sum())
            nN = int((R & (~L)).sum())
            if nP <= 0 or nN <= 0:
                n_rois_skipped[key] += 1
                continue
            ys, xs, bv, bu = _cell_uv_bins(rbox, R, grid=grid, bins=bins)
            np.add.at(tot_acc[key], (bv, bu), 1.0)
            np.add.at(pos_acc[key], (bv, bu), L[ys, xs].astype('float64'))
            n_rois_used[key] += 1

    hists = {}
    meta = {}
    for key in sorted(pos_acc):
        tot = tot_acc[key]
        pos = pos_acc[key]
        if n_rois_used[key] == 0 or float(tot.sum()) <= 0.0:
            hist = np.full((int(bins), int(bins)), 0.5, dtype='float64')
            meta[f'{key[0]}::{key[1]}'] = dict(
                finding=key[0], roi=key[1], n_rois_used=0, n_rois_skipped=int(n_rois_skipped[key]),
                base_rate=0.5, n_empty_bins=int(bins * bins), constant_fallback=True,
            )
        else:
            base_rate = float(pos.sum() / tot.sum())
            empty = tot <= 0.0
            hist = np.where(empty, base_rate, pos / np.maximum(tot, 1.0))
            meta[f'{key[0]}::{key[1]}'] = dict(
                finding=key[0], roi=key[1], n_rois_used=int(n_rois_used[key]), n_rois_skipped=int(n_rois_skipped[key]),
                base_rate=base_rate, n_empty_bins=int(empty.sum()), constant_fallback=False,
            )
        hists[key] = hist
    return dict(hists=hists, meta=meta, grid=int(grid), bins=int(bins), n_fit_units=len(fit_units),
                n_fit_patients=len({u['subject_id'] for u in fit_units}))


def lookup_within_roi_prior(prior_roi, finding, roi_name, roi_xyxy, mask_R):
    '''Tra bản đồ điểm [grid, grid] trong ROI R từ histogram 16x16 của (finding, roi_name) bằng chính bbox ROI chung của bệnh nhân.'''
    grid = int(prior_roi['grid'])
    bins = int(prior_roi['bins'])
    hist = prior_roi['hists'][(finding, roi_name)]
    out = np.zeros((grid, grid), dtype='float64')
    ys, xs, bv, bu = _cell_uv_bins(roi_xyxy, mask_R, grid=grid, bins=bins)
    if ys.size:
        out[ys, xs] = hist[bv, bu]
    return out
