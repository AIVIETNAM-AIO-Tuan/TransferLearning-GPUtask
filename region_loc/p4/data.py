# -*- coding: utf-8 -*-
"""Nạp bảng MS-CXR, kiểm split / bệnh nhân / view / nhóm giữ riêng module 91, và dựng đơn vị (dicom_id, category_name) + mặt nạ ROI."""
import hashlib
import json
import numpy as np
import pandas as pd

from .. import config as C0
from .. import geometry as G
from .. import maps as MP
from .. import tables as T
from . import config as C


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def md5_file(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def _norm_subject_id(val):
    s = str(val).strip()
    if s.startswith('p') and s[1:].isdigit():
        return int(s[1:])
    if s.isdigit():
        return int(s)
    return s


def read_order_with_view(order_path, view_resolved_path=None):
    '''Đọc emb_index.parquet (+ cxrlt_view_resolved.parquet nếu có, đúng quy tắc C0 của 78u) -> DataFrame có dicom_id, subject_id, study_id, split, view_group.'''
    df = pd.read_parquet(order_path)
    need = {'dicom_id', 'subject_id', 'study_id', 'split'}
    assert need <= set(df.columns), f'emb_index thieu cot {need - set(df.columns)} -> DUNG'
    cols = ['dicom_id', 'subject_id', 'study_id', 'split'] + (['view_group'] if 'view_group' in df.columns else [])
    df = df[cols].copy()
    df['dicom_id'] = df['dicom_id'].astype(str)
    df['subject_id'] = [_norm_subject_id(v) for v in df['subject_id'].tolist()]
    assert not df['dicom_id'].duplicated().any() and set(C0.SPLITS) <= set(df['split'].unique()), 'emb_index trung dicom_id hoac thieu split -> DUNG'
    if view_resolved_path is not None:
        vr = pd.read_parquet(view_resolved_path, columns=['dicom_id', 'view_group']).copy()
        vr['dicom_id'] = vr['dicom_id'].astype(str)
        assert not vr['dicom_id'].duplicated().any(), 'cxrlt_view_resolved trung dicom_id -> DUNG'
        vr_map = vr.set_index('dicom_id')['view_group']
        assert df['dicom_id'].isin(vr_map.index).all(), 'cxrlt_view_resolved thieu anh cua emb_index -> DUNG'
        df['view_group'] = df['dicom_id'].map(vr_map)
    elif 'view_group' not in df.columns:
        df['view_group'] = 'frontal'
    return df


def check_split_disjoint(df, what='MS-CXR'):
    '''Kiểm tập bệnh nhân giữa các split rời nhau hoàn toàn.'''
    by_sp = {sp: set(g['subject_id'].tolist()) for sp, g in df.groupby('split')}
    splits = sorted(by_sp)
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            inter = by_sp[a] & by_sp[b]
            assert not inter, f'{what}: {len(inter)} benh nhan nam o ca {a} va {b} -> DUNG'
    return {sp: len(s) for sp, s in by_sp.items()}


def load_targets_91(table_path, manifest_path=None, order=None, strict_hash=True):
    '''Đọc bảng đích train của module 91 -> (subj_sup, subj_hold, stats). Mở rộng giu_rieng theo subject_id trên toàn bộ order.'''
    if strict_hash:
        got_sha = sha256_file(table_path)
        assert got_sha == C.TARGETS_91_TABLE[1], (
            f'dich_ton_thuong_train_v1: sha256 {got_sha[:12]} KHAC ban ghim {C.TARGETS_91_TABLE[1][:12]} -> DUNG')
    tab = pd.read_parquet(table_path)
    req = {'dicom_id', 'nguon', 'loai', 'x1', 'y1', 'x2', 'y2', 'W', 'H', 'tokens', 'giu_rieng'}
    assert req <= set(tab.columns), f'bang dich 91 thieu cot {req - set(tab.columns)} -> DUNG'
    tab = tab.copy()
    tab['dicom_id'] = tab['dicom_id'].astype(str)
    if manifest_path is not None:
        man = json.load(open(manifest_path, encoding='utf-8'))
        assert tuple(man['token']) == C.TOKENS_91 and int(man['n_hang']) == len(tab) and int(man['n_anh']) == int(tab['dicom_id'].nunique()), (
            'manifest 91 khong khop bang dich / danh sach 9 token -> DUNG')
        if strict_hash:
            assert man['sha256']['bang'] == C.TARGETS_91_TABLE[1], 'manifest 91 sha256 khac ban ghim -> DUNG'
    giu_per_img = tab.groupby('dicom_id')['giu_rieng'].agg(['min', 'max'])
    assert bool((giu_per_img['min'] == giu_per_img['max']).all()), 'giu_rieng khac nhau trong cung mot anh -> DUNG'
    assert order is not None, 'load_targets_91 can bang order (emb_index) de gan subject_id -> DUNG'
    ord_idx = order.set_index('dicom_id')[['subject_id', 'split']]
    assert tab['dicom_id'].isin(ord_idx.index).all(), 'bang dich 91 co anh ngoai emb_index -> DUNG'
    joined = tab[['dicom_id', 'giu_rieng']].drop_duplicates('dicom_id').join(ord_idx, on='dicom_id')
    assert set(joined['split'].unique()) <= {'train'}, f"bang dich 91 chua anh ngoai split train: {sorted(joined['split'].unique())} -> DUNG"
    subj_hold = set(joined.loc[joined['giu_rieng'].astype(bool), 'subject_id'].tolist())
    subj_sup = set(joined.loc[~joined['giu_rieng'].astype(bool), 'subject_id'].tolist())
    assert not (subj_hold & subj_sup), f'91: {len(subj_hold & subj_sup)} benh nhan vua giu_rieng vua nhan supervision -> DUNG'
    # Mở rộng theo subject_id sang mọi ảnh trong order của các bệnh nhân giữ riêng
    held_out_all_dicoms = set(order.loc[order['subject_id'].isin(subj_hold), 'dicom_id'].tolist())
    sup_all_dicoms = set(order.loc[order['subject_id'].isin(subj_sup), 'dicom_id'].tolist())
    assert not (held_out_all_dicoms & sup_all_dicoms), '91: dicom_id giu_rieng chong lan supervision -> DUNG'
    if strict_hash:
        assert (len(tab) == C.TARGETS_91_COUNTS['n_rows'] and int(tab['dicom_id'].nunique()) == C.TARGETS_91_COUNTS['n_images']
                and len(subj_hold | subj_sup) == C.TARGETS_91_COUNTS['n_patients_any']
                and len(subj_hold) == C.TARGETS_91_COUNTS['n_patients_held_out']), (
            f'so dem bang dich 91 khac ban ghim {C.TARGETS_91_COUNTS} -> DUNG')
    stats = dict(
        n_rows=int(len(tab)),
        n_images=int(tab['dicom_id'].nunique()),
        n_patients_any=int(len(subj_hold | subj_sup)),
        n_patients_sup=int(len(subj_sup)),
        n_patients_held_out=int(len(subj_hold)),
        n_images_held_out_in_91=int(joined['giu_rieng'].astype(bool).sum()),
        n_images_held_out_expanded_order=int(len(held_out_all_dicoms)),
        sha256=sha256_file(table_path),
    )
    return subj_sup, subj_hold, stats


def audit_views(ms_df, order_df, meta_path=None):
    '''Đối chiếu view_group (đường forward 78x: frontal -> neo=1) với ViewPosition trong metadata MIMIC-CXR-JPG trước khi chấm.'''
    imgs = ms_df[['dicom_id', 'split']].drop_duplicates('dicom_id').copy()
    vg_map = order_df.set_index('dicom_id')['view_group']
    imgs['view_group'] = imgs['dicom_id'].map(vg_map).fillna('frontal').astype(str)
    imgs['neo'] = (imgs['view_group'] == 'frontal').astype('float32')
    meta_info = {'checked': False, 'n_missing_vp': 0, 'n_non_frontal_vp': 0, 'n_mismatch_neo_vs_vp': 0, 'by_split_vp': {}}
    if meta_path is not None:
        m = pd.read_csv(meta_path, usecols=['dicom_id', 'ViewPosition'])
        m['dicom_id'] = m['dicom_id'].astype(str)
        m = m[m['dicom_id'].isin(set(imgs['dicom_id']))].drop_duplicates('dicom_id').set_index('dicom_id')
        assert len(m) == len(imgs), f'metadata thieu {len(imgs) - len(m)} anh MS-CXR -> DUNG'
        vp = imgs['dicom_id'].map(m['ViewPosition']).fillna('MISSING').astype(str)
        imgs['view_position'] = vp
        vp_frontal = vp.isin(('AP', 'PA'))
        mismatch = (imgs['neo'] > 0.5) != vp_frontal
        by_sp = {f'{sp}:{v}': int(n) for (sp, v), n in imgs.groupby(['split', 'view_position']).size().items()}
        meta_info = {
            'checked': True,
            'n_missing_vp': int((vp == 'MISSING').sum()),
            'n_non_frontal_vp': int((~vp_frontal).sum()),
            'n_mismatch_neo_vs_vp': int(mismatch.sum()),
            'by_split_vp': by_sp,
        }
    neo_map = dict(zip(imgs['dicom_id'].tolist(), imgs['neo'].tolist()))
    audit = {
        'n_images': int(len(imgs)),
        'by_split_view_group': {f'{sp}:{v}': int(n) for (sp, v), n in imgs.groupby(['split', 'view_group']).size().items()},
        'n_non_frontal_view_group': int((imgs['view_group'] != 'frontal').sum()),
        'metadata': meta_info,
    }
    return neo_map, audit


def box_mask_with_stats(boxes_norm, grid=C.GRID):
    '''boxes_norm [m, 4] chuẩn hoá [0, 1] -> (union_mask [grid, grid] bool, dict fallback counts).
       Chặn cứng nếu toạ độ ngoài [0, 1] (tránh lỗi truyền nhầm toạ độ pixel khung 518 như thể đã chuẩn hoá).'''
    b = np.asarray(boxes_norm, dtype='float64').reshape(-1, 4)
    assert b.shape[0] >= 1 and bool(np.isfinite(b).all()), f'boxes_norm khong huu han / rong: {b.shape} -> DUNG'
    assert bool((b[:, 0] >= -1e-9).all() and (b[:, 1] >= -1e-9).all() and (b[:, 2] <= 1.0 + 1e-9).all() and (b[:, 3] <= 1.0 + 1e-9).all()), (
        f'box_mask_with_stats: toa do ngoai [0, 1] (min={b.min():.4f}, max={b.max():.4f}) — kiem xem co truyen nham toa do pixel 518 khong -> DUNG')
    assert bool(((b[:, 2] >= b[:, 0]) & (b[:, 3] >= b[:, 1])).all()), 'box_mask_with_stats: hop dao canh (x2 < x1 hoac y2 < y1) -> DUNG'
    b = np.clip(b, 0.0, 1.0)
    c = (np.arange(int(grid), dtype='float64') + 0.5) / float(grid)
    out = np.zeros((int(grid), int(grid)), dtype=bool)
    fb_x = fb_y = fb_any = 0
    for x1, y1, x2, y2 in b:
        mx = (c >= x1) & (c <= x2)
        my = (c >= y1) & (c <= y2)
        fx, fy = (not bool(mx.any())), (not bool(my.any()))
        if fx:
            mx = np.zeros(int(grid), dtype=bool)
            mx[min(int(grid) - 1, max(0, int((x1 + x2) / 2.0 * int(grid))))] = True
            fb_x += 1
        if fy:
            my = np.zeros(int(grid), dtype=bool)
            my[min(int(grid) - 1, max(0, int((y1 + y2) / 2.0 * int(grid))))] = True
            fb_y += 1
        if fx or fy:
            fb_any += 1
        out |= my[:, None] & mx[None, :]
    assert np.array_equal(out, MP.box_mask(b, int(grid))), 'box_mask_with_stats lech maps.box_mask -> DUNG'
    return out, dict(n_boxes=int(b.shape[0]), fallback_x=fb_x, fallback_y=fb_y, fallback_any=fb_any)


def valid_image_mask(W, H, grid=C.GRID):
    '''Mặt nạ tâm ô thuộc phần ảnh thật sau letterbox 1022 (loại dải đệm đen). row=y, col=x.'''
    rect = G.to_frame([0.0], [0.0], [float(W)], [float(H)], [float(W)], [float(H)])[0]
    c = (np.arange(int(grid), dtype='float64') + 0.5) / float(grid)
    mx = (c >= rect[0]) & (c <= rect[2])
    my = (c >= rect[1]) & (c <= rect[3])
    return my[:, None] & mx[None, :]


def roi_mask(roi_xyxy, W, H, grid=C.GRID):
    '''Rasterize hộp ROI giải phẫu chuẩn hoá [0, 1] theo tâm ô (KHÔNG fallback hộp nhỏ) và giao với phần ảnh thật sau letterbox.'''
    r = np.asarray(roi_xyxy, dtype='float64').reshape(4)
    assert bool(np.isfinite(r).all()) and r.min() >= -1e-9 and r.max() <= 1.0 + 1e-9 and r[2] >= r[0] and r[3] >= r[1], (
        f'roi_mask: hop ROI khong hop le {r.tolist()} -> DUNG')
    r = np.clip(r, 0.0, 1.0)
    c = (np.arange(int(grid), dtype='float64') + 0.5) / float(grid)
    mx = (c >= r[0]) & (c <= r[2])
    my = (c >= r[1]) & (c <= r[3])
    return (my[:, None] & mx[None, :]) & valid_image_mask(W, H, grid=grid)


def build_units(ms_framed, neo_map=None, grid=C.GRID):
    '''Bảng MS-CXR đã qua tables.mscxr_frame -> danh sách đơn vị (dicom_id, category_name) cố định thứ tự + thống kê raster.'''
    req = {'dicom_id', 'category_name', 'subject_id', 'split', 'image_width', 'image_height', 'b1', 'b2', 'b3', 'b4'}
    assert req <= set(ms_framed.columns), f'ms_framed thieu cot {req - set(ms_framed.columns)} -> DUNG'
    units = []
    tot_boxes = fb_x = fb_y = fb_any = n_multi = 0
    for (dicom_id, finding), gr in ms_framed.groupby(['dicom_id', 'category_name'], sort=True):
        assert finding in C.FINDINGS, f'finding la {finding!r} -> DUNG'
        boxes = gr[['b1', 'b2', 'b3', 'b4']].to_numpy('float64')
        mask, st = box_mask_with_stats(boxes, grid=grid)
        tot_boxes += st['n_boxes']
        fb_x += st['fallback_x']
        fb_y += st['fallback_y']
        fb_any += st['fallback_any']
        if st['n_boxes'] >= 2:
            n_multi += 1
        enclosing = np.array([boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()], dtype='float64')
        W, H = int(gr['image_width'].iloc[0]), int(gr['image_height'].iloc[0])
        assert int(gr['image_width'].nunique()) == 1 and int(gr['image_height'].nunique()) == 1, 'anh co nhieu W/H trong MS-CXR -> DUNG'
        neo = float(1.0 if neo_map is None else neo_map.get(str(dicom_id), 1.0))
        units.append(dict(
            dicom_id=str(dicom_id),
            finding=str(finding),
            finding_idx=C.FINDINGS.index(str(finding)),
            token_idx=C.TOKENS_91.index(str(finding)),
            subject_id=_norm_subject_id(gr['subject_id'].iloc[0]),
            split=str(gr['split'].iloc[0]),
            W=W,
            H=H,
            neo=neo,
            n_boxes=int(st['n_boxes']),
            boxes_xyxy=boxes,
            enclosing_xyxy=enclosing,
            mask=mask,
            area=float(mask.mean()),
            fallback_x=int(st['fallback_x']),
            fallback_y=int(st['fallback_y']),
            fallback_any=int(st['fallback_any']),
        ))
    stats = dict(
        n_units=len(units),
        n_images=len({u['dicom_id'] for u in units}),
        n_patients=len({u['subject_id'] for u in units}),
        n_boxes=tot_boxes,
        n_single_box_units=len(units) - n_multi,
        n_multi_box_units=n_multi,
        n_fallback_x=fb_x,
        n_fallback_y=fb_y,
        n_fallback_any=fb_any,
    )
    return units, stats


def prepare_cohorts(mscxr_path, order_path, targets91_path, manifest91_path=None, view_resolved_path=None, meta_path=None,
                    check_pinned=True):
    '''Nạp và kiểm toàn bộ cohort MS-CXR + split CXR-LT + tập bệnh nhân module 91 -> dict cohorts & audit.'''
    order = read_order_with_view(order_path, view_resolved_path)
    ms_raw = T.attach_split(T.read_mscxr(mscxr_path), order, 'MS-CXR')
    check_split_disjoint(ms_raw, 'MS-CXR')
    got_counts = T.counts(ms_raw)
    if check_pinned:
        T.check_counts(ms_raw, C.MSCXR_COUNTS, 'MS-CXR')
    subj_sup_91, subj_hold_91, stats_91 = load_targets_91(
        targets91_path, manifest91_path, order=order, strict_hash=check_pinned)
    eval_subj = set(ms_raw.loc[ms_raw['split'].isin(('val', 'test')), 'subject_id'].tolist())
    overlap_sup = eval_subj & subj_sup_91
    overlap_hold = eval_subj & subj_hold_91
    assert not overlap_sup and not overlap_hold, (
        f'MS-CXR val/test trung benh nhan voi module 91 (sup={len(overlap_sup)}, hold={len(overlap_hold)}) -> DUNG')
    neo_map, view_audit = audit_views(ms_raw, order, meta_path=meta_path)
    ms_framed = T.mscxr_frame(ms_raw)

    ms_tr = ms_framed[ms_framed['split'] == 'train'].reset_index(drop=True)
    ms_va = ms_framed[ms_framed['split'] == 'val'].reset_index(drop=True)
    ms_te = ms_framed[ms_framed['split'] == 'test'].reset_index(drop=True)
    ms_vt = ms_framed[ms_framed['split'].isin(('val', 'test'))].reset_index(drop=True)
    ms_cal_eval = ms_tr[ms_tr['subject_id'].isin(subj_hold_91)].reset_index(drop=True)
    ms_cal_fit = ms_tr[~ms_tr['subject_id'].isin(subj_hold_91)].reset_index(drop=True)
    assert not (set(ms_cal_eval['subject_id']) & set(ms_cal_fit['subject_id'])), 'cal_eval va cal_fit trung benh nhan -> DUNG'

    u_tr, st_tr = build_units(ms_tr, neo_map)
    u_va, st_va = build_units(ms_va, neo_map)
    u_te, st_te = build_units(ms_te, neo_map)
    u_vt, st_vt = build_units(ms_vt, neo_map)
    u_cal_eval, st_cal_eval = build_units(ms_cal_eval, neo_map)
    u_cal_fit, st_cal_fit = build_units(ms_cal_fit, neo_map)
    if check_pinned:
        assert (len(u_tr) == C.MSCXR_UNIT_COUNTS['train'] and len(u_va) == C.MSCXR_UNIT_COUNTS['val']
                and len(u_te) == C.MSCXR_UNIT_COUNTS['test'] and len(u_vt) == C.MSCXR_UNIT_COUNTS['val_test']), (
            f'so don vi MS-CXR khac ban ghim {C.MSCXR_UNIT_COUNTS} -> DUNG')
    return dict(
        order=order,
        neo_map=neo_map,
        view_audit=view_audit,
        mscxr_counts=got_counts,
        targets_91=stats_91,
        subj_sup_91=subj_sup_91,
        subj_hold_91=subj_hold_91,
        units=dict(
            train=u_tr,
            val=u_va,
            test=u_te,
            val_test=u_vt,
            cal_eval=u_cal_eval,
            cal_fit=u_cal_fit,
        ),
        unit_stats=dict(
            train=st_tr,
            val=st_va,
            test=st_te,
            val_test=st_vt,
            cal_eval=st_cal_eval,
            cal_fit=st_cal_fit,
        ),
    )
