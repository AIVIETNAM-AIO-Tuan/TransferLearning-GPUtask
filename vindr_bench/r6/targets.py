# -*- coding: utf-8 -*-
"""Đích lưới 37x37 cho đầu dò Bước 2B (ArrE R6 §2B.2, §2C.1, §2C.3) — CPU, không gọi encoder, không đọc hộp test:
  - Dựng lại đúng phép gộp của 2A trên fit / val (ổ >= 2 bác sĩ ở IoU 0,30 + singleton) rồi ĐỐI CHIẾU với khoá 2A (`audit_primary_summary`,
    vân tay tách): lệch một số là dừng — 2B học trên đúng đích mà 2A đã kiểm.
  - Nhánh chính (`consensus`): đích = ổ đồng thuận, ignore cục bộ quanh singleton (= encode_image_targets của 2A).
  - Nhánh độ nhạy (`per_reader`): mỗi phim ba bản đích theo ba bác sĩ (khe theo rad_id tăng dần), mỗi bản = hộp Nodule/Mass của đúng bác sĩ đó
    (bỏ dòng trùng tuyệt đối), KHÔNG ignore; các ô còn lại là âm theo lượt đọc của người đó.
  - Thống kê bổ sung của §2C.1: tỷ lệ ô ignore trên riêng các phim có hộp, theo nhóm cỡ singleton, và ở val.
Mảng đích: cls int8 [N, 1369] (1 dương / 0 âm / -1 ignore / -2 ngoài khung), reg float32 [N, 1369, 4]; per_reader thêm trục khe [N, 3, ...].
Không ghi mã ảnh ra tệp / log."""
import numpy as np
import pandas as pd

from ..data import vindr as V
from . import audit as AUD
from . import config as C
from . import data as D
from . import detection as DET
from . import fusion as FUS
from . import geometry as GEO


class ProbeInputError(RuntimeError):
    """Đầu vào 2B không khớp khoá 2A (đích, tách, kích thước) -> dừng trước khi học."""


def _float_equal(a, b, rtol=1e-12):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a == b
    if isinstance(a, (int, float, np.integer, np.floating)) and isinstance(b, (int, float, np.integer, np.floating)):
        a, b = float(a), float(b)
        return a == b or abs(a - b) <= rtol * max(1.0, abs(a), abs(b))
    return a == b


def compare_summary(recomputed, locked):
    '''-> danh sách khoá lệch giữa thống kê dựng lại và `audit_primary_summary` của khoá 2A (rỗng = khớp).'''
    keys = sorted(set(recomputed) | set(locked))
    return [k for k in keys if k not in recomputed or k not in locked or not _float_equal(recomputed[k], locked[k])]


def load_test_sizes(test_chi_muc_path, test_ids):
    '''Kích thước (W=cols, H=rows) của 3.000 ảnh test từ `vd_test_chi_muc.parquet` (chỉ để quy đổi khung ảnh thật; KHÔNG đọc hộp test).'''
    cm = pd.read_parquet(test_chi_muc_path, columns=['khoa', 'cols', 'rows', 'anh_ok'])
    cm['khoa'] = cm['khoa'].astype(str).str.strip()
    if cm['khoa'].tolist() != list(test_ids):
        raise ProbeInputError('vd_test_chi_muc.parquet: thu tu / tap khoa test KHAC chi muc da kiem -> DUNG')
    if not bool(cm['anh_ok'].astype(bool).all()):
        raise ProbeInputError('vd_test_chi_muc.parquet: co anh_ok=False -> DUNG')
    return {str(r.khoa): (int(r.cols), int(r.rows)) for r in cm.itertuples(index=False)}


class _CandCache:
    '''Mặt nạ ứng viên + bản đích "phim không hộp" theo kích thước ảnh (phần lớn phim không có Nodule/Mass -> không mã hoá lại).'''
    def __init__(self):
        self._c = {}

    def base(self, W, H):
        k = (int(W), int(H))
        if k not in self._c:
            cand = DET.candidate_mask(W, H)
            self._c[k] = np.where(cand, np.int8(0), np.int8(-2)).reshape(-1)
        return self._c[k]


def _empty4():
    return np.zeros((0, 4), dtype='float64')


def encode_stack(ids, gt_by_img, sing_by_img, size_map, cache=None):
    '''Đích nhánh chính cho danh sách phim -> (cls int8 [N, 1369], reg float32 [N, 1369, 4], số hộp mất do đụng ô).'''
    cache = cache or _CandCache()
    n = len(ids)
    cls = np.empty((n, C.N_CELLS), dtype='int8')
    reg = np.zeros((n, C.N_CELLS, 4), dtype='float32')
    n_coll = 0
    for k, iid in enumerate(ids):
        W, H = size_map[iid]
        gt = np.asarray(gt_by_img.get(iid, _empty4()), dtype='float64').reshape(-1, 4)
        sg = np.asarray(sing_by_img.get(iid, _empty4()), dtype='float64').reshape(-1, 4)
        if gt.shape[0] == 0 and sg.shape[0] == 0:
            cls[k] = cache.base(W, H)
            continue
        e = DET.encode_image_targets(gt, sg, W, H)
        cls[k] = e['cls_target'].reshape(-1)
        reg[k] = e['reg_target'].reshape(-1, 4).astype('float32')
        n_coll += len(e['dropped_collision_gt_indices'])
    return cls, reg, n_coll


def reader_slots(ids, readers_by_img):
    '''Khe bác sĩ của từng phim = rad_id sắp tăng dần; mỗi phim train phải có đúng 3 bác sĩ (2A đã kiểm) -> {iid: (r0, r1, r2)}.'''
    out = {}
    for iid in ids:
        rs = sorted(readers_by_img.get(iid) or ())
        if len(rs) != C.TRAIN_READERS_PER_IMAGE:
            raise ProbeInputError(f'mot phim co {len(rs)} bac si doc (can {C.TRAIN_READERS_PER_IMAGE}) -> nhanh tung bac si DUNG')
        out[iid] = tuple(rs)
    return out


def reader_boxes(clean_df, ids, slots, class_name=C.PRIMARY_CLASS):
    '''Hộp 518 liên tục của từng bác sĩ (bỏ dòng trùng tuyệt đối cùng bác sĩ như 2A) -> {iid: [arr khe 0, arr khe 1, arr khe 2]}; phim không hộp: thiếu.'''
    sub = clean_df[(clean_df['class_name'] == class_name) & (clean_df['image_id'].isin(set(ids)))]
    raw = {}
    for r in sub.itertuples(index=False):
        box = (float(r.x1_518), float(r.y1_518), float(r.x2_518), float(r.y2_518))
        key = tuple(round(v, 9) for v in box)                       # = khoá trùng tuyệt đối của fusion._canonical_box_key; giữ toạ độ gốc
        raw.setdefault(str(r.image_id), {}).setdefault(str(r.rad_id), {}).setdefault(key, box)
    out = {}
    for iid, by_r in raw.items():
        unknown = set(by_r) - set(slots[iid])
        if unknown:
            raise ProbeInputError(f'hop cua {len(unknown)} bac si khong nam trong bo 3 bac si da doc phim -> DUNG')
        out[iid] = [np.asarray([by_r[rid][k] for k in sorted(by_r[rid])] if rid in by_r else [], dtype='float64').reshape(-1, 4)
                    for rid in slots[iid]]
    return out


def encode_per_reader(ids, rboxes, size_map, cache=None):
    '''Đích nhánh từng bác sĩ -> (cls int8 [N, 3, 1369], reg float32 [N, 3, 1369, 4], số hộp mất do đụng ô, số (phim, khe) có hộp).'''
    cache = cache or _CandCache()
    n, R = len(ids), C.TRAIN_READERS_PER_IMAGE
    cls = np.empty((n, R, C.N_CELLS), dtype='int8')
    reg = np.zeros((n, R, C.N_CELLS, 4), dtype='float32')
    n_coll = n_slots_with_box = 0
    for k, iid in enumerate(ids):
        W, H = size_map[iid]
        base = cache.base(W, H)
        per = rboxes.get(iid)
        for s in range(R):
            b = per[s] if per is not None else _empty4()
            if b.shape[0] == 0:
                cls[k, s] = base
                continue
            e = DET.encode_image_targets(b, _empty4(), W, H)
            cls[k, s] = e['cls_target'].reshape(-1)
            reg[k, s] = e['reg_target'].reshape(-1, 4).astype('float32')
            n_coll += len(e['dropped_collision_gt_indices'])
            n_slots_with_box += 1
    return cls, reg, n_coll, n_slots_with_box


def cell_counts(cls):
    c = np.asarray(cls)
    return dict(pos=int((c == 1).sum()), neg=int((c == 0).sum()), ignore=int((c == -1).sum()), non_candidate=int((c == -2).sum()))


def pos_weight_of(cls):
    cc = cell_counts(cls)
    return float(cc['neg'] / max(1, cc['pos']))


def _singleton_cells(sb, W, H):
    '''Số ô ứng viên một singleton gán ignore (tâm patch trong hộp + ô chứa tâm hộp) — tính riêng từng singleton, chưa gộp hợp.'''
    e = DET.encode_image_targets(_empty4(), np.asarray(sb, dtype='float64').reshape(1, 4), W, H)
    return int((e['cls_target'] == -1).sum())


def ignore_stats(ids, cls, gt_by_img, sing_by_img, size_map, any_box_ids):
    '''§2C.1: ô ignore trên cả tách, trên riêng các phim có hộp Nodule/Mass (bất kỳ bác sĩ), và theo nhóm cỡ singleton.'''
    cc = cell_counts(cls)
    cand_all = cc['pos'] + cc['neg'] + cc['ignore']
    sel = np.array([iid in any_box_ids for iid in ids], dtype=bool)
    cc_box = cell_counts(cls[sel]) if sel.any() else dict(pos=0, neg=0, ignore=0, non_candidate=0)
    cand_box = cc_box['pos'] + cc_box['neg'] + cc_box['ignore']
    by_bucket = {b: dict(n_singletons=0, n_images=0, ignore_cells_per_singleton_sum=0) for b in C.SIZE_BUCKETS}
    seen_img = {b: set() for b in C.SIZE_BUCKETS}
    for iid in ids:
        sb = np.asarray(sing_by_img.get(iid, _empty4()), dtype='float64').reshape(-1, 4)
        if sb.shape[0] == 0:
            continue
        W, H = size_map[iid]
        for box, bname in zip(sb, GEO.box_patch_metrics(sb)['buckets']):
            by_bucket[bname]['n_singletons'] += 1
            by_bucket[bname]['ignore_cells_per_singleton_sum'] += _singleton_cells(box, W, H)
            seen_img[bname].add(iid)
    for b in C.SIZE_BUCKETS:
        by_bucket[b]['n_images'] = len(seen_img[b])
    n_sing_only = sum(1 for iid in ids if np.asarray(gt_by_img.get(iid, _empty4())).reshape(-1, 4).shape[0] == 0
                      and np.asarray(sing_by_img.get(iid, _empty4())).reshape(-1, 4).shape[0] > 0)
    return dict(
        n_images=len(ids), candidate_cells=cand_all, **{f'{k}_cells': v for k, v in cc.items()},
        ignore_fraction_of_candidates=(cc['ignore'] / cand_all if cand_all else float('nan')),
        n_images_with_any_box=int(sel.sum()), n_singleton_only_images=int(n_sing_only),
        candidate_cells_images_with_box=cand_box, ignore_cells_images_with_box=cc_box['ignore'],
        ignore_fraction_images_with_box=(cc_box['ignore'] / cand_box if cand_box else float('nan')),
        singletons_by_size=by_bucket,
    )


def build_probe_inputs(cfg, parent_lock, with_per_reader=True, log=print):
    '''Dựng lại đích fit / val từ CSV train + chỉ mục kcb, đối chiếu khoá 2A, dựng đích hai nhánh. cfg = khoá của 2A (chỉ mục + CSV train);
       cấm hộp test. -> dict(fit_ids, val_ids, test_ids, size_map (train + test), fingerprints, consensus, per_reader | None, val_gt, val_sing,
       primary_summary, stats).'''
    for forbid_k in ('annotations_test_csv', 'image_labels_test_csv'):
        if cfg.get(forbid_k):
            raise ProbeInputError(f'buoc hoc 2B KHONG duoc nap {forbid_k} (chi luot cham CPU sau cung) -> DUNG')
    idx = D.load_index_and_splits(cfg)
    if not idx['test_index_checked']:
        raise ProbeInputError('can vd_test_chi_muc.parquet (kich thuoc anh test cho buoc du doan) -> DUNG')
    fp_lock = parent_lock.get('split_fingerprints')
    if AUD.canonical_sha256(idx['fingerprints']) != AUD.canonical_sha256(fp_lock):
        raise ProbeInputError('van tay tach fit / val / test KHAC khoa 2A -> DUNG')
    ann = D.load_and_audit_train_annotations(cfg['annotations_train_csv'], cfg['image_labels_train_csv'], idx['train_all_ids'],
                                             check_pinned=bool(cfg.get('check_pinned', True)))
    fit_ids, val_ids, test_ids = idx['fit_ids'], idx['val_ids'], idx['test_ids']
    size_map = dict(idx['size_map'])
    clean_df, _, unresolved = GEO.audit_and_clip_raw_boxes(ann['boxes_raw_df'], size_map, oob_tol_px=C.OOB_CLIP_TOL_PX)
    bad = set(unresolved.get(C.PRIMARY_CLASS, set())) | set(ann['inconsistent_images_by_class'].get(C.PRIMARY_CLASS, set()))
    if bad:
        raise ProbeInputError(f'{len(bad)} anh Nodule/Mass loi chua xu ly (khoa 2A ghi DUNG voi 0) -> DUNG')
    vote = ann['vote_ge2_images_by_class'][C.PRIMARY_CLASS]
    fit_f = FUS.fuse_split_class(clean_df, fit_ids, vote, C.PRIMARY_CLASS, iou_thr=C.FUSION_IOU_MAIN)
    val_f = FUS.fuse_split_class(clean_df, val_ids, vote, C.PRIMARY_CLASS, iou_thr=C.FUSION_IOU_MAIN)
    fit_gt = {i: fit_f['per_image'][i]['instances'] for i in fit_ids}
    fit_sg = {i: fit_f['per_image'][i]['singletons'] for i in fit_ids}
    val_gt = {i: val_f['per_image'][i]['instances'] for i in val_ids}
    val_sg = {i: val_f['per_image'][i]['singletons'] for i in val_ids}

    cache = _CandCache()
    fit_cls, fit_reg, fit_coll = encode_stack(fit_ids, fit_gt, fit_sg, size_map, cache)
    val_cls, val_reg, val_coll = encode_stack(val_ids, val_gt, val_sg, size_map, cache)
    cc_fit = cell_counts(fit_cls)
    pw_cons = float(cc_fit['neg'] / max(1, cc_fit['pos']))
    _, ora_b = AUD.build_oracle_b_predictions(val_ids, val_gt, val_sg, size_map)
    summary = dict(
        fit_images=len(fit_ids), fit_pos_images=fit_f['summary']['n_pos_images_fused'],
        fit_singleton_only_images=fit_f['summary']['n_singleton_only_images'], fit_clean_neg_images=fit_f['summary']['n_clean_neg_images'],
        fit_fused_instances=fit_f['summary']['n_fused_instances'], fit_pos_cells=cc_fit['pos'], fit_neg_cells=cc_fit['neg'],
        fit_ignore_cells=cc_fit['ignore'], fit_cell_collisions=fit_coll, fit_pos_weight=pw_cons,
        val_images=len(val_ids), val_pos_images=val_f['summary']['n_pos_images_fused'],
        val_singleton_only_images=val_f['summary']['n_singleton_only_images'], val_clean_neg_images=val_f['summary']['n_clean_neg_images'],
        val_fused_instances=val_f['summary']['n_fused_instances'],
        oracle_b_recall_iou50=float(1.0 - ora_b['loss_fraction_iou50']), oracle_b_loss_fraction_iou50=ora_b['loss_fraction_iou50'],
    )
    diff = compare_summary(summary, parent_lock.get('audit_primary_summary') or {})
    if diff:
        raise ProbeInputError(f'dich dung lai KHAC khoa 2A o {diff} -> DUNG (2B phai hoc tren dung dich 2A da kiem)')

    prim = clean_df[clean_df['class_name'] == C.PRIMARY_CLASS]
    any_box = set(prim['image_id'].astype(str))
    stats = dict(
        consensus=dict(fit=ignore_stats(fit_ids, fit_cls, fit_gt, fit_sg, size_map, any_box),
                       val=ignore_stats(val_ids, val_cls, val_gt, val_sg, size_map, any_box),
                       fit_cell_collisions=fit_coll, val_cell_collisions=val_coll, pos_weight=pw_cons),
    )
    per_reader = None
    if with_per_reader:
        slots = reader_slots(fit_ids + val_ids, ann['readers_by_img'])
        rb = reader_boxes(clean_df, fit_ids + val_ids, slots)
        fr_cls, fr_reg, fr_coll, fr_nb = encode_per_reader(fit_ids, rb, size_map, cache)
        vr_cls, vr_reg, vr_coll, vr_nb = encode_per_reader(val_ids, rb, size_map, cache)
        n_raw = int(len(prim[prim['image_id'].isin(set(fit_ids))]))
        n_kept = sum(int(rb[i][s].shape[0]) for i in fit_ids if i in rb for s in range(C.TRAIN_READERS_PER_IMAGE))
        pw_r = pos_weight_of(fr_cls)
        per_reader = dict(fit_cls=fr_cls, fit_reg=fr_reg, val_cls=vr_cls, val_reg=vr_reg, pos_weight=pw_r)
        stats['per_reader'] = dict(fit_cells=cell_counts(fr_cls), val_cells=cell_counts(vr_cls), pos_weight=pw_r,
                                   fit_raw_boxes=n_raw, fit_boxes_after_exact_dedup=n_kept, fit_reader_slots_with_box=fr_nb,
                                   val_reader_slots_with_box=vr_nb, fit_cell_collisions=fr_coll, val_cell_collisions=vr_coll,
                                   slot_rule='rad_id tang dan trong tung phim (3 khe)')
    test_size = load_test_sizes(cfg['test_chi_muc'], test_ids)
    size_map.update(test_size)
    log(f"dich 2B dung lai khop khoa 2A ({len(summary)} truong) | fit {len(fit_ids):,} / val {len(val_ids):,} / test {len(test_ids):,} | "
        f"dong thuan: fit {cc_fit['pos']} o duong, {cc_fit['ignore']:,} o ignore, pos_weight {pw_cons:,.1f}"
        + (f" | tung bac si: fit {stats['per_reader']['fit_cells']['pos']} o duong / 3 ban dich, pos_weight {per_reader['pos_weight']:,.1f}"
           if per_reader else ''))
    return dict(fit_ids=fit_ids, val_ids=val_ids, test_ids=test_ids, size_map=size_map, fingerprints=idx['fingerprints'],
                consensus=dict(fit_cls=fit_cls, fit_reg=fit_reg, val_cls=val_cls, val_reg=val_reg, pos_weight=pw_cons),
                per_reader=per_reader, val_gt=val_gt, val_sing=val_sg, primary_summary=summary, stats=stats,
                test_md5_khoa=V.md5_keys(test_ids))
