# -*- coding: utf-8 -*-
"""Lượt chấm CPU của Bước 2B (ArrE R6 §2B.3 + §2C.2–§2C.5) — chạy SAU khi đủ 5 lượt encoder, mở hộp test lần đầu ở đây:
  - load_test_gt: hộp hội chẩn chính thức `annotations_test.csv` (giữ nguyên, không gộp, không ignore) -> hệ 518 qua khung ảnh thật; đối chiếu nhãn ảnh
    `image_labels_test.csv` và mốc 286 hộp / 176 phim.
  - prepare / ap_weighted: khớp từng ảnh MỘT lần, sắp nhóm điểm MỘT lần; mỗi lần bootstrap chỉ nhân trọng số ảnh (= gán ID tạm cho bản sao) rồi
    cộng dồn -> cùng số với detection._ap101_and_froc_from_Arrays (bộ kiểm so) nhưng không sắp lại mỗi lần.
  - paired_bootstrap: cùng bộ ảnh rút cho MỌI lượt (seed x encoder x recipe) -> hiệu chính = TB ba hiệu AP50 theo seed, CI phân vị.
  - swap_control: hoán đổi dự đoán giữa các phim cùng nhóm tỷ lệ W/H (nhóm theo ngũ phân vị của fit), quy đổi hộp qua khung ảnh thật, giữ score.
Không ghi mã ảnh ra tệp / log."""
import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import detection as DET
from . import geometry as GEO


class EvalInputError(RuntimeError):
    """Hộp / nhãn test không dùng được -> không chấm."""


# ---------------------------------------------------------------- hộp test hội chẩn

def load_test_gt(annot_csv, labels_csv, test_ids, test_size, check_pinned=True):
    '''-> (gt_by_img {iid: [k, 4] hệ 518}, thống kê). Nhãn ảnh Nodule/Mass dương mà không có hộp -> dừng (không biến thành ảnh âm).'''
    df = pd.read_csv(annot_csv)
    cm = {D._norm_token(c): c for c in df.columns}
    need = ('imageid', 'classname', 'xmin', 'ymin', 'xmax', 'ymax')
    if not all(k in cm for k in need):
        raise EvalInputError(f'{C.TEST_ANNOT_CSV} thieu cot {[k for k in need if k not in cm]}')
    img = df[cm['imageid']].astype(str).str.strip()
    cls = df[cm['classname']].astype(str).str.strip().map(lambda s: D._CLASS_ALIASES.get(D._norm_token(s)))
    if cls.isna().any():
        raise EvalInputError(f'{C.TEST_ANNOT_CSV} co lop la: {sorted(set(df.loc[cls.isna(), cm["classname"]].astype(str)))[:5]}')
    tset = set(test_ids)
    if set(img) - tset:
        raise EvalInputError(f'{C.TEST_ANNOT_CSV} co {len(set(img) - tset)} image_id ngoai 3.000 khoa test -> DUNG')
    sub = df[(cls == C.PRIMARY_CLASS).to_numpy()]
    coords = sub[[cm[k] for k in ('xmin', 'ymin', 'xmax', 'ymax')]].apply(pd.to_numeric, errors='coerce').to_numpy('float64')
    if not np.isfinite(coords).all():
        raise EvalInputError(f'{int((~np.isfinite(coords).all(axis=1)).sum())} hop Nodule/Mass test thieu toa do -> DUNG')
    raw = pd.DataFrame(dict(image_id=img[(cls == C.PRIMARY_CLASS).to_numpy()].to_numpy(),
                            rad_id=(sub[cm['radid']].astype(str).to_numpy() if 'radid' in cm else 'R_consensus'),
                            class_name=C.PRIMARY_CLASS, x_min=coords[:, 0], y_min=coords[:, 1], x_max=coords[:, 2], y_max=coords[:, 3]))
    clean, clip_stats, unresolved = GEO.audit_and_clip_raw_boxes(raw, test_size, oob_tol_px=C.OOB_CLIP_TOL_PX)
    if unresolved.get(C.PRIMARY_CLASS):
        raise EvalInputError(f'{len(unresolved[C.PRIMARY_CLASS])} anh test co hop Nodule/Mass loi khong sua duoc -> DUNG')
    gt = {iid: np.zeros((0, 4), dtype='float64') for iid in test_ids}
    for r in clean.itertuples(index=False):
        gt[str(r.image_id)] = np.vstack([gt[str(r.image_id)], [[r.x1_518, r.y1_518, r.x2_518, r.y2_518]]])
    n_box = int(sum(v.shape[0] for v in gt.values()))
    pos_box = {k for k, v in gt.items() if v.shape[0] > 0}

    lab = pd.read_csv(labels_csv)
    lm = {D._norm_token(c): c for c in lab.columns}
    lab_cls = next((c for c in lab.columns if D._CLASS_ALIASES.get(D._norm_token(c)) == C.PRIMARY_CLASS), None)
    if 'imageid' not in lm or lab_cls is None:
        raise EvalInputError(f'{C.TEST_LABELS_CSV} thieu cot image_id / Nodule/Mass')
    lab_img = lab[lm['imageid']].astype(str).str.strip()
    if set(lab_img) != tset or lab_img.duplicated().any():
        raise EvalInputError(f'{C.TEST_LABELS_CSV}: tap anh KHAC 3.000 khoa test hoac trung dong -> DUNG')
    pos_lab = set(lab_img[pd.to_numeric(lab[lab_cls], errors='coerce').fillna(0).to_numpy() > 0])
    lab_no_box, box_no_lab = pos_lab - pos_box, pos_box - pos_lab
    if lab_no_box:
        raise EvalInputError(f'{len(lab_no_box)} phim test nhan Nodule/Mass duong ma KHONG co hop -> DUNG (khong bien thanh anh am)')
    stats = dict(n_boxes=n_box, n_pos_images=len(pos_box), n_label_pos_images=len(pos_lab), n_box_without_image_label=len(box_no_lab),
                 n_oob_gt_1px=clip_stats['n_oob_gt_1px'], n_oob_le_1px=clip_stats['n_oob_le_1px'],
                 historical_boxes=C.HISTORICAL_REFS['test_nodule_mass_consensus_boxes'],
                 historical_pos_images=C.HISTORICAL_REFS['test_nodule_mass_pos_images'],
                 size_buckets={b: int(sum(1 for v in gt.values() for x in GEO.box_patch_metrics(v)['buckets'] if x == b)) for b in C.SIZE_BUCKETS})
    if check_pinned and (n_box != stats['historical_boxes'] or len(pos_box) != stats['historical_pos_images']):
        raise EvalInputError(f'hop test Nodule/Mass {n_box} / {len(pos_box)} phim KHAC moc {stats["historical_boxes"]} / '
                             f'{stats["historical_pos_images"]} -> DUNG, kiem nguon')
    return gt, stats


# ---------------------------------------------------------------- AP chuẩn bị sẵn (bootstrap nhanh, cùng số với bộ chấm gốc)

def prepare(ids, gt_by_img, preds, iou_thr=C.EVAL_IOU_50):
    '''Khớp từng ảnh (không ignore — test hội chẩn) + nhóm điểm toàn tập MỘT lần. -> dict(scores, tp, fp, img_idx, inv, n_grp, gt_counts).'''
    s_l, tp_l, fp_l, ii_l = [], [], [], []
    gt_counts = np.zeros(len(ids), dtype='float64')
    for k, iid in enumerate(ids):
        gb = np.asarray(gt_by_img.get(iid, np.zeros((0, 4))), dtype='float64').reshape(-1, 4)
        gt_counts[k] = gb.shape[0]
        p = preds.get(iid) or {}
        m = DET.match_single_image(p.get('boxes', np.zeros((0, 4))), p.get('scores', np.zeros(0)), gb, None, iou_thr=iou_thr,
                                   ignore_singletons=False, pred_tie_ids=p.get('cell_ids'))
        if m['scores'].size:
            s_l.append(m['scores']); tp_l.append(m['is_tp'].astype('float64')); fp_l.append(m['is_fp'].astype('float64'))
            ii_l.append(np.full(m['scores'].size, k, dtype='int64'))
    scores = np.concatenate(s_l) if s_l else np.zeros(0)
    uniq, inv = np.unique(-scores, return_inverse=True)
    return dict(scores=scores, tp=np.concatenate(tp_l) if tp_l else np.zeros(0), fp=np.concatenate(fp_l) if fp_l else np.zeros(0),
                img_idx=np.concatenate(ii_l) if ii_l else np.zeros(0, dtype='int64'), inv=inv, n_grp=int(uniq.size), gt_counts=gt_counts,
                n_images=len(ids))


def ap_weighted(prep, w=None, tp=None, fp=None, recall_points=C.RECALL_POINTS):
    '''AP 101 mốc + recall tại 1 FP/ảnh với trọng số ảnh w (None = 1; w_i = số lần ảnh i được rút). tp / fp thay nhãn TP / FP (hoán đổi).
       Nhóm điểm chỉ chứa detection trọng số 0 không đổi cộng dồn -> cùng AP với bộ chấm gốc (bộ kiểm so từng lần rút).'''
    tp = prep['tp'] if tp is None else tp
    fp = prep['fp'] if fp is None else fp
    if w is None:
        mult, n_gt, n_img = 1.0, float(prep['gt_counts'].sum()), float(prep['n_images'])
    else:
        mult, n_gt, n_img = w[prep['img_idx']], float(w @ prep['gt_counts']), float(w.sum())
    if n_gt <= 0:
        return dict(ap=float('nan'), recall_at_1fp=float('nan'), max_recall=float('nan'))
    if prep['n_grp'] == 0:
        return dict(ap=0.0, recall_at_1fp=0.0, max_recall=0.0)
    g_tp = np.bincount(prep['inv'], weights=tp * mult, minlength=prep['n_grp'])
    g_fp = np.bincount(prep['inv'], weights=fp * mult, minlength=prep['n_grp'])
    act = (g_tp > 0) | (g_fp > 0)
    if not act.any():
        return dict(ap=0.0, recall_at_1fp=0.0, max_recall=0.0)
    g_tp, g_fp = g_tp[act], g_fp[act]
    cum_tp, cum_fp = np.cumsum(g_tp), np.cumsum(g_fp)
    rec = cum_tp / n_gt
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    env = np.maximum.accumulate(prec[::-1])[::-1]
    idx = np.searchsorted(rec, np.linspace(0.0, 1.0, int(recall_points)), side='left')
    ap = float(np.where(idx < rec.size, env[np.minimum(idx, rec.size - 1)], 0.0).mean())
    ok = cum_fp / max(n_img, 1.0) <= 1.0 + 1e-12
    return dict(ap=ap, recall_at_1fp=float(rec[ok].max()) if ok.any() else 0.0, max_recall=float(rec[-1]))


def _ci(v):
    v = np.asarray(v, dtype='float64')
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v.size else [float('nan'), float('nan')]


def paired_bootstrap(n_images, gt_counts, preps, stats, n_boot=C.N_BOOT, seed=C.BOOT_SEED):
    '''preps = {tên lượt: prep}; stats = {tên thống kê: hàm(dict tên lượt -> AP) -> số}. Cùng bộ ảnh rút cho mọi lượt (như detection.bootstrap_ap:
       rng.integers(0, n, n) -> bincount). Lần rút không có ổ dương bị loại và đếm. -> dict(ci, draws_used, draws_dropped, values).'''
    rng = np.random.default_rng(int(seed))
    vals = {k: [] for k in stats}
    dropped = 0
    for _ in range(int(n_boot)):
        w = np.bincount(rng.integers(0, n_images, size=n_images), minlength=n_images).astype('float64')
        if float(w @ gt_counts) <= 0:
            dropped += 1
            continue
        ap = {k: ap_weighted(p, w)['ap'] for k, p in preps.items()}
        for k, f in stats.items():
            vals[k].append(f(ap))
    return dict(ci95={k: _ci(v) for k, v in vals.items()}, n_boot=int(n_boot), seed=int(seed), n_boot_used=int(n_boot) - dropped,
                n_boot_dropped_no_pos=dropped, values={k: np.asarray(v) for k, v in vals.items()})


# ---------------------------------------------------------------- đối chứng hoán đổi giữa các phim

def aspect_edges(fit_sizes, n_bins=C.SWAP_N_BINS):
    '''Biên nhóm tỷ lệ W/H = phân vị 1/n..(n-1)/n của fit, gộp biên trùng.'''
    ar = np.array([w / h for w, h in fit_sizes], dtype='float64')
    return np.unique(np.quantile(ar, np.arange(1, int(n_bins)) / float(n_bins)))


def swap_permutations(test_ids, test_size, edges, n_perm=C.SWAP_N_PERM, seed=C.SWAP_SEED):
    '''-> (donor [n_perm, n] chỉ số phim CHO của từng phim NHẬN, meta). Trong mỗi nhóm >= 2 phim: xáo theo (seed, p) rồi dịch vòng k ∈ [1, n-1]
       (không phim nào nhận dự đoán của chính nó); nhóm 1 phim giữ cố định và đếm. Chỉ dùng kích thước ảnh + seed.'''
    n = len(test_ids)
    ar = np.array([test_size[i][0] / test_size[i][1] for i in test_ids], dtype='float64')
    bins = np.searchsorted(edges, ar, side='right')
    groups = [np.flatnonzero(bins == g) for g in np.unique(bins)]
    donor = np.tile(np.arange(n, dtype='int64'), (int(n_perm), 1))
    for p in range(int(n_perm)):
        rng = np.random.default_rng([int(seed), p])
        for mem in groups:
            m = mem.size
            if m < 2:
                continue
            sh = rng.permutation(mem)
            k = int(rng.integers(1, m))
            donor[p, sh[(np.arange(m) + k) % m]] = sh
    fixed = int(sum(g.size for g in groups if g.size < 2))
    return donor, dict(n_bins_used=len(groups), bin_sizes=[int(g.size) for g in groups], n_fixed_images=fixed, edges=[float(e) for e in edges],
                       n_permutations=int(n_perm), seed=int(seed))


def map_boxes(boxes, size_from, size_to):
    '''Hộp 518 của phim cho -> toạ độ tương đối trong khung ảnh thật của nó -> khung ảnh thật của phim nhận.'''
    b = np.asarray(boxes, dtype='float64').reshape(-1, 4)
    fa, fb = GEO.valid_frame_518(*size_from), GEO.valid_frame_518(*size_to)
    sx, sy = (fb[2] - fb[0]) / (fa[2] - fa[0]), (fb[3] - fb[1]) / (fa[3] - fa[1])
    out = np.empty_like(b)
    out[:, 0] = fb[0] + (b[:, 0] - fa[0]) * sx
    out[:, 2] = fb[0] + (b[:, 2] - fa[0]) * sx
    out[:, 1] = fb[1] + (b[:, 1] - fa[1]) * sy
    out[:, 3] = fb[1] + (b[:, 3] - fa[1]) * sy
    return out


def swap_prepare(ids, gt_by_img, preds):
    '''Dự đoán từng phim sắp (-score, cell_id) như match_single_image, nối theo thứ tự phim; nhóm điểm toàn tập MỘT lần. Hoán vị chỉ đổi phim
       NHẬN của mỗi khối dự đoán -> tập điểm không đổi, chỉ nhãn TP / FP đổi -> dùng lại nhóm điểm.'''
    bx, sc, ci, cnt = [], [], [], np.zeros(len(ids), dtype='int64')
    for k, iid in enumerate(ids):
        p = preds.get(iid) or {}
        b = np.asarray(p.get('boxes', np.zeros((0, 4))), dtype='float64').reshape(-1, 4)
        s = np.asarray(p.get('scores', np.zeros(0)), dtype='float64').reshape(-1)
        c = np.asarray(p.get('cell_ids', np.arange(s.size)), dtype='int64').reshape(-1)
        o = np.lexsort((c, -s))
        bx.append(b[o]); sc.append(s[o]); ci.append(c[o]); cnt[k] = s.size
    ends = np.cumsum(cnt)
    scores = np.concatenate(sc) if sc else np.zeros(0)
    uniq, inv = np.unique(-scores, return_inverse=True)
    gt_counts = np.array([np.asarray(gt_by_img.get(i, np.zeros((0, 4)))).reshape(-1, 4).shape[0] for i in ids], dtype='float64')
    return dict(boxes=bx, cells=ci, scores=scores, start=ends - cnt, end=ends, inv=inv, n_grp=int(uniq.size), gt_counts=gt_counts,
                n_images=len(ids), gt_rows=np.flatnonzero(gt_counts > 0))


def swap_ap(sp, ids, test_size, gt_by_img, donor_row, iou_thr=C.EVAL_IOU_50):
    '''AP khi phim nhận i dùng dự đoán (đã quy đổi khung ảnh thật) của phim cho donor_row[i], chấm theo GT của phim nhận. Phim nhận không có ổ:
       mọi dự đoán nhận được là FP; chỉ phim nhận có ổ phải khớp lại.'''
    tp = np.zeros(sp['scores'].size, dtype='float64')
    fp = np.ones(sp['scores'].size, dtype='float64')
    for i in sp['gt_rows']:
        d = int(donor_row[i])
        s, e = int(sp['start'][d]), int(sp['end'][d])
        if e == s:
            continue
        b = sp['boxes'][d] if d == i else map_boxes(sp['boxes'][d], test_size[ids[d]], test_size[ids[i]])
        m = DET.match_single_image(b, sp['scores'][s:e], gt_by_img[ids[i]], None, iou_thr=iou_thr, ignore_singletons=False,
                                   pred_tie_ids=sp['cells'][d])
        tp[s:e] = m['is_tp']
        fp[s:e] = m['is_fp']
    return ap_weighted(sp, tp=tp, fp=fp)['ap']


def swap_distribution(sp, ids, test_size, gt_by_img, donor, true_ap):
    v = np.array([swap_ap(sp, ids, test_size, gt_by_img, donor[p]) for p in range(donor.shape[0])], dtype='float64')
    return dict(ap50_true=float(true_ap), swap_mean=float(v.mean()), swap_p2_5=float(np.percentile(v, 2.5)), swap_p97_5=float(np.percentile(v, 97.5)),
                swap_max=float(v.max()), p_value=float((1 + int((v >= true_ap).sum())) / (1 + v.size)), values=v)


# ---------------------------------------------------------------- điều phối lượt chấm

def _mean(xs):
    return float(np.mean(xs)) if len(xs) else float('nan')


def run_evaluation(test_ids, test_size, gt, gt_stats, fit_sizes, preds_by_enc, val_final_by_enc, n_boot=C.N_BOOT, boot_seed=C.BOOT_SEED,
                   n_perm=C.SWAP_N_PERM, swap_seed=C.SWAP_SEED, log=print):
    '''preds_by_enc = {encoder: {run_key: {iid: pred}}}; val_final_by_enc = {encoder: DataFrame val_final}. -> dict(detection, size_recall, swap
       (DataFrame), paired (dict), meta). Cùng bộ ảnh rút bootstrap + cùng hoán vị cho mọi lượt.'''
    import time
    t0 = time.time()
    a, b = C.PRIMARY_PAIR
    runs = [(e, rk) for e in C.PROBE_ENCODERS for rk in sorted(preds_by_enc[e])]
    name = lambda e, rk, thr: f'{e}|{rk}|{thr}'
    preps, ev = {}, {}
    for e, rk in runs:
        p = preds_by_enc[e][rk]
        for thr, iou in (('ap50', C.EVAL_IOU_50), ('ap75', C.EVAL_IOU_75)):
            preps[name(e, rk, thr)] = prepare(test_ids, gt, p, iou_thr=iou)
        ev[(e, rk)] = DET.evaluate_detections(test_ids, gt, p, singletons_by_img=None, iou_thr=C.EVAL_IOU_50, ignore_singletons=False)
        ap_prep = ap_weighted(preps[name(e, rk, 'ap50')])
        assert abs(ap_prep['ap'] - ev[(e, rk)]['ap']) <= 1e-12 and abs(ap_prep['recall_at_1fp'] - ev[(e, rk)]['recall_at_1fp']) <= 1e-12, (
            f'{e}/{rk}: AP chuan bi san {ap_prep["ap"]} != bo cham goc {ev[(e, rk)]["ap"]} -> DUNG')
    gt_counts = preps[name(*runs[0], 'ap50')]['gt_counts']

    stats = {}
    for e, rk in runs:
        for thr in ('ap50', 'ap75'):
            stats[name(e, rk, thr)] = (lambda k: (lambda ap: ap[k]))(name(e, rk, thr))
    for e in C.PROBE_ENCODERS:
        for rc in C.recipes_for(e):
            for thr in ('ap50', 'ap75'):
                ks = [name(e, C.run_key(rc, s), thr) for s in C.HEAD_SEEDS]
                stats[f'{e}|{rc}|mean|{thr}'] = (lambda ks: (lambda ap: _mean([ap[k] for k in ks])))(ks)
    for rc in C.RECIPES:
        for s in C.HEAD_SEEDS:
            ka, kb = name(a, C.run_key(rc, s), 'ap50'), name(b, C.run_key(rc, s), 'ap50')
            stats[f'delta|{rc}|s{s}'] = (lambda ka, kb: (lambda ap: ap[ka] - ap[kb]))(ka, kb)
        pairs = [(name(a, C.run_key(rc, s), 'ap50'), name(b, C.run_key(rc, s), 'ap50')) for s in C.HEAD_SEEDS]
        stats[f'delta|{rc}|mean'] = (lambda pairs: (lambda ap: _mean([ap[x] - ap[y] for x, y in pairs])))(pairs)
    point_ap = {k: ap_weighted(p)['ap'] for k, p in preps.items()}
    point = {k: f(point_ap) for k, f in stats.items()}
    log(f'  bootstrap ghep cap: {n_boot} lan rut anh test (seed {boot_seed}), {len(preps)} AP moi lan ...')
    boot = paired_bootstrap(len(test_ids), gt_counts, preps, stats, n_boot=n_boot, seed=boot_seed)

    edges = aspect_edges(fit_sizes)
    donor, swap_meta = swap_permutations(test_ids, test_size, edges, n_perm=n_perm, seed=swap_seed)
    log(f"  hoan doi: {n_perm} hoan vi trong {swap_meta['n_bins_used']} nhom ty le W/H (co {swap_meta['bin_sizes']} phim; "
        f"{swap_meta['n_fixed_images']} phim co dinh) ...")
    swap_rows, swap_vals = [], {}
    for e, rk in runs:
        sp = swap_prepare(test_ids, gt, preds_by_enc[e][rk])
        true_ap = swap_ap(sp, test_ids, test_size, gt, np.arange(len(test_ids)))
        assert abs(true_ap - point_ap[name(e, rk, 'ap50')]) <= 1e-12, f'{e}/{rk}: AP dung anh qua duong hoan doi lech -> DUNG'
        d = swap_distribution(sp, test_ids, test_size, gt, donor, true_ap)
        swap_vals[(e, rk)] = d.pop('values')
        swap_rows.append(dict(encoder=e, run_key=rk, **d))
    for e in C.PROBE_ENCODERS:
        for rc in C.recipes_for(e):
            v = np.mean([swap_vals[(e, C.run_key(rc, s))] for s in C.HEAD_SEEDS], axis=0)
            t = point[f'{e}|{rc}|mean|ap50']
            swap_rows.append(dict(encoder=e, run_key=f'{rc}_mean3', ap50_true=t, swap_mean=float(v.mean()), swap_p2_5=float(np.percentile(v, 2.5)),
                                  swap_p97_5=float(np.percentile(v, 97.5)), swap_max=float(v.max()), p_value=float((1 + int((v >= t).sum())) / (1 + v.size))))
    swap_df = pd.DataFrame(swap_rows)
    swap_ix = {(r['encoder'], r['run_key']): r for r in swap_rows}

    cond = (f"VinDr test {len(test_ids):,} phim, hop hoi chan chinh thuc Nodule/Mass ({gt_stats['n_boxes']} hop / {gt_stats['n_pos_images']} phim), kho kcb 518, "
            f"dac trung patch tang cuoi dong cung, head Linear(768,5) TB trong so epoch 6-10")
    det_rows, size_rows = [], []
    for e in C.PROBE_ENCODERS:
        vf = val_final_by_enc.get(e)
        vix = {r['run_key']: r for _, r in vf.iterrows()} if vf is not None and len(vf) else {}
        for rc in C.recipes_for(e):
            for s in list(C.HEAD_SEEDS) + ['mean3']:
                rk = C.run_key(rc, s) if s != 'mean3' else f'{rc}_mean3'
                key50 = name(e, rk, 'ap50') if s != 'mean3' else f'{e}|{rc}|mean|ap50'
                key75 = name(e, rk, 'ap75') if s != 'mean3' else f'{e}|{rc}|mean|ap75'
                ks = [C.run_key(rc, x) for x in C.HEAD_SEEDS] if s == 'mean3' else [rk]
                evs = [ev[(e, k)] for k in ks]
                vr = [vix[k] for k in ks if k in vix]
                sw = swap_ix[(e, rk)]
                det_rows.append(dict(
                    encoder=e, backbone=C.BACKBONE_NOTE[e], recipe=rc, head_seed=('TB 3 seed (42/43/44)' if s == 'mean3' else int(s)),
                    head_epochs=f'TB trong so epoch {C.AVERAGE_EPOCHS[0]}-{C.AVERAGE_EPOCHS[-1]} / {C.EPOCHS_2B}',
                    dieu_kien=cond + f'; recipe chu thich {rc}', ap50=point[key50], ap50_ci_lo=boot['ci95'][key50][0], ap50_ci_hi=boot['ci95'][key50][1],
                    ap75=point[key75], ap75_ci_lo=boot['ci95'][key75][0], ap75_ci_hi=boot['ci95'][key75][1],
                    recall_at_1fp=_mean([x['recall_at_1fp'] for x in evs]), max_recall=_mean([x['max_recall'] for x in evs]),
                    n_detections=_mean([x['n_detections_total'] for x in evs]),
                    ap50_swap_mean=sw['swap_mean'], ap50_swap_p2_5=sw['swap_p2_5'], ap50_swap_p97_5=sw['swap_p97_5'], ap50_swap_max=sw['swap_max'],
                    swap_p_value=sw['p_value'],
                    val_ap50_ignore_on=_mean([float(x['val_ap50_ignore_on']) for x in vr]), val_ap50_ignore_off=_mean([float(x['val_ap50_ignore_off']) for x in vr]),
                    val_n_ignored_detections=_mean([float(x['val_n_ignored_detections']) for x in vr])))
                for bname in C.SIZE_BUCKETS:
                    size_rows.append(dict(
                        encoder=e, recipe=rc, head_seed=('TB 3 seed (42/43/44)' if s == 'mean3' else int(s)), size_bucket=bname,
                        dieu_kien=cond + f'; nhom canh ngan {bname}', n_gt=evs[0]['size_counts'][bname]['n_gt'],
                        recall_max=_mean([x['size_recall_max'][bname] for x in evs]), recall_at_1fp=_mean([x['size_recall_at_1fp'][bname] for x in evs])))
    for rc in C.RECIPES:
        det_rows.append(dict(encoder=f'{a} - {b}', backbone='hieu ghep cap (cung anh, cung seed head)', recipe=rc, head_seed='TB 3 hieu theo seed',
                             dieu_kien=cond + f'; AP50({a}) - AP50({b}), recipe {rc}', ap50=point[f'delta|{rc}|mean'],
                             ap50_ci_lo=boot['ci95'][f'delta|{rc}|mean'][0], ap50_ci_hi=boot['ci95'][f'delta|{rc}|mean'][1]))

    def _delta_block(rc):
        per = {str(s): dict(point=point[f'delta|{rc}|s{s}'], ci95=boot['ci95'][f'delta|{rc}|s{s}']) for s in C.HEAD_SEEDS}
        return dict(recipe=rc, direction=f'AP50({a}) - AP50({b})', point=point[f'delta|{rc}|mean'], ci95=boot['ci95'][f'delta|{rc}|mean'],
                    per_seed=per, sd_over_seeds=float(np.std([per[str(s)]['point'] for s in C.HEAD_SEEDS], ddof=1)),
                    ap50_a_mean=point[f'{a}|{rc}|mean|ap50'], ap50_b_mean=point[f'{b}|{rc}|mean|ap50'])
    paired = dict(statistic=C.PRIMARY_STAT, primary=_delta_block(C.RECIPE_CONSENSUS), sensitivity_per_reader=_delta_block(C.RECIPE_PER_READER),
                  bootstrap=dict(unit='image_id', n_boot=boot['n_boot'], seed=boot['seed'], n_boot_used=boot['n_boot_used'],
                                 n_boot_dropped_no_pos=boot['n_boot_dropped_no_pos'], paired='cung bo anh rut cho moi luot', ci='phan vi 2,5 / 97,5'),
                  note='CI theo anh phan anh bat dinh do tap test o MOT seed backbone (42); ba seed head cho dao dong do hoc dau do.',
                  test_ground_truth=gt_stats, swap=swap_meta)
    return dict(detection=pd.DataFrame(det_rows), size_recall=pd.DataFrame(size_rows), swap=swap_df, paired=paired,
                meta=dict(seconds=round(time.time() - t0, 1), n_runs=len(runs)))
