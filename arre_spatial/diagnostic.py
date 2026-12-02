# -*- coding: utf-8 -*-
"""Chẩn đoán đầu ra của Bước 3A (§3.1) — numpy, không torch. Dùng lại phép khớp / AP / FROC của `vindr_bench.r6.detection` (2B):
  - per_image: khớp từng phim MỘT lần ở mỗi ngưỡng IoU 0,10 / 0,30 / 0,50 (detection.match_single_image; ignore singleton ở val như 2B). Dự đoán
    sắp theo (-score, cell_id) = thứ tự bên trong match_single_image (kiểm từng phim).
  - AP / recall tại 1 FP/phim của MỘT tập phim bất kỳ = detection._ap101_and_froc_from_Arrays trên các mảng đã khớp (= evaluate_detections; bộ kiểm so).
  - Ngưỡng score 1 FP/phim: cùng phép tính bên trong evaluate_detections (nhóm điểm thấp nhất còn FP / số phim <= 1) trên FROC IoU 0,50 của cả tập.
  - Recall tâm (một–một, tâm trong hộp, hoà -> khoảng cách tâm / đường chéo GT nhỏ nhất -> chỉ số GT nhỏ hơn), tâm top-1 trên phim dương.
  - Sai số trên cặp ghép một–một ở IoU >= 0,10: |tâm dự đoán - tâm GT| / đường chéo GT, log(w / w_GT), log(h / h_GT), IoU; ở hai điểm làm việc
    (mọi dự đoán | score >= ngưỡng 1 FP/phim — ghép tham lam theo score nên cặp của điểm thứ hai = cặp của điểm thứ nhất có score đủ ngưỡng).
  - Nhóm: cạnh ngắn GT < 1 / 1–< 2 / >= 2 patch; phim một ổ / nhiều ổ (AP của nhóm phim tính trên phim của nhóm + MỌI phim không có ổ).
  - Trần oracle (in riêng, có nhãn): IoU lớn nhất của mỗi GT trên mọi dự đoán sau NMS; tâm của ít nhất một dự đoán nằm trong GT.
  - prepare: như evaluate.prepare nhưng có ignore singleton (val) -> evaluate.ap_weighted / paired_bootstrap cho hiệu ghép cặp trên val.
Không đọc / ghi mã ảnh ra bảng."""
import math

import numpy as np

from vindr_bench.r6 import detection as DET
from vindr_bench.r6 import evaluate as EV
from vindr_bench.r6 import fusion as FUS
from vindr_bench.r6 import geometry as GEO

from . import config as C

EPS_SCORE = 1e-15                                       # = dung sai ngưỡng score của evaluate_detections (size_recall_at_1fp)


def _boxes(x):
    return np.asarray(x, dtype='float64').reshape(-1, 4) if x is not None and len(x) else np.zeros((0, 4), dtype='float64')


def _pred(p):
    pb = _boxes(p.get('boxes'))
    ps = np.asarray(p.get('scores', np.zeros(0)), dtype='float64').reshape(-1)
    assert pb.shape[0] == ps.shape[0], (pb.shape, ps.shape)
    ci = p.get('cell_ids')
    tie = np.arange(ps.size, dtype='int64') if ci is None else np.asarray(ci, dtype='int64').reshape(ps.size)
    return pb, ps, tie


def _centers(b):
    return 0.5 * (b[:, 0] + b[:, 2]), 0.5 * (b[:, 1] + b[:, 3])


def _inside(cx, cy, gb):
    '''[n_pred, n_gt] tâm dự đoán nằm trong hộp GT (kể cả cạnh).'''
    return ((gb[None, :, 0] <= cx[:, None]) & (cx[:, None] <= gb[None, :, 2]) & (gb[None, :, 1] <= cy[:, None]) & (cy[:, None] <= gb[None, :, 3]))


# ---------------------------------------------------------------- khớp từng phim

def per_image(ids, gt_by_img, preds, sing_by_img=None, ignore=False, iou_thrs=C.IOU_THRS):
    '''-> danh sách bản ghi mỗi phim: gb, dự đoán ĐÃ SẮP (pb, ps, tie) và kết quả match_single_image ở từng ngưỡng IoU (cùng thứ tự dự đoán).'''
    recs = []
    for iid in ids:
        gb = _boxes(gt_by_img.get(iid))
        sb = sing_by_img.get(iid) if (ignore and sing_by_img is not None) else None
        pb, ps, tie = _pred(preds.get(iid) or {})
        order = np.lexsort((tie, -ps)) if ps.size else np.zeros(0, dtype='int64')
        m = {}
        for t in iou_thrs:
            m[t] = DET.match_single_image(pb, ps, gb, sb, iou_thr=t, ignore_singletons=bool(ignore), pred_tie_ids=tie)
            assert np.array_equal(m[t]['scores'], ps[order]), 'thu tu du doan cua match_single_image KHAC (-score, cell_id) -> DUNG'
        recs.append(dict(gb=gb, pb=pb[order], ps=ps[order], tie=tie[order], m=m))
    return recs


def _cat(recs, sel, t):
    s = [recs[i]['m'][t]['scores'] for i in sel]
    tp = [recs[i]['m'][t]['is_tp'].astype('float64') for i in sel]
    fp = [recs[i]['m'][t]['is_fp'].astype('float64') for i in sel]
    z = np.zeros(0, dtype='float64')
    return (np.concatenate(s) if s else z), (np.concatenate(tp) if tp else z), (np.concatenate(fp) if fp else z)


def ap_core(recs, sel, t):
    '''AP 101 mốc + recall tại 1 FP/phim + recall tối đa của tập phim `sel` ở ngưỡng IoU t (= evaluate_detections trên đúng các phim đó).'''
    s, tp, fp = _cat(recs, sel, t)
    n_gt = int(sum(recs[i]['gb'].shape[0] for i in sel))
    return DET._ap101_and_froc_from_Arrays(s, tp, fp, n_gt=n_gt, n_images=len(sel))


def threshold_1fp(recs, sel, t=C.PRIMARY_IOU):
    '''Ngưỡng score 1 FP/phim (cùng phép tính bên trong evaluate_detections). Không đạt -> +inf (không dự đoán nào qua).'''
    s, tp, fp = _cat(recs, sel, t)
    act = (tp > 0.0) | (fp > 0.0)
    if not bool(act.any()) or len(sel) == 0:
        return float('inf')
    uniq_ns, inv = np.unique(-s[act], return_inverse=True)
    cum_fp = np.cumsum(np.bincount(inv, weights=fp[act], minlength=uniq_ns.size))
    ok_idx = np.nonzero(cum_fp / float(len(sel)) <= 1.0 + 1e-12)[0]
    return float(-uniq_ns[ok_idx[-1]]) if ok_idx.size else float('inf')


def center_hits(pb_sorted, ps_sorted, gb, thr=None):
    '''Recall tâm một–một trên dự đoán ĐÃ SẮP theo (-score, cell_id); thr None = mọi dự đoán. -> bool [n_gt].'''
    hit = np.zeros(gb.shape[0], dtype=bool)
    if gb.shape[0] == 0 or ps_sorted.size == 0:
        return hit
    cx, cy = _centers(pb_sorted)
    gcx, gcy = _centers(gb)
    gdiag = np.hypot(gb[:, 2] - gb[:, 0], gb[:, 3] - gb[:, 1])
    ins = _inside(cx, cy, gb)
    for k in range(ps_sorted.size):
        if thr is not None and not (ps_sorted[k] >= thr - EPS_SCORE):
            break                                         # đã sắp giảm dần: các dự đoán sau đều dưới ngưỡng
        cand = np.flatnonzero(ins[k] & ~hit)
        if cand.size == 0:
            continue
        d = np.hypot(cx[k] - gcx[cand], cy[k] - gcy[cand]) / gdiag[cand]
        hit[cand[np.lexsort((cand, d))[0]]] = True
    return hit


def top1_hit(pb_sorted, gb):
    '''Phim dương: dự đoán đầu tiên theo (-score, cell_id) có tâm trong ít nhất một hộp GT. Phim không dự đoán -> trượt.'''
    if pb_sorted.shape[0] == 0:
        return False
    cx, cy = _centers(pb_sorted[:1])
    return bool(_inside(cx, cy, gb).any())


def pair_errors(pbox, gbox):
    '''-> (sai số tâm / đường chéo GT, log(w / w_GT), log(h / h_GT), IoU) của một cặp.'''
    pw, ph = pbox[2] - pbox[0], pbox[3] - pbox[1]
    gw, gh = gbox[2] - gbox[0], gbox[3] - gbox[1]
    ce = math.hypot(0.5 * (pbox[0] + pbox[2]) - 0.5 * (gbox[0] + gbox[2]), 0.5 * (pbox[1] + pbox[3]) - 0.5 * (gbox[1] + gbox[3])) / math.hypot(gw, gh)
    iou = float(FUS.pairwise_iou_matrix(np.asarray(pbox, 'float64')[None], np.asarray(gbox, 'float64')[None])[0, 0])
    return ce, math.log(pw / gw), math.log(ph / gh), iou


# ---------------------------------------------------------------- bảng theo GT / theo phim của một lượt

def gt_records(recs, thr_score, err_iou=C.ERROR_MATCH_IOU):
    '''-> (dict mảng theo GT, dict mảng theo phim dương). thr_score = ngưỡng 1 FP/phim của FROC IoU 0,50 (cả tập).'''
    g = dict(img=[], bucket=[], group=[], center_1fp=[], center_any=[], oracle_iou=[], oracle_center=[],
             **{f'tp_any_{t:.2f}': [] for t in C.IOU_THRS}, **{f'score_{t:.2f}': [] for t in C.IOU_THRS},
             err_matched=[], err_score=[], err_center=[], err_logw=[], err_logh=[], err_iou=[])
    im = dict(img=[], group=[], top1=[], n_gt=[])
    for i, r in enumerate(recs):
        gb, pb, ps = r['gb'], r['pb'], r['ps']
        n_g = gb.shape[0]
        if n_g == 0:
            continue
        grp = 'mot_o' if n_g == 1 else 'nhieu_o'
        im['img'].append(i); im['group'].append(grp); im['top1'].append(top1_hit(pb, gb)); im['n_gt'].append(n_g)
        bk = GEO.box_patch_metrics(gb)['buckets']
        c1 = center_hits(pb, ps, gb, thr_score)
        ca = center_hits(pb, ps, gb, None)
        if pb.shape[0]:
            iou_pg = FUS.pairwise_iou_matrix(pb, gb)
            o_iou = iou_pg.max(axis=0)
            cx, cy = _centers(pb)
            o_c = _inside(cx, cy, gb).any(axis=0)
        else:
            o_iou, o_c = np.zeros(n_g), np.zeros(n_g, dtype=bool)
        sc = {}
        for t in C.IOU_THRS:
            m = r['m'][t]
            s_of = np.full(n_g, -np.inf)
            for d, gi in enumerate(m['matched_gt'].tolist()):
                if gi >= 0:
                    s_of[gi] = m['scores'][d]
            sc[t] = s_of
        pair = {}
        m = r['m'][err_iou]
        for d, gi in enumerate(m['matched_gt'].tolist()):
            if gi >= 0:
                pair[gi] = (float(m['scores'][d]),) + pair_errors(pb[d], gb[gi])
        for gi in range(n_g):
            g['img'].append(i); g['bucket'].append(bk[gi]); g['group'].append(grp)
            g['center_1fp'].append(bool(c1[gi])); g['center_any'].append(bool(ca[gi]))
            g['oracle_iou'].append(float(o_iou[gi])); g['oracle_center'].append(bool(o_c[gi]))
            for t in C.IOU_THRS:
                g[f'tp_any_{t:.2f}'].append(bool(np.isfinite(sc[t][gi])))
                g[f'score_{t:.2f}'].append(float(sc[t][gi]))
            p = pair.get(gi)
            g['err_matched'].append(p is not None)
            for k, v in zip(('err_score', 'err_center', 'err_logw', 'err_logh', 'err_iou'), p if p else (np.nan,) * 5):
                g[k].append(v)
    return ({k: np.asarray(v) for k, v in g.items()}, {k: np.asarray(v) for k, v in im.items()})


def _mean(x):
    x = np.asarray(x, dtype='float64')
    return float(x.mean()) if x.size else float('nan')


def _q(x, q):
    x = np.asarray(x, dtype='float64')
    return float(np.quantile(x, q)) if x.size else float('nan')


def summarize_run(recs, split_ignore_note=''):
    '''Một lượt (một tập phim) -> (hàng reader_diagnostic theo nhóm, hàng center_size_errors theo nhóm x điểm làm việc, số phụ).'''
    n = len(recs)
    allsel = list(range(n))
    n_gt_img = np.array([r['gb'].shape[0] for r in recs], dtype='int64')
    thr = {t: threshold_1fp(recs, allsel, t) for t in C.IOU_THRS}
    core = {t: ap_core(recs, allsel, t) for t in C.IOU_THRS}
    g, im = gt_records(recs, thr[C.PRIMARY_IOU])
    n_det_thr = int(sum(int((r['ps'] >= thr[C.PRIMARY_IOU] - EPS_SCORE).sum()) for r in recs)) if np.isfinite(thr[C.PRIMARY_IOU]) else 0
    groups = [('tat_ca', 'tat_ca', np.ones(g['img'].size, bool), allsel, np.ones(im['img'].size, bool))]
    for b in C.SIZE_BUCKETS:
        groups.append(('co', b, g['bucket'] == b, None, None))
    for gr, cond in (('mot_o', n_gt_img == 1), ('nhieu_o', n_gt_img >= 2)):
        sel = [i for i in allsel if cond[i] or n_gt_img[i] == 0]
        groups.append(('phim', gr, g['group'] == gr, sel, im['group'] == gr))
    diag_rows, err_rows = [], []
    for gtype, gname, gm, sel, imm in groups:
        row = dict(nhom_loai=gtype, nhom=gname, n_gt=int(gm.sum()), n_phim_tap=(len(sel) if sel is not None else np.nan),
                   n_phim_duong=(int(imm.sum()) if imm is not None else np.nan))
        for t in C.IOU_THRS:
            tag = f'{int(round(t * 100)):02d}'
            if sel is not None:
                c = core[t] if gtype == 'tat_ca' else ap_core(recs, sel, t)
                row[f'ap{tag}'] = c['ap']
            else:
                row[f'ap{tag}'] = np.nan
            sc = g[f'score_{t:.2f}'][gm]
            row[f'recall_1fp_iou{tag}'] = _mean(sc >= thr[t] - EPS_SCORE) if np.isfinite(thr[t]) else (0.0 if gm.any() else np.nan)
            row[f'recall_max_iou{tag}'] = _mean(g[f'tp_any_{t:.2f}'][gm])
            row[f'oracle_iou{tag}'] = _mean(g['oracle_iou'][gm] >= t)
        row['center_recall_1fp'] = _mean(g['center_1fp'][gm])
        row['center_recall_moi_du_doan'] = _mean(g['center_any'][gm])
        row['oracle_tam'] = _mean(g['oracle_center'][gm])
        row['top1_tam'] = _mean(im['top1'][imm]) if imm is not None else np.nan
        if gtype == 'tat_ca':
            row.update(nguong_1fp_iou50=thr[C.PRIMARY_IOU], n_du_doan_tren_nguong=n_det_thr, n_phim=n,
                       recall_1fp_iou50_bo_cham=core[C.PRIMARY_IOU]['recall_at_1fp'])
        diag_rows.append(row)
        for op in C.OPERATING_POINTS:
            mm = gm & g['err_matched']
            if op == 'nguong_1fp':
                mm = mm & (g['err_score'] >= thr[C.PRIMARY_IOU] - EPS_SCORE) if np.isfinite(thr[C.PRIMARY_IOU]) else np.zeros_like(mm)
            ce, lw, lh, iu = (g[k][mm] for k in ('err_center', 'err_logw', 'err_logh', 'err_iou'))
            err_rows.append(dict(nhom_loai=gtype, nhom=gname, diem_lam_viec=op, n_gt=int(gm.sum()), n_ghep=int(mm.sum()), n_bo_sot=int(gm.sum() - mm.sum()),
                                 tam_tb=_mean(ce), tam_trung_vi=_q(ce, 0.5), tam_p25=_q(ce, 0.25), tam_p75=_q(ce, 0.75),
                                 logw_tb=_mean(lw), logw_trung_vi=_q(lw, 0.5), logw_tb_tuyet_doi=_mean(np.abs(lw)),
                                 logh_tb=_mean(lh), logh_trung_vi=_q(lh, 0.5), logh_tb_tuyet_doi=_mean(np.abs(lh)),
                                 iou_tb=_mean(iu), iou_trung_vi=_q(iu, 0.5)))
    extra = dict(threshold_1fp={f'{t:.2f}': thr[t] for t in C.IOU_THRS}, core={f'{t:.2f}': core[t] for t in C.IOU_THRS}, n_images=n,
                 n_gt=int(n_gt_img.sum()), n_pos_images=int((n_gt_img > 0).sum()))
    return diag_rows, err_rows, extra


# ---------------------------------------------------------------- AP chuẩn bị sẵn có ignore (val) cho bootstrap ghép cặp

def prepare(ids, gt_by_img, preds, sing_by_img=None, ignore=False, iou_thr=C.PRIMARY_IOU):
    '''= evaluate.prepare nhưng khớp có ignore singleton (val nội bộ, như 2B). Detection bị ignore: tp = fp = 0 -> ap_weighted bỏ qua (nhóm điểm chỉ
       có trọng số 0 không đổi cộng dồn). -> dict cùng khuôn evaluate.prepare.'''
    s_l, tp_l, fp_l, ii_l = [], [], [], []
    gt_counts = np.zeros(len(ids), dtype='float64')
    for k, iid in enumerate(ids):
        gb = _boxes(gt_by_img.get(iid))
        gt_counts[k] = gb.shape[0]
        pb, ps, tie = _pred(preds.get(iid) or {})
        sb = sing_by_img.get(iid) if (ignore and sing_by_img is not None) else None
        m = DET.match_single_image(pb, ps, gb, sb, iou_thr=iou_thr, ignore_singletons=bool(ignore), pred_tie_ids=tie)
        if m['scores'].size:
            s_l.append(m['scores']); tp_l.append(m['is_tp'].astype('float64')); fp_l.append(m['is_fp'].astype('float64'))
            ii_l.append(np.full(m['scores'].size, k, dtype='int64'))
    scores = np.concatenate(s_l) if s_l else np.zeros(0)
    uniq, inv = np.unique(-scores, return_inverse=True)
    return dict(scores=scores, tp=np.concatenate(tp_l) if tp_l else np.zeros(0), fp=np.concatenate(fp_l) if fp_l else np.zeros(0),
                img_idx=np.concatenate(ii_l) if ii_l else np.zeros(0, dtype='int64'), inv=inv, n_grp=int(uniq.size), gt_counts=gt_counts,
                n_images=len(ids))


def compare_heads(val_ids, val_gt, val_sing, preds, n_boot=C.N_BOOT, seed=C.BOOT_SEED, log=None):
    '''preds = {(encoder, head, seed): {iid: pred}} (đủ READER_ENCODERS x HEADS x HEAD_SEEDS). Trên val (ignore singleton BẬT như 2B), cùng bộ ảnh rút
       cho mọi lượt: AP50 TB 3 seed mỗi (encoder, head); hiệu đầu H1 - H0, H2 - H0, H2 - H1 trong từng encoder; hiệu ghi ngược
       AP50(vt_b4v2) - AP50(vt_mot_chieu) dưới từng đầu. Điểm = trên đủ val; CI = phân vị 2,5 / 97,5 của bootstrap theo phim.'''
    want = {(e, h, s) for e in C.READER_ENCODERS for h in C.HEADS for s in C.HEAD_SEEDS}
    assert set(preds) == want, f'thieu luot: {sorted(want - set(preds))} / thua: {sorted(set(preds) - want)} -> DUNG'
    key = lambda e, h, s: f'{e}|{h}|s{s}'                                        # noqa: E731
    preps = {key(*k): prepare(val_ids, val_gt, p, val_sing, ignore=True, iou_thr=C.PRIMARY_IOU) for k, p in preds.items()}
    gt_counts = next(iter(preps.values()))['gt_counts']
    a, b = C.WRITEBACK_PAIR
    stats = {}
    for e in C.READER_ENCODERS:
        for h in C.HEADS:
            stats[f'ap50|{e}|{h}'] = (lambda ap, e=e, h=h: float(np.mean([ap[key(e, h, s)] for s in C.HEAD_SEEDS])))
        for ha, hb in (('h1', 'h0'), ('h2', 'h0'), ('h2', 'h1')):
            stats[f'dau|{e}|{ha}-{hb}'] = (lambda ap, e=e, ha=ha, hb=hb: float(np.mean([ap[key(e, ha, s)] - ap[key(e, hb, s)] for s in C.HEAD_SEEDS])))
    for h in C.HEADS:
        stats[f'ghi_nguoc|{h}'] = (lambda ap, h=h: float(np.mean([ap[key(a, h, s)] - ap[key(b, h, s)] for s in C.HEAD_SEEDS])))
    full = {k: EV.ap_weighted(p)['ap'] for k, p in preps.items()}
    point = {k: f(full) for k, f in stats.items()}
    per_seed = {}
    for e in C.READER_ENCODERS:
        for ha, hb in (('h1', 'h0'), ('h2', 'h0'), ('h2', 'h1')):
            per_seed[f'dau|{e}|{ha}-{hb}'] = {str(s): full[key(e, ha, s)] - full[key(e, hb, s)] for s in C.HEAD_SEEDS}
    for h in C.HEADS:
        per_seed[f'ghi_nguoc|{h}'] = {str(s): full[key(a, h, s)] - full[key(b, h, s)] for s in C.HEAD_SEEDS}
    bs = EV.paired_bootstrap(len(val_ids), gt_counts, preps, stats, n_boot=n_boot, seed=seed)
    out = {}
    for k in stats:
        ps_ = per_seed.get(k)
        out[k] = dict(point=point[k], ci95=bs['ci95'][k], per_seed=ps_,
                      sd_over_seeds=(float(np.std(list(ps_.values()), ddof=1)) if ps_ else None))
    if log:
        log(f"  bootstrap val: {bs['n_boot_used']} / {bs['n_boot']} lan rut dung (bo {bs['n_boot_dropped_no_pos']} lan khong co o duong), seed {seed}")
    return dict(stats=out, ap50_by_run=full, n_val_images=len(val_ids), n_val_gt=int(gt_counts.sum()), n_boot=bs['n_boot'], n_boot_used=bs['n_boot_used'],
                n_boot_dropped_no_pos=bs['n_boot_dropped_no_pos'], boot_seed=int(seed), direction_writeback=f'AP50({a}) - AP50({b})',
                ignore='singleton ignore BAT (nhu val 2B)', iou=C.PRIMARY_IOU)
