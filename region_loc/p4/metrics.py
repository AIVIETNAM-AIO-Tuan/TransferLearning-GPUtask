# -*- coding: utf-8 -*-
"""Các phép đo của Bước 1 (ArrE R6 §1.3–§1.4):
  - Hit / Energy / Area toàn ảnh + IoU hộp token tổn thương (hộp bao tất cả ổ, tách 1 hộp / nhiều hộp, và max IoU từng hộp).
  - Xếp hạng trong ROI (AUROC patch P vs N bằng midrank có xử lý hoà điểm, trung bình đều các ROI hợp lệ của một đơn vị).
  - Độ phủ (coverage) và mẫu số từng dấu hiệu / từng loại NA.
  - Bootstrap ghép cặp theo bệnh nhân (seed 90117, >= 2.000 lần, cùng dãy rút cho mọi mô hình và hiệu)."""
import numpy as np

from .. import geometry as G
from .. import maps as MP
from .. import metrics as MT
from . import config as C
from . import data as D
from . import model as PM
from . import priors as PR


def midrank_auroc(pos_scores, neg_scores):
    '''Xác suất điểm của một patch P lớn hơn điểm của một patch N, cộng 0,5 khi hoà — tính bằng midrank O((nP+nN) log(nP+nN)).'''
    sp = np.asarray(pos_scores, dtype='float64').ravel()
    sn = np.asarray(neg_scores, dtype='float64').ravel()
    nP, nN = int(sp.size), int(sn.size)
    if nP <= 0 or nN <= 0:
        return float('nan')
    assert bool(np.isfinite(sp).all() and np.isfinite(sn).all()), 'midrank_auroc: diem chua NaN/Inf -> DUNG'
    x = np.concatenate([sp, sn])
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    n = int(xs.size)
    ranks = np.empty(n, dtype='float64')
    # Vectorised midranks cho các đoạn giá trị bằng nhau
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[-1] = True
    if n > 1:
        diff[1:-1] = xs[1:] != xs[:-1]
    starts = np.nonzero(diff)[0]
    for a, b in zip(starts[:-1], starts[1:]):
        # 1-based midrank của đoạn [a, b-1] là (a + 1 + b) / 2
        ranks[order[a:b]] = 0.5 * (a + 1 + b)
    sum_pos_ranks = float(ranks[:nP].sum())
    return float((sum_pos_ranks - 0.5 * nP * (nP + 1)) / (nP * nN))


def pairwise_auroc_slow(pos_scores, neg_scores):
    '''Đối chứng đếm mọi cặp trực tiếp (chỉ dùng trong bộ kiểm trên lưới nhỏ).'''
    sp = np.asarray(pos_scores, dtype='float64').ravel()[:, None]
    sn = np.asarray(neg_scores, dtype='float64').ravel()[None, :]
    if sp.size == 0 or sn.size == 0:
        return float('nan')
    return float(((sp > sn).astype('float64') + 0.5 * (sp == sn).astype('float64')).mean())


def summarize_safe(values, keys, patients, n_boot=C.N_BOOT, seed=C.BOOT_SEED, key_names=None):
    '''Bọc region_loc.metrics.summarize để trả NA gọn gàng khi mọi đơn vị đều NaN (vd một dấu hiệu thiếu P hoặc N ở mọi ROI).'''
    v = np.asarray(values, dtype='float64')
    k = np.asarray(keys, dtype='int64')
    p = np.asarray(patients)
    assert v.shape == k.shape == p.shape and v.ndim == 1, (v.shape, k.shape, p.shape)
    total_n = int(v.size)
    ok = np.isfinite(v)
    if not bool(ok.any()):
        return dict(
            pooled=float('nan'), macro=float('nan'), ci_pooled=None, ci_macro=None,
            per_key={}, n=0, n_total=total_n, n_nan=total_n, n_patients=0,
            n_boot_used=0, n_boot_dropped=int(n_boot), n_keys_present=0,
        )
    out = MT.summarize(v, k, p, int(n_boot), int(seed), key_names=key_names)
    out['n_total'] = total_n
    out['n_keys_present'] = len(out['per_key'])
    # Nếu tập nhỏ có khóa chỉ 1 bệnh nhân làm mọi lần rút thiếu khóa cho macro, vẫn tính CI pooled trên toàn bộ lần rút bệnh nhân
    if out['ci_pooled'] is None and int(ok.sum()) > 0:
        vv, pp = v[ok], p[ok]
        up, pi = np.unique(pp, return_inverse=True)
        S = np.zeros(len(up), dtype='float64')
        N = np.zeros(len(up), dtype='float64')
        np.add.at(S, pi, vv)
        np.add.at(N, pi, 1.0)
        rng = np.random.default_rng(int(seed))
        pl = []
        for _ in range(int(n_boot)):
            w = np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up)).astype('float64')
            denom = float(w @ N)
            if denom > 0:
                pl.append(float((w @ S) / denom))
        if pl:
            out['ci_pooled'] = tuple(float(x) for x in np.percentile(pl, [2.5, 97.5]))
            out['n_boot_used_pooled_fallback'] = len(pl)
    return out


def evaluate_unit_rois(unit, boxes36, reg_idx, maps_by_source, prior_roi, roi_map=C.ROI_MAP, grid=C.GRID):
    '''Tính độ phủ, mẫu số ROI và AUROC trong vùng cho một đơn vị trên mọi nguồn bản đồ (T, C, prior_whole, prior_roi).'''
    f = unit['finding']
    L = np.asarray(unit['mask'], dtype=bool)
    nL = int(L.sum())
    assert nL > 0, 'mask ton thuong L rong -> DUNG'
    rnames = roi_map[f]
    union_R = np.zeros((int(grid), int(grid)), dtype=bool)
    roi_records = []
    valid_ranks = {src: [] for src in list(maps_by_source) + ['prior_roi']}

    for rname in rnames:
        rbox = boxes36[reg_idx[rname]]
        R = D.roi_mask(rbox, unit['W'], unit['H'], grid=grid)
        union_R |= R
        nR = int(R.sum())
        nP = int((L & R).sum())
        nN = int((R & (~L)).sum())
        if nR == 0:
            reason = 'empty_roi'
            ranks_here = {src: float('nan') for src in valid_ranks}
        elif nP == 0:
            reason = 'no_pos'
            ranks_here = {src: float('nan') for src in valid_ranks}
        elif nN == 0:
            reason = 'no_neg'
            ranks_here = {src: float('nan') for src in valid_ranks}
        else:
            reason = ''
            P_mask = L & R
            N_mask = R & (~L)
            ranks_here = {}
            for src, m in maps_by_source.items():
                ranks_here[src] = midrank_auroc(m[P_mask], m[N_mask])
            m_roi = PR.lookup_within_roi_prior(prior_roi, f, rname, rbox, R)
            ranks_here['prior_roi'] = midrank_auroc(m_roi[P_mask], m_roi[N_mask])
            for src, val in ranks_here.items():
                assert np.isfinite(val), f'rank khong huu han khi nP={nP}, nN={nN} ({src}) -> DUNG'
                valid_ranks[src].append(float(val))
        roi_records.append(dict(
            roi_name=rname, nR=nR, nP=nP, nN=nN, na_reason=reason, ranks=ranks_here,
        ))

    n_in_union = int((L & union_R).sum())
    cov = float(n_in_union / nL)
    cov_bucket = 'zero' if n_in_union == 0 else ('full' if n_in_union == nL else 'partial')
    unit_ranks = {
        src: (float(np.mean(vals)) if len(vals) > 0 else float('nan'))
        for src, vals in valid_ranks.items()
    }
    return dict(
        coverage=cov,
        cov_bucket=cov_bucket,
        n_rois_total=len(rnames),
        n_rois_valid=len(valid_ranks['prior_roi']),
        roi_records=roi_records,
        unit_ranks=unit_ranks,
    )


def score_units(units, tc_preds, roi_boxes_by_dicom, region_names, prior_whole, prior_roi,
                token_names=C.TOKENS_91, roi_map=C.ROI_MAP, grid=C.GRID):
    '''Chấm danh sách đơn vị với cặp dự đoán T / C đã trích, ROI chung và hai sàn -> (unit_arrays, unit_table_rows, coverage_summary).'''
    assert set(tc_preds.keys()) == {'T', 'C'}, f"tc_preds phai co dung hai nhanh T va C, co {sorted(tc_preds.keys())} -> DUNG"
    assert set(tc_preds['T'].keys()) == set(tc_preds['C'].keys()), 'hai nhanh T va C lech tap anh du doan -> DUNG'
    need_ids = {u['dicom_id'] for u in units}
    missing_tc = need_ids - set(tc_preds['T'].keys())
    missing_roi = need_ids - set(roi_boxes_by_dicom.keys())
    assert not missing_tc and not missing_roi, (
        f'thieu du doan T/C ({len(missing_tc)} anh) hoac ROI chung ({len(missing_roi)} anh) -> DUNG')

    reg_idx = {name: i for i, name in enumerate(region_names)}
    whole_sources = ('T', 'C', 'prior_whole')
    roi_sources = ('T', 'C', 'prior_whole', 'prior_roi')

    arr = {
        'dicom_id': [], 'subject_id': [], 'split': [], 'finding': [], 'finding_idx': [],
        'n_boxes': [], 'area': [], 'coverage': [], 'cov_bucket': [], 'n_rois_valid': [],
    }
    for s in whole_sources:
        arr[f'hit_{s}'] = []
        arr[f'energy_{s}'] = []
    for s in ('T', 'C'):
        arr[f'iou_enclosing_{s}'] = []
        arr[f'iou_max_box_{s}'] = []
    for s in roi_sources:
        arr[f'rank_{s}'] = []

    parquet_rows = []
    cov_by_f = {
        f: dict(
            n_units=0, patients=set(), n_units_ranked=0, n_units_na=0, cov_vals=[],
            n_cov_zero=0, n_cov_partial=0, n_cov_full=0,
            n_rois_total=0, n_rois_valid=0, n_rois_empty=0, n_rois_no_pos=0, n_rois_no_neg=0,
        )
        for f in C.FINDINGS
    }

    for u in units:
        did, f = u['dicom_id'], u['finding']
        L = u['mask']
        A_T, box_T = PM.extract_finding_map_and_box(tc_preds['T'][did]['att_tt'], tc_preds['T'][did]['hop_tt'], f, token_names, grid)
        A_C, box_C = PM.extract_finding_map_and_box(tc_preds['C'][did]['att_tt'], tc_preds['C'][did]['hop_tt'], f, token_names, grid)
        A_pw = prior_whole['maps'][f]

        maps_whole = {'T': A_T, 'C': A_C, 'prior_whole': A_pw}
        hits = {s: MP.hit(m, L) for s, m in maps_whole.items()}
        energies = {s: MP.energy(m, L) for s, m in maps_whole.items()}
        ious_enc = {
            'T': float(G.iou(box_T[None, :], u['enclosing_xyxy'][None, :])[0]),
            'C': float(G.iou(box_C[None, :], u['enclosing_xyxy'][None, :])[0]),
        }
        ious_max = {
            'T': float(G.iou(np.repeat(box_T[None, :], u['n_boxes'], axis=0), u['boxes_xyxy']).max()),
            'C': float(G.iou(np.repeat(box_C[None, :], u['n_boxes'], axis=0), u['boxes_xyxy']).max()),
        }

        roi_ev = evaluate_unit_rois(u, roi_boxes_by_dicom[did], reg_idx, maps_whole, prior_roi, roi_map=roi_map, grid=grid)

        arr['dicom_id'].append(did)
        arr['subject_id'].append(u['subject_id'])
        arr['split'].append(u['split'])
        arr['finding'].append(f)
        arr['finding_idx'].append(u['finding_idx'])
        arr['n_boxes'].append(u['n_boxes'])
        arr['area'].append(u['area'])
        arr['coverage'].append(roi_ev['coverage'])
        arr['cov_bucket'].append(roi_ev['cov_bucket'])
        arr['n_rois_valid'].append(roi_ev['n_rois_valid'])
        for s in whole_sources:
            arr[f'hit_{s}'].append(hits[s])
            arr[f'energy_{s}'].append(energies[s])
        for s in ('T', 'C'):
            arr[f'iou_enclosing_{s}'].append(ious_enc[s])
            arr[f'iou_max_box_{s}'].append(ious_max[s])
        for s in roi_sources:
            arr[f'rank_{s}'].append(roi_ev['unit_ranks'][s])

        cf = cov_by_f[f]
        cf['n_units'] += 1
        cf['patients'].add(u['subject_id'])
        cf['cov_vals'].append(roi_ev['coverage'])
        if roi_ev['n_rois_valid'] > 0:
            cf['n_units_ranked'] += 1
        else:
            cf['n_units_na'] += 1
        cf[f"n_cov_{roi_ev['cov_bucket']}"] += 1
        cf['n_rois_total'] += roi_ev['n_rois_total']
        cf['n_rois_valid'] += roi_ev['n_rois_valid']
        for rec in roi_ev['roi_records']:
            if rec['na_reason'] == 'empty_roi':
                cf['n_rois_empty'] += 1
            elif rec['na_reason'] == 'no_pos':
                cf['n_rois_no_pos'] += 1
            elif rec['na_reason'] == 'no_neg':
                cf['n_rois_no_neg'] += 1

        # Lưu hàng cấp đơn vị ('__unit__') và từng ROI vào bảng riêng p4_units.parquet để phục vụ bootstrap lại
        nL = int(L.sum())
        nGrid = int(grid) * int(grid)
        unit_na_reason = '' if roi_ev['n_rois_valid'] > 0 else ';'.join(sorted({r['na_reason'] for r in roi_ev['roi_records']}))
        for src in roi_sources:
            parquet_rows.append(dict(
                dicom_id=did, subject_id=u['subject_id'], split=u['split'], finding=f,
                roi='__unit__', map_source=src, level='unit', n_boxes=u['n_boxes'],
                nP=nL, nN=nGrid - nL,
                hit=(hits[src] if src in hits else float('nan')),
                energy=(energies[src] if src in energies else float('nan')),
                area=u['area'],
                iou_enclosing=(ious_enc[src] if src in ious_enc else float('nan')),
                iou_max_box=(ious_max[src] if src in ious_max else float('nan')),
                rank=roi_ev['unit_ranks'][src],
                coverage=roi_ev['coverage'],
                na_reason=unit_na_reason,
            ))
        for rec in roi_ev['roi_records']:
            for src in roi_sources:
                parquet_rows.append(dict(
                    dicom_id=did, subject_id=u['subject_id'], split=u['split'], finding=f,
                    roi=rec['roi_name'], map_source=src, level='roi', n_boxes=u['n_boxes'],
                    nP=rec['nP'], nN=rec['nN'],
                    hit=float('nan'), energy=float('nan'), area=u['area'],
                    iou_enclosing=float('nan'), iou_max_box=float('nan'),
                    rank=rec['ranks'][src],
                    coverage=roi_ev['coverage'],
                    na_reason=rec['na_reason'],
                ))

    np_arr = {k: np.asarray(v) for k, v in arr.items()}
    # Cổng bất biến: tập đơn vị có hạng hợp lệ phải GIỐNG HỆT nhau trên cả bốn nguồn (T, C, prior_whole, prior_roi)
    fin_masks = [np.isfinite(np_arr[f'rank_{s}']) for s in roi_sources]
    for m in fin_masks[1:]:
        assert np.array_equal(fin_masks[0], m), 'tap don vi co rank hop le lech giua cac nguon ban do -> DUNG'

    cov_summary = {'per_finding': {}, 'overall': {}}
    all_patients = set()
    all_covs = []
    tot_c = dict(n_units=0, n_units_ranked=0, n_units_na=0, n_cov_zero=0, n_cov_partial=0, n_cov_full=0,
                 n_rois_total=0, n_rois_valid=0, n_rois_empty=0, n_rois_no_pos=0, n_rois_no_neg=0)
    for f in C.FINDINGS:
        cf = cov_by_f[f]
        all_patients |= cf['patients']
        all_covs.extend(cf['cov_vals'])
        for k in tot_c:
            tot_c[k] += cf[k]
        cov_summary['per_finding'][f] = dict(
            n_units=cf['n_units'],
            n_patients=len(cf['patients']),
            n_units_ranked=cf['n_units_ranked'],
            n_units_na=cf['n_units_na'],
            mean_coverage=(float(np.mean(cf['cov_vals'])) if cf['cov_vals'] else float('nan')),
            n_cov_zero=cf['n_cov_zero'],
            n_cov_partial=cf['n_cov_partial'],
            n_cov_full=cf['n_cov_full'],
            n_rois_total=cf['n_rois_total'],
            n_rois_valid=cf['n_rois_valid'],
            n_rois_empty=cf['n_rois_empty'],
            n_rois_no_pos=cf['n_rois_no_pos'],
            n_rois_no_neg=cf['n_rois_no_neg'],
            rois=list(roi_map[f]),
        )
    cov_summary['overall'] = dict(
        n_units=tot_c['n_units'],
        n_patients=len(all_patients),
        n_units_ranked=tot_c['n_units_ranked'],
        n_units_na=tot_c['n_units_na'],
        mean_coverage=(float(np.mean(all_covs)) if all_covs else float('nan')),
        n_cov_zero=tot_c['n_cov_zero'],
        n_cov_partial=tot_c['n_cov_partial'],
        n_cov_full=tot_c['n_cov_full'],
        n_rois_total=tot_c['n_rois_total'],
        n_rois_valid=tot_c['n_rois_valid'],
        n_rois_empty=tot_c['n_rois_empty'],
        n_rois_no_pos=tot_c['n_rois_no_pos'],
        n_rois_no_neg=tot_c['n_rois_no_neg'],
        rois=['cardiac silhouette', 'left lung', 'right lung'],
    )
    return np_arr, parquet_rows, cov_summary


def aggregate_split(np_arr, cov_summary, n_boot=C.N_BOOT, seed=C.BOOT_SEED):
    '''Gộp kết quả toàn ảnh, hộp IoU và xếp hạng trong ROI kèm CI95 bootstrap ghép cặp theo bệnh nhân (cùng lần rút).'''
    keys = np_arr['finding_idx']
    pats = np_arr['subject_id']
    kw = dict(n_boot=int(n_boot), seed=int(seed), key_names=list(C.FINDINGS))

    whole = {'area': summarize_safe(np_arr['area'], keys, pats, **kw)}
    for s in ('T', 'C', 'prior_whole'):
        whole[f'hit_{s}'] = summarize_safe(np_arr[f'hit_{s}'], keys, pats, **kw)
        whole[f'energy_{s}'] = summarize_safe(np_arr[f'energy_{s}'], keys, pats, **kw)

    whole['hit_T_minus_prior_whole'] = summarize_safe(np_arr['hit_T'] - np_arr['hit_prior_whole'], keys, pats, **kw)
    whole['hit_T_minus_C'] = summarize_safe(np_arr['hit_T'] - np_arr['hit_C'], keys, pats, **kw)
    whole['hit_C_minus_prior_whole'] = summarize_safe(np_arr['hit_C'] - np_arr['hit_prior_whole'], keys, pats, **kw)
    whole['energy_T_minus_prior_whole'] = summarize_safe(np_arr['energy_T'] - np_arr['energy_prior_whole'], keys, pats, **kw)
    whole['energy_T_minus_C'] = summarize_safe(np_arr['energy_T'] - np_arr['energy_C'], keys, pats, **kw)

    single_m = np_arr['n_boxes'] == 1
    multi_m = np_arr['n_boxes'] >= 2
    box_iou = {}
    for s in ('T', 'C'):
        v_enc = np_arr[f'iou_enclosing_{s}']
        v_max = np_arr[f'iou_max_box_{s}']
        box_iou[f'enclosing_all_{s}'] = summarize_safe(v_enc, keys, pats, **kw)
        box_iou[f'max_box_all_{s}'] = summarize_safe(v_max, keys, pats, **kw)
        box_iou[f'enclosing_single_{s}'] = summarize_safe(
            np.where(single_m, v_enc, np.nan), keys, pats, **kw)
        box_iou[f'enclosing_multi_{s}'] = summarize_safe(
            np.where(multi_m, v_enc, np.nan), keys, pats, **kw)
        box_iou[f'max_box_multi_{s}'] = summarize_safe(
            np.where(multi_m, v_max, np.nan), keys, pats, **kw)
    box_iou['enclosing_all_T_minus_C'] = summarize_safe(
        np_arr['iou_enclosing_T'] - np_arr['iou_enclosing_C'], keys, pats, **kw)
    box_iou['max_box_all_T_minus_C'] = summarize_safe(
        np_arr['iou_max_box_T'] - np_arr['iou_max_box_C'], keys, pats, **kw)

    within_roi = {}
    for s in ('T', 'C', 'prior_roi', 'prior_whole'):
        within_roi[f'rank_{s}'] = summarize_safe(np_arr[f'rank_{s}'], keys, pats, **kw)
    within_roi['rank_T_minus_C'] = summarize_safe(np_arr['rank_T'] - np_arr['rank_C'], keys, pats, **kw)
    within_roi['rank_T_minus_prior_roi'] = summarize_safe(np_arr['rank_T'] - np_arr['rank_prior_roi'], keys, pats, **kw)
    within_roi['rank_T_minus_prior_whole'] = summarize_safe(np_arr['rank_T'] - np_arr['rank_prior_whole'], keys, pats, **kw)
    within_roi['rank_C_minus_prior_roi'] = summarize_safe(np_arr['rank_C'] - np_arr['rank_prior_roi'], keys, pats, **kw)

    na_findings = [
        dict(finding=f, n_units=cov_summary['per_finding'][f]['n_units'])
        for f in C.FINDINGS
        if cov_summary['per_finding'][f]['n_units_ranked'] == 0
    ]
    within_roi['na_findings'] = na_findings

    return dict(whole_image=whole, box_iou=box_iou, within_roi=within_roi, coverage=cov_summary)


def evaluate_verdicts(res_val, res_test, res_val_test):
    '''Áp luật đọc đã khoá của PLAN 91 §6.1 và ArrE R6 §1.4:
         - P4 L1: hit(T) - hit(prior_whole) có cận dưới CI95 > 0 trên val+test gộp VÀ ước lượng điểm > 0 ở riêng val lẫn riêng test.
         - P4 L2: hit(T) - hit(C) có cận dưới CI95 > 0 trên val+test gộp.
         - Bổ sung ROI: rank(T) - rank(C) và rank(T) - rank(prior_roi) CẢ HAI có cận dưới CI95 > 0 trên cùng tập cặp đủ điều kiện (val+test).'''
    def _ci_lo(s):
        ci = s.get('ci_pooled')
        return float(ci[0]) if ci is not None else float('nan')

    def _ci_hi(s):
        ci = s.get('ci_pooled')
        return float(ci[1]) if ci is not None else float('nan')

    s_l1_vt = res_val_test['whole_image']['hit_T_minus_prior_whole']
    s_l1_v = res_val['whole_image']['hit_T_minus_prior_whole']
    s_l1_t = res_test['whole_image']['hit_T_minus_prior_whole']
    lo_l1 = _ci_lo(s_l1_vt)
    pos_both = bool(s_l1_v['pooled'] > 0.0 and s_l1_t['pooled'] > 0.0)
    pass_l1 = bool(np.isfinite(lo_l1) and lo_l1 > 0.0 and pos_both)

    s_l2_vt = res_val_test['whole_image']['hit_T_minus_C']
    lo_l2 = _ci_lo(s_l2_vt)
    pass_l2 = bool(np.isfinite(lo_l2) and lo_l2 > 0.0)

    s_r_tc = res_val_test['within_roi']['rank_T_minus_C']
    s_r_tp = res_val_test['within_roi']['rank_T_minus_prior_roi']
    assert s_r_tc['n'] == s_r_tp['n'] and s_r_tc['n_patients'] == s_r_tp['n_patients'], (
        'rank(T)-rank(C) va rank(T)-rank(prior_roi) khong tren cung tap cap du dieu kien -> DUNG')
    lo_r_tc, lo_r_tp = _ci_lo(s_r_tc), _ci_lo(s_r_tp)
    pass_r_tc = bool(np.isfinite(lo_r_tc) and lo_r_tc > 0.0)
    pass_r_tp = bool(np.isfinite(lo_r_tp) and lo_r_tp > 0.0)
    pass_roi_both = bool(pass_r_tc and pass_r_tp)

    return dict(
        p4_hit_T_minus_prior_whole=dict(
            passed=pass_l1,
            estimate=float(s_l1_vt['pooled']),
            ci95=[lo_l1, _ci_hi(s_l1_vt)],
            val_estimate=float(s_l1_v['pooled']),
            test_estimate=float(s_l1_t['pooled']),
            val_and_test_positive=pos_both,
            n_units=int(s_l1_vt['n']),
            n_patients=int(s_l1_vt['n_patients']),
            n_boot_used=int(s_l1_vt['n_boot_used']),
        ),
        p4_hit_T_minus_C=dict(
            passed=pass_l2,
            estimate=float(s_l2_vt['pooled']),
            ci95=[lo_l2, _ci_hi(s_l2_vt)],
            val_estimate=float(res_val['whole_image']['hit_T_minus_C']['pooled']),
            test_estimate=float(res_test['whole_image']['hit_T_minus_C']['pooled']),
            n_units=int(s_l2_vt['n']),
            n_patients=int(s_l2_vt['n_patients']),
            n_boot_used=int(s_l2_vt['n_boot_used']),
        ),
        within_roi_rank_T_minus_C=dict(
            passed=pass_r_tc,
            estimate=float(s_r_tc['pooled']),
            ci95=[lo_r_tc, _ci_hi(s_r_tc)],
            val_estimate=float(res_val['within_roi']['rank_T_minus_C']['pooled']),
            test_estimate=float(res_test['within_roi']['rank_T_minus_C']['pooled']),
            n_units_eligible=int(s_r_tc['n']),
            n_patients=int(s_r_tc['n_patients']),
            n_boot_used=int(s_r_tc['n_boot_used']),
        ),
        within_roi_rank_T_minus_prior_roi=dict(
            passed=pass_r_tp,
            estimate=float(s_r_tp['pooled']),
            ci95=[lo_r_tp, _ci_hi(s_r_tp)],
            val_estimate=float(res_val['within_roi']['rank_T_minus_prior_roi']['pooled']),
            test_estimate=float(res_test['within_roi']['rank_T_minus_prior_roi']['pooled']),
            n_units_eligible=int(s_r_tp['n']),
            n_patients=int(s_r_tp['n_patients']),
            n_boot_used=int(s_r_tp['n_boot_used']),
        ),
        within_roi_joint_claim=dict(
            passed=pass_roi_both,
            n_units_eligible=int(s_r_tc['n']),
            interpretation=(
                'giam sat vi tri cai thien xep hang trong vung va vuot san giai phau'
                if pass_roi_both else
                'KHONG du bang chung de ket luan dong thoi hon C va vuot san giai phau trong vung'
            ),
        ),
    )
