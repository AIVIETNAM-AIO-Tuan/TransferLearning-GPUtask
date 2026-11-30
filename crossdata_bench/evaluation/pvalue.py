# -*- coding: utf-8 -*-
"""p-value bootstrap của hiệu ghép cặp (0.8.0; Tuấn 30/11: "mấy cái khác cũng cần p value") — CÙNG công thức với vindr28.pvalue (module 94; bộ kiểm so hai bản
trên cùng dữ liệu), chép vào đây để notebook 93p không phải tải thêm gói của module khác.

    p_percentile(r)   hai phía, nghịch đảo khoảng phân vị: 2 * min(P*(r <= 0), P*(r >= 0)), có +1 (không bao giờ ra 0).
                      Khoảng phân vị 95 % (bootstrap.ci95) không chứa 0  <=>  p < 0,05 (trừ sát ngưỡng).
    max_stat(diffs)   M [lần rút] = max_k |R_k - d_k| / se_k và t_k = |d_k| / se_k — ĐÚNG đại lượng của vindr_bench.evaluation.compare.max_t.
    p_max_t(diffs)    p hiệu chỉnh cho cả họ: p_j = P*(M >= t_j), có +1. Khoảng đồng thời 95 % không chứa 0  <=>  p_j < 0,05 (trừ sát ngưỡng).
    family(diffs)     khoảng đồng thời (compare.max_t, KHÔNG luật — hiệu của AUROC / AUPRC không có hai nửa) + p danh nghĩa + p hiệu chỉnh + số phép mà hai
                      cách đọc lệch nhau ở mức 0,05.

`diffs` = list kết quả bootstrap.diff (d, ci, rut [n_boot], se, ...)."""
import numpy as np

ALPHA = 0.05


def p_percentile(r):
    '''p hai phía của H0 "hiệu = 0" từ các lần rút bootstrap r của hiệu (lần rút NaN — bị loại — không tính).'''
    r = np.asarray(r, dtype=np.float64)
    r = r[np.isfinite(r)]
    n = len(r)
    if n == 0:
        return float('nan')
    return float(min(1.0, 2.0 * min((np.sum(r <= 0) + 1) / (n + 1), (np.sum(r >= 0) + 1) / (n + 1))))


def max_stat(diffs):
    '''-> (M [lần rút dùng được], t [họ]).'''
    R = np.stack([np.asarray(x['rut'], dtype=np.float64) for x in diffs])
    R = R[:, np.isfinite(R).all(0)]
    d = np.array([x['d'] for x in diffs], dtype=np.float64)
    se = R.std(1, ddof=1)
    assert R.shape[1] > 1 and bool((se > 0).all()), 'p_max_t: mot phep so co do lech chuan bootstrap = 0 (hai o trung nhau?) -> khong dinh nghia duoc'
    return np.max(np.abs(R - d[:, None]) / se[:, None], 0), np.abs(d) / se


def p_max_t(diffs):
    '''p hiệu chỉnh max-T của từng phép so trong họ (list float, cùng thứ tự diffs).'''
    M, t = max_stat(diffs)
    return [float((np.sum(M >= tj) + 1) / (len(M) + 1)) for tj in t]


def _no_rule(d, lo, hi, nua):
    return ''


def family(diffs):
    '''-> dict(q, phep_so = [dict(d, ci, ci_dong_thoi, p, p_hc, khoang_loai_0)], lech_p_khoang).'''
    from vindr_bench.evaluation import compare as CP
    q, sim = CP.max_t(diffs, rules=[_no_rule] * len(diffs))
    pa = p_max_t(diffs)
    out = []
    for x, s, p in zip(diffs, sim, pa):
        lo, hi = s['ci_dong_thoi']
        out.append(dict(d=float(x['d']), ci=[float(v) for v in x['ci']], ci_dong_thoi=[float(lo), float(hi)], p=p_percentile(x['rut']), p_hc=p,
                        khoang_loai_0=bool(lo > 0 or hi < 0)))
    return dict(q=float(q), phep_so=out, lech_p_khoang=sum(1 for r in out if (r['p_hc'] < ALPHA) != r['khoang_loai_0']))
