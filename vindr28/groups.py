# -*- coding: utf-8 -*-
"""Nhóm nhãn VinDr-CXR theo cách chia của CHÍNH bộ dữ liệu + AP theo nhóm ở từng lần rút bootstrap (docs/PLAN_94D_NHOM_NHAN_VINDR.md §2–§5).

    LABELS          28 nhãn (tên, bí danh chuẩn hoá, nhóm, số ca dương ở test 3.000 ảnh): 22 'cb' = cục bộ (bác sĩ vẽ hộp), 6 'tc' = toàn cục (ấn tượng chẩn
                    đoán cả ảnh) — bài VinDr-CXR; = bảng NHAN_85 của experiments/85_vindr/dung_85.py. 85a đọc tệp thật: số ca dương test lệch 0 ở cả 28 nhãn;
                    mọi cặp (ảnh, nhãn cục bộ) dương có hộp, mọi hộp có nhãn (train + test); nhãn toàn cục không có hộp.
    group_columns   tên nhãn của một nguồn -> cột của từng nhóm + CỔNG tên / số ca dương (PLAN_94D §6, mục 1–2)
    group_stats     một bộ dự đoán [N, 28] -> AP từng nhãn ở từng lần rút (stats28.column_draws_fast, CÙNG dãy rút 89t / 92) -> TB theo nhóm (cách B / D) từng
                    lần rút, số điểm, hai nửa test; kèm ap_b 28 nhãn (stats28.macro) + AP từng nhãn cho cổng so với bộ nhớ đệm 94a / 94b, và độ lệch của
                    đồng nhất gộp nhóm (mục 3–4)
    cell            ô khuôn compare.make_cell (p21 mang số của nhóm) -> gọi lại compare.diff / diff_of_diffs / max_t
    rule            cách đọc tương phản (§5): cận dưới > 0 -> 'cuc bo hon'; cận trên < 0 -> 'toan cuc hon'; còn lại 'chua phan biet'

Nhóm 'tc5' = toàn cục bỏ No finding (nhãn phủ định) — biến thể độ nhạy đặt trước, chỉ mô tả."""
import re

import numpy as np

from vindr_bench.evaluation import compare as CP
from vindr_bench.evaluation import metrics as M
from vindr_bench.evaluation import panels as P

from . import config as C
from . import stats28 as S

LABELS = (
    ('Aortic enlargement', ('aorticenlargement',), 'cb', 220),
    ('Atelectasis', ('atelectasis',), 'cb', 86),
    ('Cardiomegaly', ('cardiomegaly',), 'cb', 309),
    ('Calcification', ('calcification',), 'cb', 194),
    ('Clavicle fracture', ('claviclefracture',), 'cb', 2),
    ('Consolidation', ('consolidation',), 'cb', 96),
    ('Edema', ('edema', 'oedema'), 'cb', 0),
    ('Emphysema', ('emphysema',), 'cb', 3),
    ('Enlarged PA', ('enlargedpa', 'enlargedpulmonaryartery'), 'cb', 8),
    ('ILD', ('ild', 'interstitiallungdisease', 'interstitiallungdiseaseild'), 'cb', 221),
    ('Infiltration', ('infiltration',), 'cb', 58),
    ('Lung cavity', ('lungcavity',), 'cb', 9),
    ('Lung cyst', ('lungcyst',), 'cb', 2),
    ('Lung Opacity', ('lungopacity',), 'cb', 84),
    ('Mediastinal shift', ('mediastinalshift',), 'cb', 20),
    ('Nodule/Mass', ('nodulemass',), 'cb', 176),
    ('Pulmonary fibrosis', ('pulmonaryfibrosis',), 'cb', 217),
    ('Pneumothorax', ('pneumothorax',), 'cb', 18),
    ('Pleural thickening', ('pleuralthickening',), 'cb', 169),
    ('Pleural effusion', ('pleuraleffusion',), 'cb', 111),
    ('Rib fracture', ('ribfracture',), 'cb', 11),
    ('Other lesion', ('otherlesion', 'otherlesions'), 'cb', 94),
    ('Lung tumor', ('lungtumor', 'lungtumour'), 'tc', 80),
    ('Pneumonia', ('pneumonia',), 'tc', 246),
    ('Tuberculosis', ('tuberculosis',), 'tc', 164),
    ('Other diseases', ('otherdiseases', 'otherdisease'), 'tc', 657),
    ('COPD', ('copd', 'chronicobstructivepulmonarydisease'), 'tc', 2),
    ('No finding', ('nofinding',), 'tc', 2051),
)
NEGATION = 'No finding'
N_GROUP = dict(cb=22, tc=6, tc5=5)
GROUPS = ('cb', 'tc', 'tc5')
MAIN = ('cb', 'tc')
GROUP_TEXT = dict(cb='cuc bo (22 nhan co hop)', tc='toan cuc (6 nhan)', tc5='toan cuc bo No finding (5 nhan; DO NHAY)')
HOWS = ('b', 'd')
HOW_TEXT = dict(b='cach B trong nhom (nhan vang trong lan rut bi bo)', d='cach D trong nhom (tap co dinh nhan co ca duong test, vang = 0)')
VERDICTS = ('cuc bo hon', 'toan cuc hon', 'chua phan biet')


def norm(s):
    '''Khoá so tên nhãn: chữ thường, bỏ ký tự không phải chữ / số ('Other disease' và 'Other diseases' cùng nhận diện qua bí danh).'''
    return re.sub(r'[^a-z0-9]', '', str(s).lower())


def group_columns(names, target=None, labels=None):
    '''Tên nhãn theo thứ tự cột của MỘT nguồn (+ ma trận nhãn test) -> ({nhóm: [cột]}, [tên chuẩn theo cột]). CỔNG: đủ 28 nhãn, mỗi nhãn đúng một cột,
       chia 22 / 6 (+ 5); số ca dương test từng nhãn = LABELS (khi có target). labels: thay bảng (chỉ bộ kiểm dữ liệu giả).'''
    labels = LABELS if labels is None else labels
    alias = {a: (n, g, k) for n, al, g, k in labels for a in al}
    assert len(alias) == sum(len(al) for _, al, _, _ in labels), 'bang nhan: mot bi danh thuoc hai nhan -> DUNG'
    found = [alias.get(norm(x)) for x in names]
    miss = [x for x, f in zip(names, found) if f is None]
    assert not miss and len(names) == len(labels) and len({f[0] for f in found}) == len(labels), (
        f'ten nhan cua nguon KHAC bang 28 nhan: la {miss[:4]}, {len(names)} cot / {len(labels)} nhan -> DUNG')
    cols = {g: [j for j, f in enumerate(found) if f[1] == g] for g in MAIN}
    neg = [j for j in cols['tc'] if found[j][0] == NEGATION]
    assert len(neg) == 1, 'khong thay nhan phu dinh (No finding) trong nhom toan cuc -> DUNG'
    cols['tc5'] = [j for j in cols['tc'] if j != neg[0]]
    got = {g: len(cols[g]) for g in GROUPS}
    assert got == N_GROUP, f'so nhan moi nhom {got} != {N_GROUP} -> DUNG'
    if target is not None:
        pos = np.asarray(target).sum(0)
        bad = [(found[j][0], int(pos[j]), found[j][2]) for j in range(len(names)) if int(pos[j]) != int(found[j][2])]
        assert not bad, f'so ca duong test KHAC bang 28 nhan (ten, nguon, bang): {bad[:4]} -> DUNG'
    return cols, [f[0] for f in found]


def group_draws(AP, gcols, has_pos):
    '''AP [B, L] (NaN = nhãn không có ca dương trong lần rút) -> {nhóm: dict(b [B], k [B], d [B])}.
       b: TB AP các nhãn của nhóm CÓ ca dương trong lần rút (NaN nếu không nhãn nào); k: số nhãn đó;
       d: TB trên tập CỐ ĐỊNH các nhãn của nhóm có ca dương trên CẢ test (has_pos), nhãn vắng trong lần rút = 0.'''
    out = {}
    for g, c in gcols.items():
        A = AP[:, list(c)]
        fin = np.isfinite(A)
        k = fin.sum(1)
        b = np.where(k > 0, np.where(fin, A, 0.0).sum(1) / np.maximum(k, 1), np.nan)
        fixed = [j for j in c if has_pos[j]]
        Af = AP[:, fixed]
        d = np.where(np.isfinite(Af), Af, 0.0).mean(1) if fixed else np.full(len(AP), np.nan)
        out[g] = dict(b=b, k=k.astype(np.int64), d=d)
    return out


def group_point(ap_lop, gcols):
    '''AP từng nhãn trên một tập ảnh (NaN = không ca dương) -> {nhóm: TB các nhãn có ca dương} (trên cả test: cách B = cách D).'''
    a = np.asarray(ap_lop, dtype=np.float64)
    out = {}
    for g, c in gcols.items():
        v = a[list(c)]
        v = v[np.isfinite(v)]
        out[g] = float(v.mean()) if len(v) else float('nan')
    return out


def group_stats(preds, target, cols, gcols, n_boot=C.N_BOOT, seed=C.BOOT_SEED, half_seed=C.HALF_SEED):
    '''Một bộ dự đoán test [N, 28] -> dict(ap28_lop, ap_b [B] (28 nhãn, cổng), diem {nhóm}, b / d / k {nhóm: [B]}, nua_b / nua_d {nhóm: [hai nửa]},
       lech_dong_nhat (|ap_b − (k_cb·b_cb + k_tc·b_tc) / (k_cb + k_tc)| lớn nhất), mat_nhan {nhóm: số lần rút có nhãn (có ca dương test) vắng}).'''
    preds, target = np.asarray(preds, dtype=np.float32), np.asarray(target)
    assert preds.shape == target.shape and preds.shape[1] == len(cols['p28']) and np.isfinite(preds).all(), 'du doan / nhan KHONG khop hoac khong huu han -> DUNG'
    pt = P.point(preds, target, cols['p28'])
    AP, AU = S.column_draws_fast(target, preds, CP.weights(len(target), n_boot, seed))
    ap_b = S.macro(AP, AU, cols)[0]
    has_pos = np.asarray(target).sum(0) > 0
    gd = group_draws(AP, gcols, has_pos)
    half = M.halves(len(target), half_seed)
    nb, nd = {g: [] for g in gcols}, {g: [] for g in gcols}
    for h in (0, 1):
        m = half == h
        a = np.asarray(P.point(preds[m], target[m], cols['p28'])['ap_lop'], dtype=np.float64)
        pb = group_point(a, gcols)
        for g, c in gcols.items():
            nb[g].append(pb[g])
            fixed = [j for j in c if has_pos[j]]
            nd[g].append(float(np.nan_to_num(a[fixed]).mean()) if fixed else float('nan'))
    kc, kt = gd['cb']['k'], gd['tc']['k']
    comb = np.where(kc + kt > 0, (kc * np.nan_to_num(gd['cb']['b']) + kt * np.nan_to_num(gd['tc']['b'])) / np.maximum(kc + kt, 1), np.nan)
    ok = np.isfinite(comb) & np.isfinite(ap_b)
    lech = float(np.max(np.abs(comb[ok] - ap_b[ok]))) if ok.any() else float('nan')
    same_nan = bool(np.array_equal(np.isfinite(comb), np.isfinite(ap_b)))
    lost = {g: int((gd[g]['k'] < sum(1 for j in c if has_pos[j])).sum()) for g, c in gcols.items()}
    return dict(ap28_lop=[float(v) for v in pt['ap_lop']], ap_b=ap_b, diem=group_point(pt['ap_lop'], gcols),
                b={g: gd[g]['b'] for g in gcols}, d={g: gd[g]['d'] for g in gcols}, k={g: gd[g]['k'] for g in gcols},
                nua_b=nb, nua_d=nd, lech_dong_nhat=lech if same_nan else float('inf'), mat_nhan=lost)


def cell(stats, grp, how='b'):
    '''[group_stats của từng hạt / từng lần rút nhãn, đúng thứ tự] -> ô khuôn compare.make_cell cho nhóm `grp` theo cách `how` (p21 mang số của nhóm):
       số điểm = TB số điểm các bộ (cả test: B = D); m21 = TB các bộ ở từng lần rút; nua = TB hai nửa.'''
    assert how in HOWS and stats, (how, len(stats))
    pts = [float(s['diem'][grp]) for s in stats]
    m = np.mean([np.asarray(s[how][grp], dtype=np.float64) for s in stats], 0)
    v = m[np.isfinite(m)]
    return dict(so_hat=len(stats), diem={'p21': {'ap': float(np.mean(pts))}}, tung_hat=pts, sd=float(np.std(pts, ddof=1)) if len(pts) > 1 else None,
                m21=m, m7=m, ci21=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float('nan')] * 2,
                loai21=int(np.isnan(m).sum()), nua=[float(np.mean([s['nua_' + how][grp][h] for s in stats])) for h in (0, 1)])


def rule(d, lo, hi, nua=None):
    '''Cách đọc tương phản cục bộ − toàn cục (PLAN_94D §5) trên một khoảng (danh nghĩa hoặc đồng thời).'''
    if lo > 0:
        return VERDICTS[0]
    if hi < 0:
        return VERDICTS[1]
    return VERDICTS[2]


def contrast(a, b, g1='cb', g0='tc', how='b'):
    '''Tương phản (A − B ở nhóm g1) − (A − B ở nhóm g0) trên cùng lần rút. a / b: {nhóm: {cách: ô}}. -> dict khuôn compare.diff_of_diffs.'''
    return CP.diff_of_diffs(a[g1][how], b[g1][how], a[g0][how], b[g0][how])


def mean_over_seeds(pairs):
    '''Hiệu TB 2 seed: pairs = [(ô a, ô b) từng seed] cùng lần rút -> dict(d, ci danh nghĩa, rut, tung_seed).'''
    r = np.mean([a['m21'] - b['m21'] for a, b in pairs], 0)
    v = r[np.isfinite(r)]
    return dict(d=float(np.mean([a['diem']['p21']['ap'] - b['diem']['p21']['ap'] for a, b in pairs])), rut=r,
                ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float('nan')] * 2,
                tung_seed=[float(a['diem']['p21']['ap'] - b['diem']['p21']['ap']) for a, b in pairs])


def mean_contrast_over_seeds(quads):
    '''Tương phản TB 2 seed: quads = [(a_g1, b_g1, a_g0, b_g0) từng seed] -> dict(d, ci danh nghĩa, rut, tung_seed).'''
    r = np.mean([(a1['m21'] - b1['m21']) - (a0['m21'] - b0['m21']) for a1, b1, a0, b0 in quads], 0)
    v = r[np.isfinite(r)]
    each = [float((a1['diem']['p21']['ap'] - b1['diem']['p21']['ap']) - (a0['diem']['p21']['ap'] - b0['diem']['p21']['ap'])) for a1, b1, a0, b0 in quads]
    return dict(d=float(np.mean(each)), rut=r, ci=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float('nan')] * 2,
                tung_seed=each)
