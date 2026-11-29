# -*- coding: utf-8 -*-
"""Ô của notebook `94d_vindr28_nhom_nhan` (Colab CPU; docs/PLAN_94D_NHOM_NHAN_VINDR.md): lợi ở 22 nhãn CỤC BỘ so với 6 nhãn TOÀN CỤC của VinDr-CXR (cách
chia của chính bộ dữ liệu) — chấm lại dự đoán test đã lưu, CÙNG dãy rút với 89t / 92 / 94a / 94b.

    A1 / A2   ArrE − RAD-DINO công khai: Ver2 kho đệm vuông không cân bằng (TB 5 hạt) / Ver1 (một lượt), 4 đầu — dự đoán 89 (hàm gom của 89t)
    B1 / B2   (3) − (0) ít nhãn s42 / s43: TB token patch, k-NN / logistic x 1 / 10 / 100 % — dự đoán float32 của 94c (đường đọc của 94b)
    B3        TB 2 seed của B1 + B2

    C2 setup    khối Drive + phiên bản ba gói + nhóm + cách đọc (in ra)
    C3 load     dự đoán A (89: ArrE + RAD-DINO, Ver1 + Ver2 kho kcb) + B (94c: hàng (3), (0), s42 + s43) + bộ nhớ đệm 28 nhãn của 94a / 94b
    C4 score    AP từng nhãn từng lần rút -> nhóm; CỔNG (PLAN_94D §6) -> ô {nhóm: {cách: ô}}
    C5 compare  hiệu trong nhóm + tương phản cục bộ − toàn cục: CI95 danh nghĩa + khoảng đồng thời 95 % trong từng họ (A1, A2, B1, B2); B3 danh nghĩa;
                độ nhạy (toàn cục bỏ No finding) + cách D
    C6 labels   AP từng nhãn (số điểm) + hiệu từng nhãn của A1 / B3 — MÔ TẢ, không CI
    C7 sync     JSON + CSV -> dong_bo()

Chỉ in SỐ TỔNG HỢP (luật PhysioNet)."""
import os
import time

import numpy as np

from .. import __version__
from .. import config as C
from .. import groups as G
from .. import stats28 as S
from . import common as U
from . import it_nhan as NI

VINDR_BENCH_VERSION = '0.12.0'
FROZEN_PROBE_VERSION = '0.3.0'
A_ENC = ('b', 'raddino')                           # ArrE, RAD-DINO công khai
A_FAMS = (('A1', 'v2'), ('A2', 'v1'))              # họ -> phiên bản 89; cả hai ở kho đệm vuông KHÔNG cân bằng
A_STORE = 'kcb'
A_TEXT = dict(A1='Ver2 kho dem vuong KHONG can bang, TB 5 hat dau doc (nhom cot 1 Bang 2)', A2='Ver1 = ma + moi truong CheXFound, mot luot (nhom cot 2 Bang 2)')
B_SRC = (('B1', 's42'), ('B2', 's43'))
SENS = (('tc5', 'b'), ('tc', 'd'), ('tc5', 'd'))   # độ nhạy (mô tả): toàn cục bỏ No finding; cách D
READING = ('PLAN_94D 5 (dat truoc khi tinh): DOC CHINH = tuong phan c = (hieu o nhan cuc bo) − (hieu o nhan toan cuc), cach B, khoang DONG THOI 95 % '
           '(max-T) trong tung ho A1 / A2 / B1 / B2: can duoi > 0 -> "cuc bo hon", can tren < 0 -> "toan cuc hon", con lai "chua phan biet". B3 (TB 2 seed) '
           '+ hieu trong nhom: CI95 danh nghia, MO TA. Do nhay (toan cuc bo No finding; cach D): MO TA. PHAN TICH SAU voi test VinDr; CI chua 0 = CHUA phat '
           'hien khac, khong phai "bang nhau".')


def setup(ns, log=print):
    '''C2. -> CTX.'''
    import frozen_probe
    import vindr_bench
    import vindr28
    d = U.drive_api(ns, C.RUN_TAGS['nhom'])
    assert vindr_bench.__version__ == VINDR_BENCH_VERSION and frozen_probe.__version__ == FROZEN_PROBE_VERSION, (
        f'vindr_bench {vindr_bench.__version__} / frozen_probe {frozen_probe.__version__} KHAC ban ghim -> DUNG')
    goi = dict(vindr28=dict(phien_ban=__version__, sha=getattr(vindr28, 'V28_SHA', None)),
               vindr_bench=dict(phien_ban=vindr_bench.__version__, sha=getattr(vindr_bench, 'GOI_SHA', None)),
               frozen_probe=dict(phien_ban=frozen_probe.__version__, sha=getattr(frozen_probe, 'FP_SHA', None)))
    log(f"94d | vindr28 {__version__} @ {(goi['vindr28']['sha'] or '?')[:12]} + vindr_bench {vindr_bench.__version__} @ {(goi['vindr_bench']['sha'] or '?')[:12]} + "
        f"frozen_probe {frozen_probe.__version__} @ {(goi['frozen_probe']['sha'] or '?')[:12]} | numpy {np.__version__} | {os.cpu_count()} CPU")
    log('nhom (cach chia cua CHINH bo du lieu; 85a: moi cap (anh, nhan cuc bo) duong co hop, moi hop co nhan): '
        + ' | '.join(f'{g} = {G.GROUP_TEXT[g]}' for g in G.GROUPS) + '; Edema 0 ca duong test -> AP nhom cuc bo tren 21 nhan')
    log('dai luong: AP bac thang; ' + ' | '.join(f'{h}: {G.HOW_TEXT[h]}' for h in G.HOWS)
        + f'; bootstrap {C.N_BOOT} lan theo anh, hat {C.BOOT_SEED} (= 89t / 92 / 94a / 94b); KHONG tinh AUROC theo nhom')
    log(READING)
    return dict(drive=d, goi=goi, t=time.strftime('%Y%m%d_%H%M%S'))


def load(ctx, log=print):
    '''C3. Dự đoán A + B, nhóm cột của từng nguồn (cổng tên + số ca dương), bộ nhớ đệm 28 nhãn của 94a / 94b.'''
    from vindr_bench.evaluation import collect as CL
    from vindr_bench.evaluation import compare as CP
    from vindr_bench.evaluation import panels as P
    FC, CB, CS = NI._cfg()
    d = ctx['drive']
    dl = CL.collect(d, list(A_ENC), (A_STORE,), log=U.quiet)
    want = {(ver, A_STORE, e, h, 'luat') for _, ver in A_FAMS for e in A_ENC for h in CL.HEADS}
    a_sets = [s for s in dl['sets'] if s.cell in want]
    by = {}
    for s in a_sets:
        by.setdefault(s.cell, []).append(s)
    miss = sorted(want - set(by))
    assert not miss, f'thieu o A (ArrE / RAD-DINO, Ver1 / Ver2 kho {A_STORE}, nhanh luat): {miss[:4]} -> DUNG'
    for (ver, _, e, h, _), v in sorted(by.items()):
        need = C.SEEDS_V2 if ver == 'v2' else 1
        assert len(v) == need and len({x.seed for x in v}) == need, f'{ver} {e} {h}: {len(v)} bo / {len({x.seed for x in v})} hat, can {need} -> DUNG'
    for _, ver in A_FAMS:
        for h in CL.HEADS:
            sa = sorted(x.seed for x in by[(ver, A_STORE, 'b', h, 'luat')])
            sr = sorted(x.seed for x in by[(ver, A_STORE, 'raddino', h, 'luat')])
            assert sa == sr, f'{ver} {h}: hat ArrE {sa} KHAC hat RAD-DINO {sr} -> DUNG'
    ka = {CP.target_key(s.target) for s in a_sets}
    assert len(ka) == 1, f'nhan test cua cac bo A khac nhau ({sorted(ka)}) -> DUNG'
    t_a = a_sets[0].target
    a_cols = P.panel_columns(dl['nhan'], dl['lop_chinh'], t_a)
    a_g, ten = G.group_columns(dl['nhan'], t_a)
    log(f"A (89, ham gom cua 89t): {len(a_sets)} bo = " + ', '.join(f"{ver} {e} {sum(len(by[(ver, A_STORE, e, h, 'luat')]) for h in CL.HEADS)}"
                                                                for _, ver in A_FAMS for e in A_ENC)
        + f" | nhan test {t_a.shape[0]:,} anh x {t_a.shape[1]} | ten + so ca duong 28 nhan = bang NHAN_85: DAT | nhom: "
        + ', '.join(f'{g} {len(a_g[g])} cot' for g in G.GROUPS))
    NI.load(ctx, log=log)
    lab, target = ctx['nhan'], ctx['target']
    b_cols = P.panel_columns(lab['ten_nhan'], lab['lop_chinh'], target)
    b_g, ten_b = G.group_columns(lab['ten_nhan'], target)
    assert ten_b == ten, 'thu tu ten nhan cua nguon B KHAC nguon A (bang AP tung nhan C6 se lech cot) -> DUNG'
    same_t = CP.target_key(target) == next(iter(ka))
    log(f"B (94c): ten + so ca duong 28 nhan = bang NHAN_85: DAT | thu tu ten = A: TRUNG | ma tran nhan test = A: "
        f"{'TRUNG' if same_t else 'KHAC (moi phep so van ghep cap TRONG nguon)'}")
    r43 = {CS.BASE[r]: r for r in NI._rows()['s43']}
    rows = dict(s42={b: b for b in FC.PAIR}, s43={b: r43[b] for b in FC.PAIR})
    b_items = []
    for _, src in B_SRC:
        pr = ctx['nguon'][src]['du_doan']
        for base, row in rows[src].items():
            for p in FC.PROBES:
                for f in FC.FRACTIONS:
                    ks = sorted(k for k in pr if k[:4] == (row, FC.PRIMARY_FEATURE, p, f))
                    assert len(ks) == FC.N_DRAWS[f] and [k[4] for k in ks] == list(range(FC.N_DRAWS[f])), (
                        f'{src} {row} {p} {f}: {len(ks)} lan rut nhan, can {FC.N_DRAWS[f]} -> DUNG')
                    b_items += [((src, base, p, f, k[4]), pr[k]) for k in ks]
    log(f"B: {len(b_items)} bo = 2 seed x 2 hang ((3), (0)) x {len(FC.PROBES)} dau x {sum(FC.N_DRAWS.values())} lan rut nhan "
        f"(1 % x{FC.N_DRAWS[0.01]}, 10 % x{FC.N_DRAWS[0.10]}, 100 % x{FC.N_DRAWS[1.0]})")
    ctx['cache_a'] = U.load_caches(d, (C.FOLDER, C.RUN_TAGS['bench']), log)
    ctx['cache_b'] = U.load_caches(d, (C.FOLDER, C.RUN_TAGS['it_nhan']), log)
    assert ctx['cache_a'] and ctx['cache_b'], 'chua doc duoc bo nho dem 28 nhan cua 94a / 94b -> chay 94a / 94b truoc. DUNG'
    ctx.update(a_sets=a_sets, a_cols=a_cols, a_g=a_g, ten=ten, b_items=b_items, b_cols=b_cols, b_g=b_g, so_duong=[int(v) for v in np.asarray(t_a).sum(0)])
    return dict(a=len(a_sets), b=len(b_items))


def _same(x, y):
    return bool(np.array_equal(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), equal_nan=True))


def score(ctx, log=print, workers=None):
    '''C4. -> dict(a {(ver, encoder, đầu): {nhóm: {cách: ô}}}, b {(nguồn, hàng, đầu, tỉ lệ): {nhóm: {cách: ô}}}).'''
    jobs, meta = [], []
    for s in ctx['a_sets']:
        jobs.append((s.preds, s.target, ctx['a_cols'], ctx['a_g']))
        meta.append(('a', s, S.stats_key(s.preds, s.target, ctx['a_cols'])))
    for ref, pv in ctx['b_items']:
        jobs.append((pv, ctx['target'], ctx['b_cols'], ctx['b_g']))
        meta.append(('b', ref, S.stats_key(pv, ctx['target'], ctx['b_cols'])))
    cache = dict(a=ctx['cache_a'], b=ctx['cache_b'])
    miss = [m[1].cell if m[0] == 'a' else m[1] for m in meta if m[2] not in cache[m[0]]]
    assert not miss, (f'{len(miss)} bo KHONG co trong bo nho dem 28 nhan cua 94a / 94b (du doan / nhan / cot KHAC luot da cham): {miss[:3]} -> DUNG, gui Claude '
                      'dong nay')
    workers = workers or min(2, os.cpu_count() or 1)
    log(f"{len(jobs)} bo du doan (A {sum(m[0] == 'a' for m in meta)}, B {sum(m[0] == 'b' for m in meta)}) — moi bo co trong bo nho dem 94a / 94b | AP tung nhan "
        f"tung lan rut ({workers} tien trinh; uoc ~2,4 giay / bo theo so do o 94a tren Colab)")
    t0 = time.time()
    stats = S.many(jobs, workers, log=log, fn=G.group_stats, label='nhom')
    ctx['phut_tinh'] = (time.time() - t0) / 60
    worst_ap, worst_id, bad = 0.0, 0.0, []
    for (kind, ref, key), st in zip(meta, stats):
        c = cache[kind][key]
        a, b = np.asarray(st['ap_b'], dtype=np.float64), np.asarray(c['ap_b'], dtype=np.float64)
        nan_ok = bool(np.array_equal(np.isnan(a), np.isnan(b)))
        ok = np.isfinite(a) & np.isfinite(b)
        lech = float(np.max(np.abs(a[ok] - b[ok]))) if ok.any() else float('inf')
        lop = _same(st['ap28_lop'], c['ap28_lop'])
        worst_ap, worst_id = max(worst_ap, lech), max(worst_id, st['lech_dong_nhat'])
        if not (nan_ok and lop and lech <= C.TOL_CACHE and st['lech_dong_nhat'] <= C.TOL_ID):
            bad.append((ref.cell if kind == 'a' else ref, dict(nan_trung=nan_ok, ap_lop_trung=lop, lech_ap28b=lech, lech_dong_nhat=st['lech_dong_nhat'])))
    lost = sorted({st['mat_nhan']['tc'] for st in stats})
    log(f"CONG (PLAN_94D 6): AP tung nhan (so diem) TRUNG bo nho dem: {len(stats) - sum(not x[1]['ap_lop_trung'] for x in bad)} / {len(stats)} | AP28-B tung lan "
        f"rut tinh lai tu AP tung nhan: lech lon nhat {worst_ap:.1e} (nguong {C.TOL_CACHE:g}, bo nho dem float32) | dong nhat gop hai nhom = AP28-B: lech lon "
        f"nhat {worst_id:.1e} (nguong {C.TOL_ID:g}) -> " + ('DAT' if not bad else f'TRUOT {len(bad)} bo'))
    log(f"  lan rut nhom toan cuc thieu nhan co ca duong test (COPD 2 ca duong, uoc ~13 %): {lost} / {C.N_BOOT} (cung nhan test -> moi bo nhu nhau)")
    assert not bad, f'cong TRUOT o {bad[:2]} -> DUNG, gui Claude dong tren'
    ga, gb = {}, {}
    for (kind, ref, _), st in zip(meta, stats):
        if kind == 'a':
            ga.setdefault((ref.ver, ref.encoder, ref.head), []).append((ref.seed, st))
        else:
            gb.setdefault(ref[:4], []).append((ref[4], st))

    def build(groups):
        o, lop = {}, {}
        for k, v in groups.items():
            sts = [st for _, st in sorted(v, key=lambda x: x[0])]
            o[k] = {g: {h: G.cell(sts, g, h) for h in G.HOWS} for g in G.GROUPS}
            lop[k] = [float(x) for x in np.mean([np.asarray(st['ap28_lop'], dtype=np.float64) for st in sts], 0)]
        return o, lop

    o_a, lop_a = build(ga)
    o_b, lop_b = build(gb)
    ctx.update(o_a=o_a, o_b=o_b, lop_a=lop_a, lop_b=lop_b,
               cong=dict(so_bo=len(stats), truot=len(bad), lech_ap28b_lon_nhat=worst_ap, lech_dong_nhat_lon_nhat=worst_id, lan_rut_thieu_nhan_toan_cuc=lost,
                         phut_tinh=ctx['phut_tinh']))
    log(f"{len(stats)} bo -> o A {len(o_a)} (ver, encoder, dau), o B {len(o_b)} (nguon, hang, dau, ti le) x {len(G.GROUPS)} nhom x {len(G.HOWS)} cach | tinh "
        f"{ctx['phut_tinh']:.1f} phut")
    return dict(a=o_a, b=o_b)


def _family(diffs):
    '''Họ tương phản -> dict(q, phep_so [d, ci_danh_nghia, ci_dong_thoi, doc (đồng thời), doc_danh_nghia]) — compare.max_t với cách đọc của PLAN_94D §5.'''
    from vindr_bench.evaluation import compare as CP
    q, out = CP.max_t(diffs, rules=[G.rule] * len(diffs))
    return dict(q=q, phep_so=[dict(d=x['d'], ci_danh_nghia=x['ci'], ci_dong_thoi=o['ci_dong_thoi'], doc=o['ket_luan'], doc_danh_nghia=G.rule(x['d'], *x['ci']))
                              for x, o in zip(diffs, out)])


def _count(fam):
    labs = [p['doc'] for p in fam['phep_so']]
    return ', '.join(f'{v} {labs.count(v)}' for v in G.VERDICTS) + f' / {len(labs)}'


def _within(a, b):
    from vindr_bench.evaluation import compare as CP
    return {g: {h: CP.diff(a[g][h], b[g][h]) for h in G.HOWS} for g in G.GROUPS}


def _print_family(code, title, recs, fam, sens, label, log, rows):
    log(f'\n=== {code} · {title} | cach B ===')
    log(f"    {'o':<16}{'AP nhom a / b: cuc bo, toan cuc':<36}{'cuc bo: hieu [CI95]':<26}{'toan cuc: hieu [CI95]':<26}"
        f"{'TUONG PHAN cb − tc: hieu [CI95 danh nghia] [DONG THOI] -> doc'}")
    for r, p in zip(recs, fam['phep_so']):
        w = r['nhom']
        pa = f"{U.f3(r['diem']['cb'][0])}/{U.f3(r['diem']['cb'][1])}, {U.f3(r['diem']['tc'][0])}/{U.f3(r['diem']['tc'][1])}"
        log(f"    {label(r):<16}{pa:<36}{U.s3(w['cb']['b']['d']) + ' ' + U.ci(w['cb']['b']['ci']):<26}{U.s3(w['tc']['b']['d']) + ' ' + U.ci(w['tc']['b']['ci']):<26}"
            f"{U.s3(p['d'])} {U.ci(p['ci_danh_nghia'])} {U.ci(p['ci_dong_thoi'])} -> {p['doc']}")
    log(f"    q (max-T 95 %, {len(fam['phep_so'])} phep) = {fam['q']:.2f} | DOC CHINH: {_count(fam)}")
    for (g0, how), fs in sens.items():
        log(f"    do nhay (MO TA) cb − {g0}, cach {how.upper()}: " + '; '.join(f"{label(r)} {U.s3(p['d'])} {U.ci(p['ci_dong_thoi'])}" for r, p in zip(recs, fs['phep_so']))
            + f" | q {fs['q']:.2f} | {_count(fs)}")
    for r, p in zip(recs, fam['phep_so']):
        base = dict(ho=code, o=label(r))
        for g in G.GROUPS:
            for h in G.HOWS:
                x = r['nhom'][g][h]
                rows.append(dict(base, phep='hieu trong nhom', nhom=g, cach=h, hieu=x['d'], ci_danh_nghia_thap=x['ci'][0], ci_danh_nghia_cao=x['ci'][1]))
        rows.append(dict(base, phep='tuong phan cb - tc (DOC CHINH)', nhom='cb-tc', cach='b', hieu=p['d'], ci_danh_nghia_thap=p['ci_danh_nghia'][0],
                         ci_danh_nghia_cao=p['ci_danh_nghia'][1], ci_dong_thoi_thap=p['ci_dong_thoi'][0], ci_dong_thoi_cao=p['ci_dong_thoi'][1], doc=p['doc']))
    for (g0, how), fs in sens.items():
        for r, p in zip(recs, fs['phep_so']):
            rows.append(dict(ho=code, o=label(r), phep=f'tuong phan cb - {g0} (do nhay)', nhom=f'cb-{g0}', cach=how, hieu=p['d'],
                             ci_danh_nghia_thap=p['ci_danh_nghia'][0], ci_danh_nghia_cao=p['ci_danh_nghia'][1], ci_dong_thoi_thap=p['ci_dong_thoi'][0],
                             ci_dong_thoi_cao=p['ci_dong_thoi'][1], doc=p['doc']))


def compare(ctx, log=print):
    '''C5. Họ A1 / A2 / B1 / B2 (khoảng đồng thời trong họ) + B3 (TB 2 seed, danh nghĩa).'''
    from vindr_bench.evaluation import collect as CL
    FC, _, _ = NI._cfg()
    oa, ob, rows, res = ctx['o_a'], ctx['o_b'], [], {}
    log(READING)
    for code, ver in A_FAMS:
        recs = []
        for h in CL.HEADS:
            a, b = oa[(ver, 'b', h)], oa[(ver, 'raddino', h)]
            recs.append(dict(dau=h, nhom=_within(a, b), diem={g: (a[g]['b']['diem']['p21']['ap'], b[g]['b']['diem']['p21']['ap']) for g in G.GROUPS},
                             tp={(g0, how): G.contrast(a, b, 'cb', g0, how) for g0 in ('tc', 'tc5') for how in G.HOWS}))
        fam = _family([r['tp'][('tc', 'b')] for r in recs])
        sens = {s: _family([r['tp'][s] for r in recs]) for s in SENS}
        res[code] = dict(dieu_kien=A_TEXT[code], phep_tru='ArrE - RAD-DINO cong khai', ho=fam, do_nhay={f'{g}|{h}': v for (g, h), v in sens.items()},
                         phep_so=[dict(dau=r['dau'], diem=r['diem'], nhom=r['nhom']) for r in recs])
        _print_family(code, f'ArrE − RAD-DINO cong khai | {A_TEXT[code]} | a = ArrE, b = RAD-DINO', recs, fam, sens, lambda r: CL.TITLES[r['dau']], log, rows)
    a3, a0 = FC.PAIR
    for code, src in B_SRC:
        recs = []
        for p in FC.PROBES:
            for f in FC.FRACTIONS:
                a, b = ob[(src, a3, p, f)], ob[(src, a0, p, f)]
                recs.append(dict(dau=p, ti_le=f, nhom=_within(a, b), diem={g: (a[g]['b']['diem']['p21']['ap'], b[g]['b']['diem']['p21']['ap']) for g in G.GROUPS},
                                 tp={(g0, how): G.contrast(a, b, 'cb', g0, how) for g0 in ('tc', 'tc5') for how in G.HOWS}))
        fam = _family([r['tp'][('tc', 'b')] for r in recs])
        sens = {s: _family([r['tp'][s] for r in recs]) for s in SENS}
        res[code] = dict(dieu_kien=f'it nhan {src}, TB token patch', phep_tru='(3) - (0)', ho=fam, do_nhay={f'{g}|{h}': v for (g, h), v in sens.items()},
                         phep_so=[dict(dau=r['dau'], ti_le=r['ti_le'], diem=r['diem'], nhom=r['nhom']) for r in recs])
        _print_family(code, f'(3) − (0) it nhan {src} (TB token patch; o = TB cac lan rut nhan) | a = (3), b = (0)', recs, fam, sens,
                      lambda r: f"{FC.PROBE_TEXT[r['dau']]} {FC.FRACTION_TEXT[r['ti_le']]}", log, rows)
    log('\n=== B3 · (3) − (0) TB 2 seed (s42 + s43, cung lan rut) | CI95 DANH NGHIA, MO TA | cach B ===')
    log(f"    {'o':<16}{'cuc bo: hieu [CI95] (s42 / s43)':<40}{'toan cuc: hieu [CI95] (s42 / s43)':<40}{'TUONG PHAN cb − tc: hieu [CI95] (s42 / s43) -> doc danh nghia'}")
    b3 = []
    for p in FC.PROBES:
        for f in FC.FRACTIONS:
            pick = lambda src, g: (ob[(src, a3, p, f)][g]['b'], ob[(src, a0, p, f)][g]['b'])
            w = {g: G.mean_over_seeds([pick(s, g) for _, s in B_SRC]) for g in G.GROUPS}
            tp = {g0: G.mean_contrast_over_seeds([pick(s, 'cb') + pick(s, g0) for _, s in B_SRC]) for g0 in ('tc', 'tc5')}
            lab = f'{FC.PROBE_TEXT[p]} {FC.FRACTION_TEXT[f]}'
            fmt = lambda x: f"{U.s3(x['d'])} {U.ci(x['ci'])} ({U.s3(x['tung_seed'][0])} / {U.s3(x['tung_seed'][1])})"
            log(f"    {lab:<16}{fmt(w['cb']):<40}{fmt(w['tc']):<40}{fmt(tp['tc'])} -> {G.rule(tp['tc']['d'], *tp['tc']['ci'])}"
                f" | do nhay cb − tc5 {U.s3(tp['tc5']['d'])} {U.ci(tp['tc5']['ci'])}")
            b3.append(dict(dau=p, ti_le=f, nhom={g: {k: v for k, v in w[g].items() if k != 'rut'} for g in G.GROUPS},
                           tuong_phan={g0: dict({k: v for k, v in tp[g0].items() if k != 'rut'}, doc_danh_nghia=G.rule(tp[g0]['d'], *tp[g0]['ci'])) for g0 in tp}))
            rows.append(dict(ho='B3', o=lab, phep='tuong phan cb - tc (TB 2 seed, danh nghia)', nhom='cb-tc', cach='b', hieu=tp['tc']['d'],
                             ci_danh_nghia_thap=tp['tc']['ci'][0], ci_danh_nghia_cao=tp['tc']['ci'][1], hieu_s42=tp['tc']['tung_seed'][0],
                             hieu_s43=tp['tc']['tung_seed'][1], doc=G.rule(tp['tc']['d'], *tp['tc']['ci'])))
    labs = [G.rule(x['tuong_phan']['tc']['d'], *x['tuong_phan']['tc']['ci']) for x in b3]
    log('    B3 doc danh nghia (MO TA): ' + ', '.join(f'{v} {labs.count(v)}' for v in G.VERDICTS) + f' / {len(labs)}')
    res['B3'] = dict(dieu_kien='TB 2 seed (s42 + s43)', phep_tru='(3) - (0)', phep_so=b3)
    log('\nTOM TAT DOC CHINH (khoang dong thoi trong ho, cach B): ' + ' | '.join(f"{c} {_count(res[c]['ho'])}" for c in ('A1', 'A2', 'B1', 'B2')))
    ctx.update(ket_qua=res, hang_csv=rows)
    return res


def labels(ctx, log=print):
    '''C6 (MÔ TẢ). AP từng nhãn (số điểm): A1 ArrE − RAD-DINO (TB 5 hạt) từng đầu; B3 (3) − (0) TB 2 seed từng ô. Không CI; nhãn < 10 ca dương: dấu *.'''
    from vindr_bench.evaluation import collect as CL
    FC, _, _ = NI._cfg()
    la, lb, ten, pos = ctx['lop_a'], ctx['lop_b'], ctx['ten'], ctx['so_duong']
    grp = {j: g for g in G.MAIN for j in ctx['a_g'][g]}
    order = [j for g in G.MAIN for j in ctx['a_g'][g]]
    out = []
    a3, a0 = FC.PAIR
    cells_b = [(p, f) for p in FC.PROBES for f in FC.FRACTIONS]
    log('cach doc: so diem AP bac thang tung nhan, KHONG CI (nhan hiem nhieu); * = < 10 ca duong test; nhom = cach chia cua bo du lieu')
    log(f"\n{'nhan':<20}{'nhom':<6}{'ca +':>6}{'ArrE TB 4 dau':>14}" + ''.join(f"{'A1 ' + CL.TITLES[h]:>16}" for h in CL.HEADS)
        + ''.join(f"{'B3 ' + FC.PROBE_TEXT[p] + ' ' + FC.FRACTION_TEXT[f]:>18}" for p, f in cells_b))
    for j in order:
        da = [la[('v2', 'b', h)][j] - la[('v2', 'raddino', h)][j] for h in CL.HEADS]
        ar = float(np.mean([la[('v2', 'b', h)][j] for h in CL.HEADS]))
        db = [float(np.mean([lb[(s, a3, p, f)][j] - lb[(s, a0, p, f)][j] for _, s in B_SRC])) for p, f in cells_b]
        star = '*' if pos[j] < 10 else ' '
        log(f"{ten[j][:19] + star:<20}{grp[j]:<6}{pos[j]:>6}{U.f3(ar):>14}" + ''.join(f'{U.s3(x):>16}' for x in da) + ''.join(f'{U.s3(x):>18}' for x in db))
        out.append(dict(nhan=ten[j], nhom=grp[j], so_ca_duong_test=pos[j], ArrE_v2_TB4dau=ar, **{f'A1_{h}': x for h, x in zip(CL.HEADS, da)},
                        **{f'B3_{p}_{f:g}': x for (p, f), x in zip(cells_b, db)}))
    ctx['lop_bang'] = out
    return out


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in ('rut', 'm21', 'm7')}
    if isinstance(o, (list, tuple)):
        return [_strip(v) for v in o]
    return o


def sync(ctx, log=print):
    '''C7. JSON + CSV -> dong_bo().'''
    d, t = ctx['drive'], ctx['t']
    names = []
    key = lambda k: '|'.join(str(x) for x in k)
    obj = U.jsonable(dict(run=C.RUN_TAGS['nhom'], t=t, goi=ctx['goi'], ke_hoach='docs/PLAN_94D_NHOM_NHAN_VINDR.md', cach_doc=READING,
                          nhom=dict(nhan=[dict(ten=n, nhom=g, so_ca_duong_test=k) for n, _, g, k in G.LABELS], mo_ta=G.GROUP_TEXT, cach=G.HOW_TEXT),
                          bootstrap=dict(n=C.N_BOOT, hat=C.BOOT_SEED, hat_nua=C.HALF_SEED), cong=ctx.get('cong'), ten_cot=ctx['ten'], so_duong=ctx['so_duong'],
                          o_a={key(k): _strip(v) for k, v in ctx['o_a'].items()}, o_b={key(k): _strip(v) for k, v in ctx['o_b'].items()},
                          ap_tung_nhan_a={key(k): v for k, v in ctx['lop_a'].items()}, ap_tung_nhan_b={key(k): v for k, v in ctx['lop_b'].items()},
                          ket_qua=_strip(ctx.get('ket_qua')), bang_nhan=ctx.get('lop_bang')))
    names.append(f'vindr28_nhom_nhan_{t}.json')
    d['ghi'](names[-1], lambda q: d['ghi_json'](q, obj))
    for tag, rows in (('hieu', ctx.get('hang_csv') or []), ('nhan', ctx.get('lop_bang') or [])):
        n = f'vindr28_nhom_nhan_{tag}_{t}.csv'
        if U.write_csv(d, n, rows):
            names.append(n)
    du = d['dong_bo']()
    co = set(names) <= set(d['ten_tren_drive']())
    log(f"C7: da ghi {len(names)} tep | dong_bo {'DU' if du else 'CHUA DU'} | tren Drive: {'CO du' if co else 'THIEU'}" + ('' if du and co else ' | KHONG tat runtime; chay lai C7'))
    return dict(dong_bo=du, du_tep=co, tep=names)
