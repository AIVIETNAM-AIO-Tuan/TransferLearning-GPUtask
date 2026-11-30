# -*- coding: utf-8 -*-
"""Ô của notebook `94e_vindr28_ci_p` (Colab CPU; docs/PLAN_94_VINDR_28_NHAN.md §9; Tuấn duyệt 30/11): CI95 TỪNG Ô của Bảng benchmark (hai nhóm cột VinDr,
28 nhãn) + p-value của các họ ArrE − X. Không học lại, không tính lại bootstrap: C3 / C4 là ĐÚNG hàm của 94a (bench.collect / bench.score) — cùng dự đoán,
cùng dãy rút, nạp bộ nhớ đệm 28 nhãn của 94a.

    C2 setup     khối Drive + phiên bản hai gói + cách đọc (in ra)
    C3, C4       bench.collect, bench.score (cổng so với 89t vẫn chạy)
    C5 cells     CI95 danh nghĩa của AP28 (cách B) + AUROC28 từng ô, Ver2 kho đệm vuông không cân bằng (TB 5 hạt) + Ver1 (một lượt): 10 hàng x 4 đầu; SD giữa
                 các hạt đầu đọc. CỔNG: CI = phân vị 2,5 / 97,5 của TB các hạt theo từng lần rút
    C6 pvalues   họ 32 phép ArrE − X + họ riêng ArrE − ASG, ba điều kiện (0.4.1: thêm Ver2 cân bằng histogram), ba đại lượng: p danh nghĩa (+ cột p hiệu
                 chỉnh báo kèm); 0.4.1: + p của (c) ArrE − X trên kho cắt giữa (hai họ hình học). CỔNG: khoảng đồng thời / hiệu + CI danh nghĩa tính lại từ
                 đúng các hiệu = 94a C6 (summary.compare của 89t), lệch <= TOL_P
    C7 sync      JSON + 2 CSV -> dong_bo()

Phần 2 (0.4.1; PLAN_94 §9b — Tuấn 30/11 "vậy sửa lại 94e đi, tôi chưa chạy 94e"): cột VinDr của Bảng III (ablation ít nhãn, dữ liệu 94b f32).
    C8 setup_bang3   khối Drive (cùng thư mục 94e) + phiên bản ba gói (thêm frozen_probe như 94b)
    C9, C10          it_nhan.load, it_nhan.score — ĐÚNG hàm của 94b (nạp bộ nhớ đệm 28 nhãn của 94b; cổng so với JSON 92 vẫn chạy)
    C11 bang3        (a) 6 hàng x {k-NN, logistic} x {1, 10, 100 %}: số điểm + CI95 (TB 2 seed theo TỪNG lần rút) của AP28-B + AUROC28; (b) 5 hiệu, mỗi hiệu
                     một họ 6 ô: CI danh nghĩa + p danh nghĩa, khoảng đồng thời max-T + p hiệu chỉnh; họ từng seed (báo kèm). CỔNG: mã hàng; CI ô một seed =
                     ci21; số điểm = bảng C5 của 94b; hiệu TB 2 seed = it_nhan._mean_diff; họ một seed / từng seed = frozen_probe.scoring.family_pair
    C12 sync_bang3   JSON + 2 CSV -> dong_bo()

Chỉ in SỐ TỔNG HỢP."""
import os
import time

import numpy as np

from .. import __version__
from .. import config as C
from .. import pvalue as PV
from . import bench as NB
from . import common as U

FAMS = (('v2', 'kcb'), ('v1', 'kcb'))            # hai nhóm cột VinDr của Bảng benchmark: giao thức của ta (TB 5 hạt) / mã CheXFound (một lượt)
HO = (('ho_tham_chieu', 'HO 32 PHEP ArrE − X'), ('ho_them', 'HO RIENG ArrE − ASG'))
CELL_STATS = ('ap_b', 'auroc')                   # ô của bảng: AP28 cách B + AUROC28
TOL_P = 1e-12                                    # cổng C6: khoảng đồng thời dựng lại so với summary.compare (cùng hiệu, cùng hàm)
READING = ('PLAN_94 9 (Tuan duyet 30/11): CI95 tung o = phan vi 2,5 / 97,5 cua 2.000 lan rut theo anh (TB cac hat dau doc theo tung lan rut); p = kiem dinh '
           'bootstrap hai phia cua hieu ghep cap. Dau * trong bai = p < 0,05 (Tuan 30/11: "dung p"), trung "CI95 danh nghia khong chua 0" (co the lech o sat '
           'nguong do noi suy phan vi). Cot p_hc chi bao kem, bai khong dung. PHAN TICH SAU voi test VinDr.')


def setup(ns, log=print):
    '''C2. -> CTX (ghi vào thư mục riêng của 94e; đọc dự đoán 89 + bộ nhớ đệm của 89t và 94a).'''
    import vindr_bench
    import vindr28
    d = U.drive_api(ns, C.RUN_TAGS['ci'])
    assert vindr_bench.__version__ == NB.VINDR_BENCH_VERSION, f'vindr_bench {vindr_bench.__version__} != {NB.VINDR_BENCH_VERSION} (ban cua 89t) -> DUNG'
    goi = dict(vindr28=dict(phien_ban=__version__, sha=getattr(vindr28, 'V28_SHA', None)),
               vindr_bench=dict(phien_ban=vindr_bench.__version__, sha=getattr(vindr_bench, 'GOI_SHA', None)))
    log(f"94e | vindr28 {__version__} @ {(goi['vindr28']['sha'] or '?')[:12]} + vindr_bench {goi['vindr_bench']['phien_ban']} @ "
        f"{(goi['vindr_bench']['sha'] or '?')[:12]} | numpy {np.__version__} | {os.cpu_count()} CPU")
    log(f'dai luong cua o: {C.STAT_SHORT["ap_b"]} = {C.STAT_TEXT["ap_b"]} | {C.STAT_SHORT["auroc"]} = {C.STAT_TEXT["auroc"]}; bootstrap {C.N_BOOT} lan theo anh, '
        f'hat {C.BOOT_SEED} (= 89t / 94a)')
    log(READING)
    return dict(drive=d, goi=goi, t=time.strftime('%Y%m%d_%H%M%S'))


def _b(v):
    return f'[{v[0]:.3f}, {v[1]:.3f}]'


def cells(ctx, log=print):
    '''C5. -> list dòng (một dòng mỗi ô: cấu hình, encoder, đầu) với số điểm + CI95 + SD giữa hạt của AP28 cách B và AUROC28.'''
    S89 = NB._S89()
    from vindr_bench.encoders import ALL_ROWS
    from vindr_bench.evaluation import collect as CL
    o = {s: ctx['o28'][s] for s in CELL_STATS}
    rows, lech = [], 0.0
    log('cach doc: so diem [CI95 danh nghia]; SD = do lech chuan giua cac hat dau doc (Ver1 mot luot -> khong co). Dung cho hai nhom cot VinDr cua Bang benchmark.')
    for fam in FAMS:
        encs = [e for e in ALL_ROWS if any((fam[0], fam[1], e, h, 'luat') in o['ap_b'] for h in S89.HEADS)]
        if not encs:
            log(f'\n=== {S89.FAM_TEXT[fam]} === CHUA CO KET QUA')
            continue
        log(f'\n=== {S89.FAM_TEXT[fam]} ===')
        for h in S89.HEADS:
            log(f"--- {CL.TITLES[h]} --- {'hang (anh, vector)':<34}{'AP28 [CI95]':<24}{'SD hat':>8}   {'AUROC28 [CI95]':<24}{'SD hat':>8}  so hat")
            for e in encs:
                k = (fam[0], fam[1], e, h, 'luat')
                if k not in o['ap_b']:
                    continue
                rec = dict(phien_ban=fam[0], kho=fam[1], dieu_kien=S89.FAM_SHORT[fam], encoder=e, hang=S89._row(e), dau=h, so_hat=o['ap_b'][k]['so_hat'])
                line = f"    {'':<11}{S89._row(e):<34}"
                for s in CELL_STATS:
                    c = o[s][k]
                    m = np.asarray(c['m21'], dtype=np.float64)
                    ci = U.pct_ci(m)
                    lech = max(lech, abs(ci[0] - c['ci21'][0]), abs(ci[1] - c['ci21'][1]))
                    sd = c['sd']['p21']['ap']
                    name = C.STAT_SHORT[s].replace('-B', '')
                    rec.update({name: c['diem']['p21']['ap'], f'{name}_ci_thap': ci[0], f'{name}_ci_cao': ci[1], f'{name}_sd_giua_hat': sd,
                                f'{name}_lan_rut_bi_loai': int(np.isnan(m).sum())})
                    line += f"{U.f3(c['diem']['p21']['ap']) + ' ' + _b(ci):<24}{('-' if sd is None else f'{sd:.4f}'):>8}   "
                log(line + f"{rec['so_hat']:>5}")
                rows.append(rec)
    assert rows, 'khong co o nao cua hai cau hinh Bang benchmark -> DUNG'
    assert lech <= TOL_P, f'CI tung o tinh lai lech CI cua o (make_cell) {lech:.1e} > {TOL_P:g} -> DUNG'
    n = {S89.FAM_SHORT[f]: sum(1 for r in rows if r['dieu_kien'] == S89.FAM_SHORT[f]) for f in FAMS}
    log(f'\n{len(rows)} o {n} | CONG: CI tinh lai tu cac lan rut = CI cua o (lech lon nhat {lech:.1e}) -> DAT')
    ctx['o_ci'] = rows
    return rows


def pvalues(ctx, log=print):
    '''C6. -> {đại lượng: {họ: {cấu hình: pvalue.family}}} + dòng CSV.'''
    S89 = NB._S89()
    from vindr_bench.encoders import SPECS
    from vindr_bench.evaluation import collect as CL
    out, rows, lech_ci, lech_p = {s: {h: {} for h, _ in HO} for s in C.STATS}, [], 0.0, 0
    cap, res = {}, {}
    for stat in C.STATS:
        c = dict(ctx, o=ctx['o28'][stat])
        for k in ('so_sanh', 'cap'):
            c.pop(k, None)
        res[stat] = S89.compare(c, log=U.quiet)          # dựng lại ĐÚNG các hiệu ghép cặp của 94a C6 (c['cap'][họ][(đầu, a, b)] giữ cả các lần rút)
        cap[stat] = c['cap']
    log(READING)
    for fam in S89.RULE_FAMS:                          # 0.4.1: cả ba điều kiện có họ ArrE − X (bài viết số đếm của cả Ver2 cân bằng histogram)
        fs = S89.FAM_SHORT[fam]
        for ho, title in HO:
            if fs not in res['ap_b'][ho]:
                continue
            fam_out = {}
            for stat in C.STATS:
                rec0 = res[stat][ho][fs]
                ref = rec0['tham_chieu']
                diffs = [cap[stat][fam][(r['dau'], ref, r['doi_chung'])] for r in rec0['phep_so']]
                F = PV.family(diffs)
                for r, x in zip(rec0['phep_so'], F['phep_so']):
                    lech_ci = max(lech_ci, abs(x['ci_dong_thoi'][0] - r['ci_dong_thoi'][0]), abs(x['ci_dong_thoi'][1] - r['ci_dong_thoi'][1]), abs(x['d'] - r['d']))
                    x.update(dau=r['dau'], doi_chung=r['doi_chung'])
                lech_p += F['lech_p_khoang']
                fam_out[stat] = F
                out[stat][ho][fs] = F
            log(f"\n=== {title} | {S89.FAM_TEXT[fam]} ===")
            log('    q (max-T 95 %): ' + ' | '.join(f"{C.STAT_SHORT[s]} {fam_out[s]['q']:.2f}" for s in C.STATS))
            log(f"    {'dau':<11}{'X':<14}" + ''.join(f"{C.STAT_SHORT[s] + ': hieu [CI95] p / p_hc':<54}" for s in CELL_STATS))
            for i, x0 in enumerate(fam_out['ap_b']['phep_so']):
                line = f"    {CL.TITLES[x0['dau']]:<11}{SPECS[x0['doi_chung']].title[:13]:<14}"
                for s in CELL_STATS:
                    x = fam_out[s]['phep_so'][i]
                    txt = f"{U.s3(x['d'])} {U.ci(x['ci'])} p {x['p']:.4f} / {x['p_hc']:.4f}" + ('*' if x['p'] < PV.ALPHA else ' ')
                    line += f'{txt:<54}'
                log(line)
            for s in C.STATS:
                ps = fam_out[s]['phep_so']
                log(f"    {C.STAT_SHORT[s]:<8}: p_hc < 0,05 o {sum(x['p_hc'] < PV.ALPHA for x in ps)} / {len(ps)} | khoang dong thoi khong chua 0 o "
                    f"{sum(x['khoang_loai_0'] for x in ps)} / {len(ps)} | hai cach doc lech nhau o {fam_out[s]['lech_p_khoang']} phep | p danh nghia < 0,05 o "
                    f"{sum(x['p'] < PV.ALPHA for x in ps)} / {len(ps)}")
                rows += [dict(ho=ho, dieu_kien=fs, dai_luong=C.STAT_SHORT[s], dau=x['dau'], phep_tru=f"ArrE - {x['doi_chung']}", hieu=x['d'],
                              ci_danh_nghia_thap=x['ci'][0], ci_danh_nghia_cao=x['ci'][1], ci_dong_thoi_thap=x['ci_dong_thoi'][0],
                              ci_dong_thoi_cao=x['ci_dong_thoi'][1], p_danh_nghia=x['p'], p_hieu_chinh_max_t=x['p_hc'], sao=bool(x['p'] < PV.ALPHA)) for x in ps]
    # 0.4.1: (c) ArrE − X trên kho CẮT GIỮA (hai họ hình học của 89t; bài viết số đếm của họ mở rộng) — p từng phép, đúng hiệu của 94a C6
    from vindr_bench.protocols import geometry as GEO
    lech_geo, n_geo = 0.0, 0
    for name in GEO.FAMILIES:
        for stat in C.STATS:
            hh = res[stat].get('hinh_hoc', {}).get(name)
            recs = [p for p in (hh or {}).get('phep_so', []) if p['dang'] == 'c']
            if not recs:
                continue
            got = []
            for p0 in recs:
                x = cap[stat][S89.GEO_FAM][(p0['dau'], S89.REFERENCE, p0['encoder'])]
                lech_geo = max(lech_geo, abs(x['d'] - p0['d']), abs(x['ci'][0] - p0['ci_danh_nghia'][0]), abs(x['ci'][1] - p0['ci_danh_nghia'][1]))
                got.append(dict(dau=p0['dau'], doi_chung=p0['encoder'], d=float(x['d']), ci=[float(v) for v in x['ci']], p=PV.p_percentile(x['rut'])))
                n_geo += 1
            out[stat].setdefault('hinh_hoc_c', {})[name] = got
            rows += [dict(ho=f'hinh_hoc_c_{name}', dieu_kien=S89.FAM_SHORT[S89.GEO_FAM], dai_luong=C.STAT_SHORT[stat], dau=g['dau'], phep_tru=f"ArrE - {g['doi_chung']}",
                          hieu=g['d'], ci_danh_nghia_thap=g['ci'][0], ci_danh_nghia_cao=g['ci'][1], p_danh_nghia=g['p'], sao=bool(g['p'] < PV.ALPHA)) for g in got]
        if 'hinh_hoc_c' in out['ap_b'] and name in out['ap_b']['hinh_hoc_c']:
            log(f"\n=== (c) ArrE − X tren kho CAT GIUA | {GEO.FAMILIES[name]['title'][:70]} ===")
            for s in CELL_STATS:
                gs = out[s]['hinh_hoc_c'][name]
                log(f"    {C.STAT_SHORT[s]:<8}: p < 0,05 va hieu > 0 o {sum(g['p'] < PV.ALPHA and g['d'] > 0 for g in gs)} / {len(gs)}, hieu < 0 o "
                    f"{sum(g['p'] < PV.ALPHA and g['d'] < 0 for g in gs)} / {len(gs)}")
            for g in out['ap_b']['hinh_hoc_c'][name]:
                log(f"    {CL.TITLES[g['dau']]:<11}{SPECS[g['doi_chung']].title[:13]:<14}{U.s3(g['d'])} {U.ci(g['ci'])} p {g['p']:.4f}" + ('*' if g['p'] < PV.ALPHA else ' '))
    assert rows, 'khong dung duoc ho phep so nao -> DUNG'
    assert lech_ci <= TOL_P, f'khoang dong thoi dung lai lech 94a C6 {lech_ci:.1e} > {TOL_P:g} -> DUNG, gui Claude dong nay'
    assert lech_geo <= TOL_P, f'hieu (c) kho cat giua dung lai lech 94a C6 {lech_geo:.1e} > {TOL_P:g} -> DUNG, gui Claude dong nay'
    log(f'\nCONG: hieu + khoang dong thoi dung lai = summary.compare cua 89t tren o 28 nhan (lech lon nhat {lech_ci:.1e}); (c) kho cat giua: hieu + CI danh '
        f'nghia = 94a C6 ({n_geo} phep, lech {lech_geo:.1e}); nguong {TOL_P:g} -> DAT | so phep ma "p_hc < 0,05" lech "khoang dong thoi khong chua 0": {lech_p}')
    ctx['p28'] = out
    ctx['p_csv'] = rows
    ctx['cong_p'] = dict(lech_khoang=lech_ci, lech_p_khoang=lech_p, lech_cat_giua=lech_geo, so_phep_cat_giua=n_geo)
    return out


def sync(ctx, log=print):
    '''C7. JSON + CSV -> dong_bo().'''
    d, t = ctx['drive'], ctx['t']
    names = []
    obj = U.jsonable(dict(run=C.RUN_TAGS['ci'], t=t, goi=ctx['goi'], ke_hoach='docs/PLAN_94_VINDR_28_NHAN.md 9', cach_doc=READING,
                          bootstrap=dict(n=C.N_BOOT, hat=C.BOOT_SEED), cong_89t=ctx.get('cong89'), cong_p=ctx.get('cong_p'), o=ctx.get('o_ci'), p=ctx.get('p28')))
    names.append(f'vindr28_ci_p_{t}.json')
    d['ghi'](names[-1], lambda q: d['ghi_json'](q, obj))
    for tag, rows in (('o', ctx.get('o_ci') or []), ('p', ctx.get('p_csv') or [])):
        n = f'vindr28_ci_p_{tag}_{t}.csv'
        if U.write_csv(d, n, rows):
            names.append(n)
    du = d['dong_bo']()
    co = set(names) <= set(d['ten_tren_drive']())
    log(f"C7: da ghi {len(names)} tep | dong_bo {'DU' if du else 'CHUA DU'} | tren Drive: {'CO du' if co else 'THIEU'}" + ('' if du and co else ' | KHONG tat runtime; chay lai C7'))
    return dict(dong_bo=du, du_tep=co, tep=names)


# ======================= Phần 2 (0.4.1, PLAN_94 §9b): cột VinDr của Bảng III — ablation ít nhãn (dữ liệu 94b f32) =======================
# (hàng của 92, mã frozen_probe CODE — CỔNG, tên trong bài) theo thứ tự phần (a) của Bảng III. Hàng "(1)" của bài = (1b) của 92 (luồng vùng sau encoder 1 lớp).
B3_ROWS = (('raddino', 'RAD-DINO', 'RAD-DINO (cong khai)'), ('vt_khong_luong', '(0)', '(0)'), ('vt_sau1', '(1b)', '(1)'), ('vt_mot_chieu', '(2)', '(2)'),
           ('vt_b4v2', '(3)', '(3)'), ('b', 'ArrE', 'ArrE'))
# phần (b) của Bảng III, cột VinDr (ArrE − (3) không dùng ở VinDr: lẫn epoch). Seed = các seed có ở CẢ HAI hàng: hai seed -> TB 2 seed; một -> s42.
B3_DIFFS = (('(3) - (0)', 'vt_b4v2', 'vt_khong_luong'), ('(3) - (1)', 'vt_b4v2', 'vt_sau1'), ('(1) - (0)', 'vt_sau1', 'vt_khong_luong'),
            ('(3) - (2)', 'vt_b4v2', 'vt_mot_chieu'), ('(0) - RAD-DINO', 'vt_khong_luong', 'raddino'))
READING_B3 = ('PLAN_94 9b (Tuan 30/11 "vay sua lai 94e di"): o = TB cac lan rut nhan (1 % x10, 10 % x5, 100 % x1) nhu 94b; TB 2 seed = TB s42 + s43 theo TUNG lan '
              'rut (cung day trong so). CI95 = phan vi 2,5 / 97,5 cua 2.000 lan rut theo anh. Moi hieu = mot ho 6 o (k-NN, logistic x 1 / 10 / 100 %): p = kiem '
              'dinh bootstrap hai phia (<-> CI danh nghia). Dau * cua Bang III = p < 0,05 (Tuan 30/11: "dung p"); cot p_hc chi bao kem, bai khong dung. '
              'PHAN TICH SAU voi test VinDr.')


def setup_bang3(ns, log=print):
    '''C8. -> CTX3 (CÙNG thư mục ghi 94e; it_nhan.load / it_nhan.score của 94b chạy nguyên văn trên CTX3).'''
    import frozen_probe
    import vindr_bench
    import vindr28
    from . import it_nhan as NI
    d = U.drive_api(ns, C.RUN_TAGS['ci'])
    assert vindr_bench.__version__ == NI.VINDR_BENCH_VERSION and frozen_probe.__version__ == NI.FROZEN_PROBE_VERSION, (
        f'vindr_bench {vindr_bench.__version__} / frozen_probe {frozen_probe.__version__} KHAC ban ghim cua 94b -> DUNG')
    goi = dict(vindr28=dict(phien_ban=__version__, sha=getattr(vindr28, 'V28_SHA', None)),
               vindr_bench=dict(phien_ban=vindr_bench.__version__, sha=getattr(vindr_bench, 'GOI_SHA', None)),
               frozen_probe=dict(phien_ban=frozen_probe.__version__, sha=getattr(frozen_probe, 'FP_SHA', None)))
    log(f"94e phan 2 (Bang III, VinDr it nhan) | vindr28 {__version__} @ {(goi['vindr28']['sha'] or '?')[:12]} + vindr_bench {vindr_bench.__version__} @ "
        f"{(goi['vindr_bench']['sha'] or '?')[:12]} + frozen_probe {frozen_probe.__version__} @ {(goi['frozen_probe']['sha'] or '?')[:12]} | {os.cpu_count()} CPU")
    log(f'dai luong: {C.STAT_SHORT["ap_b"]} (so cua Bang III) + {C.STAT_SHORT["auroc"]} (bao kem); bootstrap {C.N_BOOT} lan theo anh, hat {C.BOOT_SEED} (= 92 / 94b)')
    log(READING_B3)
    return dict(drive=d, goi=goi, t=time.strftime('%Y%m%d_%H%M%S'), phan='bang3')


def _b3_seeds(o, r43, row, feat, FC):
    '''Các (nguồn, hàng của nguồn) có ĐỦ 6 ô x hai đại lượng: s42 bắt buộc; s43 khi có. Có một phần -> DỪNG (thiếu dự đoán?).'''
    keys = [(p, f) for p in FC.PROBES for f in FC.FRACTIONS]
    out = []
    for n in ('s42', 's43'):
        rr = row if n == 's42' else r43.get(row)
        if rr is None or n not in o:
            continue
        have = [(rr, feat, p, f) in o[n][s] for s in CELL_STATS for p, f in keys]
        assert all(have) or not any(have), f'{row} @ {n}: chi co {sum(have)} / {len(have)} o -> thieu du doan? DUNG'
        if all(have):
            out.append((n, rr))
    assert out and out[0][0] == 's42', f'{row}: khong co o s42 -> DUNG'
    return out


def _b3_tb(cs):
    '''Ô TB của các seed (cùng dãy rút bootstrap) — đủ trường cho compare.diff + CI; một seed -> chính ô đó.'''
    if len(cs) == 1:
        return cs[0]
    return dict(so_hat=[c['so_hat'] for c in cs], diem={'p21': {'ap': float(np.mean([c['diem']['p21']['ap'] for c in cs]))}},
                m21=np.mean([np.asarray(c['m21'], dtype=np.float64) for c in cs], 0), nua=[float(np.mean([c['nua'][h] for c in cs])) for h in (0, 1)],
                tb_seed=len(cs))


def _b3_seed_text(seeds):
    return 'TB 2 seed' if len(seeds) == 2 else seeds[0][0]


def _excl0(v):
    return bool(v[0] > 0 or v[1] < 0)


def bang3(ctx, log=print):
    '''C11. -> dict(o = dòng phần (a), hieu = dòng phần (b), cong). Cần CTX3 sau it_nhan.load + it_nhan.score.'''
    from frozen_probe import scoring as SC
    from vindr_bench.evaluation import compare as CP
    from . import it_nhan as NI
    FC, _, CS = NI._cfg()
    o, feat = ctx['o28'], FC.PRIMARY_FEATURE
    r43 = {CS.BASE[r]: r for r in NI._rows()['s43']}
    codes = [NI.code(r) for r, _, _ in B3_ROWS]
    assert codes == [c for _, c, _ in B3_ROWS], f'ma hang {codes} KHAC {[c for _, c, _ in B3_ROWS]} (config frozen_probe doi?) -> DUNG'
    tab = {(r['hang'], r['seed'], r['dau_doc'], r['ti_le_nhan']): r for r in NI.tables(ctx, log=U.quiet) if r['bang'] == '3a'}
    seeds = {r: _b3_seeds(o, r43, r, feat, FC) for r, _, _ in B3_ROWS}
    name_of = {r: n for r, _, n in B3_ROWS}
    lech_ci, lech_bang, rows_a = 0.0, 0.0, []
    cols = [(p, f) for p in FC.PROBES for f in FC.FRACTIONS]
    head = ''.join(f'{FC.PROBE_TEXT[p] + " " + FC.FRACTION_TEXT[f]:>23}' for p, f in cols)
    log(READING_B3)
    for s in CELL_STATS:
        log(f"\n=== (a) Bang III, cot VinDr — {C.STAT_SHORT[s]}: so diem [CI95] ===\n{'hang':<22}{'seed':<11}{head}")
        for r, code, nm in B3_ROWS:
            sd = seeds[r]
            line = f'{nm[:21]:<22}{_b3_seed_text(sd):<11}'
            for p, f in cols:
                cs = [o[n][s][(rr, feat, p, f)] for n, rr in sd]
                for c in cs:
                    ci1 = U.pct_ci(c['m21'])
                    lech_ci = max(lech_ci, abs(ci1[0] - c['ci21'][0]), abs(ci1[1] - c['ci21'][1]))
                tb = _b3_tb(cs)
                pt, ci = tb['diem']['p21']['ap'], U.pct_ci(tb['m21'])
                ref = tab[(r, 'TB 2' if len(sd) == 2 else 's42', p, f)]['AP28' if s == 'ap_b' else 'AUROC28']
                lech_bang = max(lech_bang, abs(pt - ref))
                rec = dict(dai_luong=C.STAT_SHORT[s], hang=nm, ma_92=code, hang_92=r, seed=_b3_seed_text(sd), dau_doc=p, ti_le_nhan=f, diem=pt, ci_thap=ci[0],
                           ci_cao=ci[1], so_lan_rut_nhan=[c['so_hat'] for c in cs])
                for (n, _), c in zip(sd, cs):
                    ci1 = U.pct_ci(c['m21'])
                    rec.update({f'diem_{n}': c['diem']['p21']['ap'], f'ci_thap_{n}': ci1[0], f'ci_cao_{n}': ci1[1]})
                rows_a.append(rec)
                line += f'{U.f3(pt) + " " + _b(ci):>23}'
            log(line)
    assert lech_ci <= TOL_P, f'CI o mot seed tinh lai lech ci21 {lech_ci:.1e} -> DUNG'
    assert lech_bang <= TOL_P, f'so diem (a) lech bang C5 cua 94b {lech_bang:.1e} -> DUNG'

    rows_b, ho, order_b, lech_tb, lech_ho, lech_nom, lech_dt = [], {}, [], 0.0, 0.0, 0, 0

    def fam(cells_a, cells_b):
        return PV.family([CP.diff(cells_a[i], cells_b[i]) for i in range(len(FC.FAMILY))])

    def check_pair(F, src, a, b, s):
        ref = SC.family_pair(o[src][s], a, b)
        assert ref['day_du'] and len(ref['phep_so']) == len(F['phep_so']), f'{src} {a} - {b}: ho family_pair khong du -> DUNG'
        return max(max(abs(x['d'] - y['d']['ap']), abs(x['ci_dong_thoi'][0] - y['ci_dong_thoi'][0]), abs(x['ci_dong_thoi'][1] - y['ci_dong_thoi'][1]))
                   for x, y in zip(F['phep_so'], ref['phep_so']))

    for name, a, b in B3_DIFFS:
        sa, sb = dict(seeds[a]), dict(seeds[b])
        common = [n for n, _ in seeds[a] if n in sb]
        tag = 'TB 2 seed' if len(common) == 2 else common[0]
        for s in CELL_STATS:
            ca = [_b3_tb([o[n][s][(sa[n], feat, p, f)] for n in common]) for p, f in FC.FAMILY]
            cb = [_b3_tb([o[n][s][(sb[n], feat, p, f)] for n in common]) for p, f in FC.FAMILY]
            F = fam(ca, cb)
            if len(common) == 2:
                for (p, f), x in zip(FC.FAMILY, F['phep_so']):
                    md = NI._mean_diff([(o[n][s][(sa[n], feat, p, f)], o[n][s][(sb[n], feat, p, f)]) for n in common])
                    lech_tb = max(lech_tb, abs(x['d'] - md['d']), abs(x['ci'][0] - md['ci'][0]), abs(x['ci'][1] - md['ci'][1]))
            else:
                lech_ho = max(lech_ho, check_pair(F, common[0], sa[common[0]], sb[common[0]], s))
            fams = [(tag, F, False)]
            if len(common) == 2:                                        # họ từng seed (báo kèm) + cổng family_pair
                for n in common:
                    Fn = fam([o[n][s][(sa[n], feat, p, f)] for p, f in FC.FAMILY], [o[n][s][(sb[n], feat, p, f)] for p, f in FC.FAMILY])
                    lech_ho = max(lech_ho, check_pair(Fn, n, sa[n], sb[n], s))
                    fams.append((n, Fn, True))
            for sd, Fx, kem in fams:
                ho[(name, sd, s)] = Fx
                order_b.append((name, sd, s, kem))
                nn = sum((x['p'] < PV.ALPHA) != _excl0(x['ci']) for x in Fx['phep_so'])
                lech_nom += nn
                lech_dt += Fx['lech_p_khoang']
                for (p, f), x in zip(FC.FAMILY, Fx['phep_so']):
                    rows_b.append(dict(phep_so=name, seed=sd, bao_kem_tung_seed=kem, dai_luong=C.STAT_SHORT[s], dau_doc=p, ti_le_nhan=f, hieu=x['d'],
                                       ci_danh_nghia_thap=x['ci'][0], ci_danh_nghia_cao=x['ci'][1], p_danh_nghia=x['p'], ci_dong_thoi_thap=x['ci_dong_thoi'][0],
                                       ci_dong_thoi_cao=x['ci_dong_thoi'][1], p_hieu_chinh_max_t=x['p_hc'], q=Fx['q']))
    assert lech_tb <= TOL_P, f'hieu TB 2 seed lech it_nhan._mean_diff cua 94b {lech_tb:.1e} -> DUNG'
    assert lech_ho <= TOL_P, f'ho mot seed / tung seed lech frozen_probe.scoring.family_pair cua 94b {lech_ho:.1e} -> DUNG, gui Claude dong nay'
    for s in CELL_STATS:
        log(f"\n=== (b) hieu, cot VinDr — {C.STAT_SHORT[s]}: moi o = hieu [CI danh nghia] p | [khoang dong thoi trong ho 6 o] p_hc ===")
        for name, sd, s2, kem in order_b:
            if s2 != s:
                continue
            Fx = ho[(name, sd, s)]
            log(f"--- {name} | {sd}{' (bao kem)' if kem else ''} | q {Fx['q']:.2f} | p < 0,05: {sum(x['p'] < PV.ALPHA for x in Fx['phep_so'])} / 6, p_hc < 0,05: "
                f"{sum(x['p_hc'] < PV.ALPHA for x in Fx['phep_so'])} / 6")
            for (p, f), x in zip(FC.FAMILY, Fx['phep_so']):
                log(f"    {FC.PROBE_TEXT[p]:<9}{FC.FRACTION_TEXT[f]:>7}  {U.s3(x['d'])} {U.ci(x['ci'])} p {x['p']:.4f} | {U.ci(x['ci_dong_thoi'])} p_hc {x['p_hc']:.4f}")
    cong = dict(lech_ci_o=lech_ci, lech_bang_94b=lech_bang, lech_tb_94b=lech_tb, lech_ho_94b=lech_ho, lech_p_danh_nghia=lech_nom, lech_p_dong_thoi=lech_dt,
                so_seed={name_of[r]: [n for n, _ in v] for r, v in seeds.items()})
    log(f"\nCONG: ma hang = frozen_probe CODE; CI o mot seed = ci21 (lech {lech_ci:.1e}); so diem (a) = bang C5 cua 94b (lech {lech_bang:.1e}); hieu TB 2 seed = "
        f"_mean_diff cua 94b (lech {lech_tb:.1e}); ho mot seed / tung seed = family_pair cua 94b (lech {lech_ho:.1e}); nguong {TOL_P:g} -> DAT | so o ma p < 0,05 "
        f"lech 'CI danh nghia khong chua 0': {lech_nom}; p_hc < 0,05 lech 'khoang dong thoi khong chua 0': {lech_dt}")
    log('seed moi hang: ' + ', '.join(f"{k} {'+'.join(v)}" for k, v in cong['so_seed'].items()))
    ctx.update(b3_o=rows_a, b3_p=rows_b, b3_cong=cong, b3_ho={'|'.join(str(x) for x in k): v for k, v in ho.items()})
    return dict(o=rows_a, hieu=rows_b, cong=cong)


def sync_bang3(ctx, log=print):
    '''C12. JSON + 2 CSV -> dong_bo().'''
    d, t = ctx['drive'], ctx['t']
    names = []
    obj = U.jsonable(dict(run=C.RUN_TAGS['ci'], phan='bang3', t=t, goi=ctx['goi'], ke_hoach='docs/PLAN_94_VINDR_28_NHAN.md 9b', cach_doc=READING_B3,
                          bootstrap=dict(n=C.N_BOOT, hat=C.BOOT_SEED), cong_92={k: v for k, v in (ctx.get('cong92') or {}).items() if k != 'chi_tiet'},
                          cong=ctx.get('b3_cong'), o=ctx.get('b3_o'), hieu=ctx.get('b3_p'), ho=ctx.get('b3_ho')))
    names.append(f'vindr28_ci_p_bang3_{t}.json')
    d['ghi'](names[-1], lambda q: d['ghi_json'](q, obj))
    for tag, rows in (('o', ctx.get('b3_o') or []), ('p', ctx.get('b3_p') or [])):
        n = f'vindr28_ci_p_bang3_{tag}_{t}.csv'
        if U.write_csv(d, n, rows):
            names.append(n)
    du = d['dong_bo']()
    co = set(names) <= set(d['ten_tren_drive']())
    log(f"C12: da ghi {len(names)} tep | dong_bo {'DU' if du else 'CHUA DU'} | tren Drive: {'CO du' if co else 'THIEU'}"
        + ('' if du and co else ' | KHONG tat runtime; chay lai C12'))
    return dict(dong_bo=du, du_tep=co, tep=names)
