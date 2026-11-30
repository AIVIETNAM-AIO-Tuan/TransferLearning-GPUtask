# -*- coding: utf-8 -*-
"""Ô của notebook `94e_vindr28_ci_p` (Colab CPU; docs/PLAN_94_VINDR_28_NHAN.md §9; Tuấn duyệt 30/11): CI95 TỪNG Ô của Bảng benchmark (hai nhóm cột VinDr,
28 nhãn) + p-value của các họ ArrE − X. Không học lại, không tính lại bootstrap: C3 / C4 là ĐÚNG hàm của 94a (bench.collect / bench.score) — cùng dự đoán,
cùng dãy rút, nạp bộ nhớ đệm 28 nhãn của 94a.

    C2 setup     khối Drive + phiên bản hai gói + cách đọc (in ra)
    C3, C4       bench.collect, bench.score (cổng so với 89t vẫn chạy)
    C5 cells     CI95 danh nghĩa của AP28 (cách B) + AUROC28 từng ô, Ver2 kho đệm vuông không cân bằng (TB 5 hạt) + Ver1 (một lượt): 10 hàng x 4 đầu; SD giữa
                 các hạt đầu đọc. CỔNG: CI = phân vị 2,5 / 97,5 của TB các hạt theo từng lần rút
    C6 pvalues   họ 32 phép ArrE − X + họ riêng ArrE − ASG, hai cấu hình, ba đại lượng: p danh nghĩa + p hiệu chỉnh max-T (vindr28.pvalue). CỔNG: khoảng đồng
                 thời tính lại từ đúng các hiệu của họ = khoảng 94a C6 (summary.compare của 89t), lệch <= TOL_P
    C7 sync      JSON + 2 CSV -> dong_bo()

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
           'bootstrap hai phia cua hieu ghep cap; p_hc = hieu chinh cho ca ho theo max-T (cung thong ke voi khoang dong thoi cua 89t / 94a). Dau * trong bai = '
           'p_hc < 0,05, trung "khoang dong thoi 95 % khong chua 0" (co the lech o sat nguong do noi suy phan vi). PHAN TICH SAU voi test VinDr.')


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
    for fam in FAMS:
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
            log(f"    {'dau':<11}{'X':<14}" + ''.join(f"{C.STAT_SHORT[s] + ': hieu [dong thoi] p / p_hc':<54}" for s in CELL_STATS))
            for i, x0 in enumerate(fam_out['ap_b']['phep_so']):
                line = f"    {CL.TITLES[x0['dau']]:<11}{SPECS[x0['doi_chung']].title[:13]:<14}"
                for s in CELL_STATS:
                    x = fam_out[s]['phep_so'][i]
                    txt = f"{U.s3(x['d'])} {U.ci(x['ci_dong_thoi'])} p {x['p']:.4f} / {x['p_hc']:.4f}" + ('*' if x['p_hc'] < PV.ALPHA else ' ')
                    line += f'{txt:<54}'
                log(line)
            for s in C.STATS:
                ps = fam_out[s]['phep_so']
                log(f"    {C.STAT_SHORT[s]:<8}: p_hc < 0,05 o {sum(x['p_hc'] < PV.ALPHA for x in ps)} / {len(ps)} | khoang dong thoi khong chua 0 o "
                    f"{sum(x['khoang_loai_0'] for x in ps)} / {len(ps)} | hai cach doc lech nhau o {fam_out[s]['lech_p_khoang']} phep | p danh nghia < 0,05 o "
                    f"{sum(x['p'] < PV.ALPHA for x in ps)} / {len(ps)}")
                rows += [dict(ho=ho, dieu_kien=fs, dai_luong=C.STAT_SHORT[s], dau=x['dau'], phep_tru=f"ArrE - {x['doi_chung']}", hieu=x['d'],
                              ci_danh_nghia_thap=x['ci'][0], ci_danh_nghia_cao=x['ci'][1], ci_dong_thoi_thap=x['ci_dong_thoi'][0],
                              ci_dong_thoi_cao=x['ci_dong_thoi'][1], p_danh_nghia=x['p'], p_hieu_chinh_max_t=x['p_hc'], sao=bool(x['p_hc'] < PV.ALPHA)) for x in ps]
    assert rows, 'khong dung duoc ho phep so nao -> DUNG'
    assert lech_ci <= TOL_P, f'khoang dong thoi dung lai lech 94a C6 {lech_ci:.1e} > {TOL_P:g} -> DUNG, gui Claude dong nay'
    log(f'\nCONG: hieu + khoang dong thoi dung lai = summary.compare cua 89t tren o 28 nhan (lech lon nhat {lech_ci:.1e}, nguong {TOL_P:g}) -> DAT | so phep ma '
        f'"p_hc < 0,05" lech "khoang dong thoi khong chua 0" (ca ba dai luong): {lech_p}')
    ctx['p28'] = out
    ctx['p_csv'] = rows
    ctx['cong_p'] = dict(lech_khoang=lech_ci, lech_p_khoang=lech_p)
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
