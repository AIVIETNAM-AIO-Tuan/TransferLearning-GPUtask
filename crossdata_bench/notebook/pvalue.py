# -*- coding: utf-8 -*-
"""Ô của notebook `93p_pvalue` (CPU; 0.8.0 — Tuấn 30/11: p-value cho bảng benchmark ngoài, "mấy cái khác cũng cần p value"). Không học lại: C3 / C4 là ĐÚNG
hàm của 93t (summary.collect / summary.score: cùng lượt, cùng dãy rút 2.000 lần theo cụm), nên các họ phép so dựng lại TRÙNG họ của 93t.

    C2 setup     khối Drive chuẩn (RUN_TAG riêng) + thông tin gói + cách đọc
    C3 / C4      summary.collect / summary.score (93t)
    C5 pvalues   mỗi bộ (RSNA, Shenzhen, JSRT, CheXpert), ba họ của 93t — 32 phép ArrE − X, họ riêng ArrE − ASG (4), họ so chéo đầu ArrE Linear-4 − X
                 ML-Decoder / GLoRI (18) — trên AP (số của bảng) và AUROC: p danh nghĩa (hai phía) + p hiệu chỉnh max-T trong họ (cùng thống kê với khoảng
                 đồng thời của 93t); họ so chéo đầu thêm p "không kém" (biên NI_MARGIN; < 0,05 <=> cận dưới đồng thời > −biên). CỔNG: hiệu + khoảng đồng thời
                 của AP dựng lại = BS.family / BS.cross_family của 93t (lệch <= TOL)
    C6 sync      JSON + CSV -> dong_bo()

Chỉ in SỐ TỔNG HỢP."""
import os
import time

import numpy as np

from .. import __version__, config
from ..evaluation import bootstrap as BS
from ..evaluation import pvalue as PV
from ..summary import tables as T
from . import summary as SM

NAMES = SM.NAMES
METRICS_P = ('ap', 'auroc')                  # AP = số của bảng (dấu * trong bài); AUROC = báo kèm
TOL = 1e-12
READING = ('Tuan duyet 30/11: p = kiem dinh bootstrap hai phia cua hieu ghep cap (H0: hieu = 0; nghich dao khoang phan vi); p_hc = hieu chinh cho ca ho theo '
           'max-T (cung thong ke voi khoang dong thoi cua 93t). Dau * trong bai = p_hc < 0,05 (trung "khoang dong thoi 95 % khong chua 0", co the lech o sat '
           'nguong do noi suy phan vi). Ho so cheo dau: p_kk = p "khong kem" (H0: hieu <= -bien), hieu chinh max-T; < 0,05 <=> can duoi dong thoi > -bien. '
           'Shenzhen (dieu khoan tran) + JSRT (ngoai luat): van tinh p; bai khong goi la "mo ta".')


def setup(ns, log=print):
    '''C2. -> CTX (cùng khuôn với summary.setup để C3 / C4 của 93t chạy nguyên văn; RUN_TAG riêng).'''
    missing = [k for k in SM.DRIVE_NAMES if k not in ns]
    assert not missing, f'thieu {missing} cua khoi Drive chuan (chay C0 truoc) -> DUNG'
    drive = {k: ns[k] for k in SM.DRIVE_NAMES}
    assert drive['RUN_TAG'] == config.PVALUE_TAG, f"RUN_TAG {drive['RUN_TAG']!r} != {config.PVALUE_TAG!r} -> DUNG"
    BS._check_margin()
    ctx = dict(drive=drive, t=time.strftime('%Y%m%d_%H%M%S'), goi=SM._packages(), bo={}, hinh={}, p={})
    log(f"93p | goi crossdata_bench {__version__} | " + ', '.join(f"{k} {g['phien_ban']} @ {(g['sha'] or '?')[:12]}" for k, g in ctx['goi'].items())
        + f" | {os.cpu_count()} CPU | bootstrap {config.N_BOOT} lan theo cum, hat {config.BOOT_SEED} (= 93t)")
    log(READING)
    return ctx


def _p_ni(diffs, margin):
    '''p "không kém" hiệu chỉnh max-T: P*(M >= (d_j + margin) / se_j), có +1 — cùng M với khoảng đồng thời.'''
    M, _ = PV.max_stat(diffs)
    d = np.array([x['d'] for x in diffs], dtype=np.float64)
    R = np.stack([np.asarray(x['rut'], dtype=np.float64) for x in diffs])
    se = R[:, np.isfinite(R).all(0)].std(1, ddof=1)
    return [float((np.sum(M >= (dj + margin) / sj) + 1) / (len(M) + 1)) for dj, sj in zip(d, se)]


def _family(cells, pairs, ref_cell, ref_fam, label, cross=False):
    '''pairs = [(đầu của ref, X, đầu của X)] đúng thứ tự họ của 93t. -> ({số đo: PV.family + nhãn}, lệch cổng).'''
    out, lech = {}, 0.0
    for m in METRICS_P:
        diffs = [BS.diff(ref_cell(hr), cells[(x, hx, 'luat')], m) for hr, x, hx in pairs]
        F = PV.family(diffs)
        if cross:
            for r, p in zip(F['phep_so'], _p_ni(diffs, config.NI_MARGIN)):
                r['p_kk'] = p
        for (hr, x, hx), r in zip(pairs, F['phep_so']):
            r.update(dau_ref=hr, doi_chung=x, dau=hx)
        if m == BS.RULE_METRIC:
            assert len(F['phep_so']) == len(ref_fam['phep_so']), f"{label}: so phep dung lai {len(F['phep_so'])} KHAC 93t {len(ref_fam['phep_so'])} -> DUNG"
            for r, r0 in zip(F['phep_so'], ref_fam['phep_so']):
                key0 = (r0['doi_chung'], r0['dau'])
                assert key0 == (r['doi_chung'], r['dau']), f'{label}: thu tu ho dung lai KHAC 93t ({key0} / {(r["doi_chung"], r["dau"])}) -> DUNG'
                lech = max(lech, abs(r['d'] - r0['d']), abs(r['ci_dong_thoi'][0] - r0['ci_dong_thoi'][0]), abs(r['ci_dong_thoi'][1] - r0['ci_dong_thoi'][1]))
        out[m] = F
    return out, lech


def _log_family(name, title, res, log, cross=False):
    _, ht = T.heads()
    log(f"\n=== {config.dataset(name).title}: {title} ===")
    for m in METRICS_P:
        F = res[m]
        ps = F['phep_so']
        extra = f" | p_kk < 0,05 (khong kem, bien {config.NI_MARGIN}) o {sum(r['p_kk'] < PV.ALPHA for r in ps)} / {len(ps)}" if cross else ''
        log(f"    {T.M_SHORT[m]:<6}: q {F['q']:.2f} | p_hc < 0,05 o {sum(r['p_hc'] < PV.ALPHA for r in ps)} / {len(ps)} | khoang dong thoi khong chua 0 o "
            f"{sum(r['khoang_loai_0'] for r in ps)} / {len(ps)} | hai cach doc lech {F['lech_p_khoang']} | p danh nghia < 0,05 o "
            f"{sum(r['p'] < PV.ALPHA for r in ps)} / {len(ps)}" + extra)
    log(f"    {'dau':<11}{'X':<14}{'AP: hieu [dong thoi]':<28}{'p':>8}{'p_hc':>8}" + (f"{'p_kk':>8}" if cross else '') + f"   {'AUROC: hieu':<12}{'p_hc':>8}")
    for r, u in zip(res['ap']['phep_so'], res['auroc']['phep_so']):
        h = f"{ht[r['dau_ref']]}-{ht[r['dau']]}" if cross else ht[r['dau']]
        log(f"    {h:<11}{config.ROW_TITLES[r['doi_chung']][:13]:<14}{T.d3(r['d']) + ' ' + T.dci(r['ci_dong_thoi']):<28}{r['p']:>8.4f}{r['p_hc']:>8.4f}"
            + (f"{r['p_kk']:>8.4f}" if cross else '') + ('*' if r['p_hc'] < PV.ALPHA else ' ')
            + f"  {T.d3(u['d']):<12}{u['p_hc']:>8.4f}" + ('*' if u['p_hc'] < PV.ALPHA else ' '))


def pvalues(ctx, log=print):
    '''C5. -> {bộ: {họ: {số đo: PV.family}}}; CSV ở ctx['p_csv'].'''
    from vindr_bench.protocols.ours import config as C89
    hk = C89.HEAD_KINDS
    ref = config.REFERENCE
    out, rows, lech_all, lech_p = {}, [], 0.0, 0
    log(READING)
    for name, bo in ctx['bo'].items():
        c, sp = bo['cells'], config.dataset(name)
        locked = T.encoders(bo, locked=True)
        comps = [e for e in config.TABLE_ORDER if e != ref]
        tr = BS.ceiling(c, ref, locked, hk)
        desc = bool(tr['ap_dung'] or not sp.in_rule)
        res = {}
        # họ 32 phép (đúng thứ tự BS.family: đầu ngoài, X trong)
        fam0 = BS.family(c, ref, comps, hk, descriptive=desc)
        if fam0['du']:
            pairs = [(h, x, h) for h in hk for x in comps]
            res['ho_32'], lech = _family(c, pairs, lambda h: c[(ref, h, 'luat')], fam0, f'{name} ho 32')
            lech_all = max(lech_all, lech)
            _log_family(name, f"HO {len(pairs)} PHEP {config.ROW_TITLES[ref]} - X", res['ho_32'], log)
        else:
            log(f'\n=== {sp.title}: ho 32 phep CHUA DU ({fam0["co"]} / {fam0["so_phep"]}) -> chua tinh p ===')
        extra = [x for x in config.EXTRA_ROWS if any(k[0] == x and k[2] == 'luat' for k in c)]
        if extra:
            famx = BS.family(c, ref, extra, hk, descriptive=desc)
            if famx['du']:
                pairs = [(h, x, h) for h in hk for x in extra]
                res['ho_asg'], lech = _family(c, pairs, lambda h: c[(ref, h, 'luat')], famx, f'{name} ho ASG')
                lech_all = max(lech_all, lech)
                _log_family(name, f"HO RIENG {len(pairs)} PHEP {config.ROW_TITLES[ref]} - {', '.join(config.ROW_TITLES[x] for x in extra)}", res['ho_asg'], log)
        comps_all = [x for x in config.ALL_ROWS if x != ref]
        famc = BS.cross_family(c, ref, config.CROSS_REF_HEAD, comps_all, config.CROSS_X_HEADS, descriptive=desc)
        if famc['du']:
            pairs = [(config.CROSS_REF_HEAD, x, h) for x in comps_all for h in config.CROSS_X_HEADS]
            res['ho_cheo_dau'], lech = _family(c, pairs, lambda h: c[(ref, h, 'luat')], famc, f'{name} ho so cheo dau', cross=True)
            lech_all = max(lech_all, lech)
            _log_family(name, f"HO SO CHEO DAU {len(pairs)} PHEP {config.ROW_TITLES[ref]} Linear-4 - X ML-Decoder / GLoRI", res['ho_cheo_dau'], log, cross=True)
        for ho, r0 in res.items():
            for m, F in r0.items():
                lech_p += F['lech_p_khoang']
                rows += [dict(bo=name, ho=ho, so_do=T.M_SHORT[m], dau_ref=r['dau_ref'], doi_chung=r['doi_chung'], dau=r['dau'], hieu=r['d'],
                              ci_danh_nghia_thap=r['ci'][0], ci_danh_nghia_cao=r['ci'][1], ci_dong_thoi_thap=r['ci_dong_thoi'][0], ci_dong_thoi_cao=r['ci_dong_thoi'][1],
                              p_danh_nghia=r['p'], p_hieu_chinh_max_t=r['p_hc'], p_khong_kem=r.get('p_kk'), sao=bool(r['p_hc'] < PV.ALPHA),
                              dieu_khoan_tran_hoac_ngoai_luat=desc) for r in F['phep_so']]
        out[name] = res
    assert rows, 'khong co ho phep so nao du de tinh p -> DUNG'
    assert lech_all <= TOL, f'hieu / khoang dong thoi dung lai lech ho cua 93t {lech_all:.1e} > {TOL:g} -> DUNG, gui Claude dong nay'
    log(f'\nCONG: hieu + khoang dong thoi (AP) dung lai = ho cua 93t (lech lon nhat {lech_all:.1e}, nguong {TOL:g}) -> DAT | so phep ma "p_hc < 0,05" lech '
        f'"khoang dong thoi khong chua 0" (AP + AUROC, moi ho): {lech_p}')
    ctx['p'], ctx['p_csv'], ctx['cong_p'] = out, rows, dict(lech_khoang=lech_all, lech_p_khoang=lech_p)
    return out


def sync(ctx, log=print):
    '''C6. JSON + CSV -> dong_bo().'''
    d, t = ctx['drive'], ctx['t']
    names = []
    obj = SM._jsonable(dict(run=config.PVALUE_TAG, t=t, goi=ctx['goi'], cach_doc=READING, bootstrap=dict(n=config.N_BOOT, hat=config.BOOT_SEED),
                            cong=ctx.get('cong_p'), p=ctx.get('p')))
    names.append(f'pvalue_93_{t}.json')
    d['ghi'](names[-1], lambda q: d['ghi_json'](q, obj))
    rows = ctx.get('p_csv') or []
    if rows:
        n = f'pvalue_93_{t}.csv'
        w = SM._csv_writer(rows)
        d['ghi'](n, w)
        names.append(n)
    du = d['dong_bo']()
    co = set(names) <= set(d['ten_tren_drive']())
    log(f"C6: da ghi {len(names)} tep | dong_bo {'DU' if du else 'CHUA DU'} | tren Drive: {'CO du' if co else 'THIEU'}" + ('' if du and co else ' | KHONG tat runtime; chay lai C6'))
    return dict(dong_bo=du, du_tep=co, tep=names)
