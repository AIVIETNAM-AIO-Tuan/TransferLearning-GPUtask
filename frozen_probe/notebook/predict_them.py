# -*- coding: utf-8 -*-
"""Ô của notebook `92i_du_doan_vindr_them` (Colab CPU; PLAN_92 §16): dự đoán test float32 của hai hàng thêm (2) s43 + ArrE s43 bằng ĐÚNG đầu đọc của 92 /
94c — KHÔNG chấm (không tính điểm nào trên nhãn test; chấm ở đợt đọc test duy nhất, 94b / 94e phần 2).

    C2 setup    khối Drive + phiên bản hai gói
    C3 load     nhãn 92h (md5 = manifest; nhãn / tách / tên lớp TRÙNG 92a) + đặc trưng hai hàng (md5 = manifest; cổng thêm của 92h đạt) + đặc trưng 92a của
                hai hàng s42 cùng vị trí + md5 lần rút của 92b + dự đoán float32 của 94c s42 (cho cổng tái lập) + tệp resume
    C4 repro    CỔNG TÁI LẬP không cần nhãn test: k-NN 1 / 10 / 100 % + logistic 1 % của hai hàng s42 cùng vị trí tính lại từ 92a, so với dự đoán 94c cùng khoá
                (|lệch| lớn nhất > 1e-6 gắn cờ, > 1e-4 dừng)
    C5 probes   đặc trưng chính x k-NN / logistic x 1 / 10 / 100 % x mọi lần rút (md5 = 92b) -> dự đoán test float32; logistic phải hội tụ; resume sau mỗi hàng
    C6 sync     tệp dự đoán (khoá + định dạng = 94c) + JSON (cổng, hội tụ, thời gian) -> dong_bo()

Chỉ in SỐ TỔNG HỢP (luật PhysioNet)."""
import io
import json
import os
import re
import time

import numpy as np

from .. import __version__
from .. import config as C
from .. import config_them as S
from .. import features as FT
from .. import probes as PR
from .. import subsets as SS
from . import probe as NBP
from . import probe_bb as PB

DRIVE_NAMES = NBP.DRIVE_NAMES + ('luu_resume', 'TEN_RESUME')
T_RE = r'\d{8}_\d{6}'


def _key(row, feat, cfg, f, dd):
    '''= khoá của 94c (vindr28.notebook.recompute._key).'''
    return f'{row}|{feat}|{cfg}|{C.FRACTION_CODE[f]}|{dd}'


def _parse(k):
    back = {v: kk for kk, v in C.FRACTION_CODE.items()}
    row, feat, cfg, fc, dd = k.split('|')
    return row, feat, cfg, back[fc], int(dd)


def _pack(preds, meta):
    buf = io.BytesIO()
    np.savez(buf, chi_muc=np.frombuffer(json.dumps(NBP._jsonable(meta)).encode('utf-8'), dtype=np.uint8),
             **{_key(*k): np.asarray(v, dtype=np.float32) for k, v in sorted(preds.items(), key=lambda kv: str(kv[0]))})
    return buf.getvalue()


def _unpack(path, keep=None):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z['chi_muc'].tobytes().decode('utf-8'))
        preds = {_parse(k): z[k].astype(np.float32) for k in z.files if k != 'chi_muc' and (keep is None or keep(_parse(k)))}
    return preds, meta


def _write_bytes(q, b):
    with open(q, 'wb') as fh:
        fh.write(b)


def _latest(d, folder_tag, stem, ext):
    rx = rf'{re.escape(stem)}_({T_RE})\.{ext}'
    kk = d['kiem_ke'](folder_tag, mau=rx)[1]
    ts = sorted((re.fullmatch(rx, n).group(1), n) for n in kk)
    return (ts[-1][0], ts[-1][1], kk[ts[-1][1]][0]) if ts else (None, None, None)


def setup(ns, log=print):
    '''C2. -> CTX.'''
    import scipy
    import vindr_bench
    import frozen_probe
    missing = [k for k in DRIVE_NAMES if k not in ns]
    assert not missing, f'thieu {missing} cua khoi Drive chuan (chay C0 truoc) -> DUNG'
    d = {k: ns[k] for k in DRIVE_NAMES}
    assert d['RUN_TAG'] == S.RUN_TAGS['du_doan'], f"RUN_TAG {d['RUN_TAG']!r} != {S.RUN_TAGS['du_doan']!r} -> DUNG"
    pk = dict(frozen_probe=dict(phien_ban=__version__, sha=getattr(frozen_probe, 'FP_SHA', None)),
              vindr_bench=dict(phien_ban=vindr_bench.__version__, sha=getattr(vindr_bench, 'GOI_SHA', None)))
    log(f"92i | frozen_probe {__version__} @ {(pk['frozen_probe']['sha'] or '?')[:12]} + vindr_bench {pk['vindr_bench']['phien_ban']} @ "
        f"{(pk['vindr_bench']['sha'] or '?')[:12]} | numpy {np.__version__} | scipy {scipy.__version__} | {os.cpu_count()} CPU")
    log('hang: ' + ' | '.join(f'{S.CODE[r]} = {S.TEXT[r]}' for r in S.ROWS))
    log(f"CHI luu du doan test float32 (khoa + dinh dang = 94c), KHONG cham: chua tinh diem nao tren nhan test (cham o dot doc test duy nhat, 94b / 94e phan 2)")
    return dict(drive=d, goi=pk, t=time.strftime('%Y%m%d_%H%M%S'))


def load(ctx, log=print):
    '''C3. -> dict(nhan, dac_trung).'''
    from vindr_bench.data import vindr as V
    d = ctx['drive']
    srch = (S.FOLDER, S.RUN_TAGS['trich'])
    kk = d['kiem_ke'](srch)[1]
    assert FT.MANIFEST_FILE in kk and FT.LABEL_FILE in kk, f'chua co ket qua 92h trong {"/".join(srch)} -> chay 92h truoc. DUNG'
    man = json.load(open(d['tai'](kk[FT.MANIFEST_FILE][0]), encoding='utf-8'))
    assert man.get('run') == S.RUN_TAGS['trich'] and list(man.get('thu_tu_hang') or []) == list(S.ROWS), f"manifest 92h {man.get('run')} / {man.get('thu_tu_hang')} -> DUNG"
    bad = [r for r in S.ROWS if not ((man['hang'][r].get('cong_them') or {}).get('dat'))]
    assert not bad, f'manifest 92h: cong them KHONG dat o {bad} -> DUNG'
    lab = PB._labels(d, kk, man, '92h')
    n = len(lab['nhan'])
    log(f"nhan 92h: {n:,} anh x {lab['nhan'].shape[1]} nhan, {len(lab['lop_chinh'])} lop so chinh | tach " + ' / '.join(
        f"{s} {int((lab['tach'] == s).sum()):,}" for s in V.SPLITS) + ' | van tay = cac luot 89: TRUNG | md5 nhan tinh lai = van tay: DAT')
    feats = {}
    for row in S.ROWS:
        feats[row], m5 = PB._feature(d, kk, man, row, n, '92h')
        h = man['hang'][row]
        log(f"  {S.CODE[row]:<10}{S.TEXT[row]}: {n:,} x {feats[row][C.PRIMARY_FEATURE].shape[1]} | md5 {m5[:12]} = manifest | cong them "
            f"{h['cong_them']['run']}: DAT | nap: {h['nap'][:60]}")
    srca = (C.FOLDER, S.SOURCE_S42['trich'])
    ka = d['kiem_ke'](srca)[1]
    assert FT.MANIFEST_FILE in ka and FT.LABEL_FILE in ka, f'thieu ket qua 92a trong {"/".join(srca)} (can cho cong tai lap) -> DUNG'
    mana = json.load(open(d['tai'](ka[FT.MANIFEST_FILE][0]), encoding='utf-8'))
    laba = PB._labels(d, ka, mana, '92a')
    same = all(np.array_equal(lab[k], laba[k]) for k in ('nhan', 'tach')) and lab['ten_nhan'] == laba['ten_nhan'] and lab['lop_chinh'] == laba['lop_chinh']
    assert same, 'nhan / tach cua 92h KHAC 92a (khong cung thu tu anh) -> DUNG'
    base = {}
    for row in S.REPRO_ROWS:
        base[row], m5 = PB._feature(d, ka, mana, row, n, '92a')
        log(f"  {C.CODE[row]:<10}{C.TEXT[row]} (92a, cho cong tai lap): md5 {m5[:12]} = manifest 92a")
    srcb = (C.FOLDER, S.SOURCE_S42['it_nhan'])
    kb = d['kiem_ke'](srcb)[1]
    js = sorted(t for t in kb if t.startswith(PB.RES_PREFIX) and t.endswith('.json') and t[len(PB.RES_PREFIX):-5].replace('_', '').isdigit())
    assert js, f'thieu JSON ket qua 92b trong {"/".join(srcb)} (can md5 lan rut) -> DUNG'
    m5_92b = json.load(open(d['tai'](kb[js[-1]][0]), encoding='utf-8'))['md5_lan_rut']
    folder94, tag94, stem94 = S.SOURCE_94C
    t94, name94, ban94 = _latest(d, (folder94, tag94), stem94, 'npz')
    assert ban94 is not None, f'thieu du doan float32 cua 94c s42 ({folder94}/{tag94}/{stem94}_<t>.npz) (can cho cong tai lap) -> DUNG'
    want = {(r, C.PRIMARY_FEATURE, cfg, f, dd) for r in S.REPRO_ROWS for cfg, f in S.REPRO for dd in range(C.N_DRAWS[f])}
    p94, meta94 = _unpack(d['tai'](ban94), keep=lambda k: k in want)
    miss = sorted(want - set(p94), key=str)
    assert not miss, f'{name94}: thieu {len(miss)} bo du doan can cho cong tai lap (vd {miss[:2]}) -> DUNG'
    preds, meta = {}, dict(xong=[], hoi_tu=[], phut={})
    kr = d['kiem_ke']((S.FOLDER, d['RUN_TAG']), mau=re.escape(d['TEN_RESUME']))[1]
    if d['TEN_RESUME'] in kr:
        preds, meta = _unpack(d['tai'](kr[d['TEN_RESUME']][0]))
        assert meta.get('md5_lan_rut') == m5_92b and set(meta.get('xong', [])) <= set(S.ROWS), 'tep resume KHAC luot nay (lan rut / hang) -> xoa tep resume roi chay lai'
    log(f"92a / 92b / 94c: nhan TRUNG 92h (cung thu tu anh) | 92b {js[-1]} (lan rut md5 {m5_92b[:12]}) | 94c s42 {name94} ({len(p94)} bo du doan cho cong tai lap) | "
        f"resume: {len(meta.get('xong', []))} hang da xong")
    ctx.update(manifest=man, nhan=lab, dac_trung=feats, goc=base, md5_92b=m5_92b, tep_92b=js[-1], du_doan_94c=p94, tep_94c=name94, du_doan=preds, meta=meta)
    return dict(nhan=lab, dac_trung=feats)


def _setup_draws(ctx):
    lab = ctx['nhan']
    pool = np.flatnonzero(np.isin(lab['tach'], C.POOL_SPLITS))
    test = np.flatnonzero(lab['tach'] == C.TEST_SPLIT)
    dr = SS.all_draws(pool)
    m5 = SS.md5(dr)
    assert m5 == ctx['md5_92b'], f"md5 lan rut {m5[:12]} KHAC 92b ({ctx['md5_92b'][:12]}) -> khong ghep cap voi cac hang da co. DUNG"
    return pool, test, dr, m5


def _run(fr, todo, Y, pool, test, dr, out, conv, row):
    '''todo = [(cấu hình, tỉ lệ)] trên đặc trưng chính -> out[(hàng, đặc trưng, cấu hình, tỉ lệ, lần rút)] = dự đoán float32 (đường của 94c).'''
    feat = C.PRIMARY_FEATURE
    X = fr[feat].astype(np.float64)
    std = PR.standardizer(X[pool])
    Xte = X[test]
    for cfg, f in todo:
        for dd in range(C.N_DRAWS[f]):
            idx = dr[(f, dd)]
            pv, info = NBP._probe(cfg, f, X[idx], Y[idx], Xte, std)
            out[(row, feat, cfg, f, dd)] = np.asarray(pv, dtype=np.float32)
            if cfg.startswith('logistic'):
                conv.append(dict(hang=row, cau_hinh=cfg, ti_le=f, lan_rut=dd, so_vong=info['so_vong'], grad_max=info['grad_max'], hoi_tu=bool(info['hoi_tu'])))


def repro(ctx, log=print):
    '''C4. Cổng tái lập không cần nhãn test -> dict(lech, co, dat).'''
    pool, test, dr, m5 = _setup_draws(ctx)
    Y = ctx['nhan']['nhan'].astype(np.float64)
    t0, out, conv, rec = time.time(), {}, [], []
    for row in S.REPRO_ROWS:
        _run(ctx['goc'][row], S.REPRO, Y, pool, test, dr, out, conv, row)
    for k, v in sorted(out.items(), key=lambda kv: str(kv[0])):
        ref = ctx['du_doan_94c'][k]
        assert v.shape == ref.shape, f'{k}: hinh {v.shape} KHAC 94c {ref.shape} -> DUNG'
        rec.append(dict(hang=k[0], cau_hinh=k[2], ti_le=k[3], lan_rut=k[4], lech=float(np.abs(v.astype(np.float64) - ref.astype(np.float64)).max())))
    w = max(x['lech'] for x in rec)
    res = dict(so_bo=len(rec), lech=w, co=bool(w > S.REPRO_FLAG), dat=bool(w <= S.REPRO_STOP), hoi_tu=all(c['hoi_tu'] for c in conv), chi_tiet=rec,
               phut=(time.time() - t0) / 60)
    log(f"cong tai lap (khong can nhan test): {len(rec)} bo du doan cua {', '.join(C.CODE[r] for r in S.REPRO_ROWS)} s42 tinh lai tu 92a so voi 94c "
        f"({ctx['tep_94c']}) | |lech| lon nhat {w:.1e} -> {'TRUNG' if not res['co'] else 'GAN CO (lech nho)' if res['dat'] else 'LECH'} | "
        f"logistic hoi tu {'DAT' if res['hoi_tu'] else 'TRUOT'} | {res['phut']:.1f} phut")
    assert res['hoi_tu'], 'cong tai lap: logistic KHONG hoi tu -> DUNG, gui Claude dong tren'
    assert res['dat'], f"cong tai lap: du doan tinh lai lech {w:.2e} > {S.REPRO_STOP:g} so voi 94c -> duong dau doc KHAC 94c. DUNG, gui Claude dong tren"
    ctx['tai_lap'] = res
    return res


def probes(ctx, log=print):
    '''C5. -> {(hàng, đặc trưng, cấu hình, tỉ lệ, lần rút): dự đoán test [m, 28] float32}.'''
    assert (ctx.get('tai_lap') or {}).get('dat'), 'chua qua cong tai lap (C4) -> chay C4 truoc. DUNG'
    d, meta, preds = ctx['drive'], ctx['meta'], ctx['du_doan']
    pool, test, dr, m5 = _setup_draws(ctx)
    Y = ctx['nhan']['nhan'].astype(np.float64)
    todo = [(cfg, f) for cfg in C.PROBES for f in C.FRACTIONS]
    log(f"be hoc {len(pool):,} anh | test {len(test):,} | lan rut md5 {m5[:12]} = 92b | {len(S.ROWS)} hang x {len(C.PROBES)} dau x "
        f"{sum(C.N_DRAWS.values())} lan rut = {len(S.ROWS) * len(C.PROBES) * sum(C.N_DRAWS.values())} bo")
    t0 = time.time()
    for row in S.ROWS:
        if row in meta['xong']:
            log(f'  {S.CODE[row]:<10}da xong o lan truoc (resume) -> bo qua')
            continue
        t1, conv = time.time(), []
        _run(ctx['dac_trung'][row], todo, Y, pool, test, dr, preds, conv, row)
        bad = [c for c in conv if not c['hoi_tu']]
        assert not bad, f'{row}: logistic KHONG hoi tu o {bad[:3]} -> DUNG, gui Claude dong tren'
        got = [k for k in preds if k[0] == row]
        assert len(got) == len(C.PROBES) * sum(C.N_DRAWS.values()) and all(preds[k].shape == (len(test), Y.shape[1]) and np.isfinite(preds[k]).all()
                                                                            for k in got), f'{row}: bo du doan thieu / sai hinh / khong huu han -> DUNG'
        meta['xong'].append(row)
        meta['hoi_tu'] += conv
        meta['phut'][row] = (time.time() - t1) / 60
        meta['md5_lan_rut'] = m5
        d['luu_resume'](lambda q, b=_pack(preds, meta): _write_bytes(q, b))
        log(f"  {S.CODE[row]:<10}{len(got)} bo | {(time.time() - t1) / 60:.1f} phut | logistic hoi tu {len(conv)} / {len(conv)} | so vong lon nhat "
            f"{max(c['so_vong'] for c in conv)} | tong {(time.time() - t0) / 60:.1f} phut")
    log(f"xong {len(meta['xong'])} / {len(S.ROWS)} hang | {len(preds)} bo du doan float32 | KHONG tinh diem nao tren nhan test")
    return preds


def sync(ctx, log=print):
    '''C6. Tệp dự đoán float32 (khoá + định dạng = 94c) + JSON -> dong_bo().'''
    d, meta = ctx['drive'], ctx['meta']
    assert set(meta['xong']) == set(S.ROWS), f"chua du hang: {meta['xong']} -> chay lai C5"
    t = ctx['t']
    names = [f'{S.PRED_FILE}_{t}.npz', f'du_doan_them_{t}.json']
    data = _pack(ctx['du_doan'], dict(meta, hang=list(S.ROWS), md5_lan_rut=ctx['md5_92b']))
    d['ghi'](names[0], lambda q: _write_bytes(q, data))
    obj = NBP._jsonable(dict(run=S.RUN_TAGS['du_doan'], nguon=S.RUN_TAGS['trich'], t=t, goi=ctx['goi'], hang={r: S.TEXT[r] for r in S.ROWS},
                             hang_s42=dict(zip(S.ROWS, S.REPRO_ROWS)), manifest_92h=dict(t=ctx['manifest'].get('t'), goi=ctx['manifest'].get('goi'),
                                                                                         cong_them={r: ctx['manifest']['hang'][r].get('cong_them') for r in S.ROWS}),
                             tep_92b=ctx['tep_92b'], md5_lan_rut=ctx['md5_92b'], tep_94c=ctx['tep_94c'], tai_lap={k: v for k, v in ctx['tai_lap'].items() if k != 'chi_tiet'},
                             tai_lap_chi_tiet=ctx['tai_lap']['chi_tiet'], so_bo=len(ctx['du_doan']), hoi_tu=meta['hoi_tu'], phut=meta['phut'], tep_du_doan=names[0],
                             md5_du_doan=FT.md5_bytes(data),
                             ghi_chu='PLAN_92 16: du doan test float32 cua (2) s43 + ArrE s43, dau doc = 92 / 94c, khoa = 94c; KHONG cham (doc test mot lan sau)'))
    d['ghi'](names[1], lambda q: d['ghi_json'](q, obj))
    du = d['dong_bo']()
    on = d['ten_tren_drive']()
    co = set(names) <= set(on)
    log(f"C6: {names[0]} ({len(data) / 2 ** 20:.1f} MB, md5 {obj['md5_du_doan'][:12]}) + {names[1]} | dong_bo {'DU' if du else 'CHUA DU'} | tren Drive: "
        f"{'CO du' if co else 'THIEU ' + str(sorted(set(names) - set(on)))}" + ('' if du and co else ' | KHONG tat runtime; chay lai C6'))
    return dict(dong_bo=du, du_tep=co, tep=names)
