# -*- coding: utf-8 -*-
"""Lượt CPU của Bước 3A (không torch, không Drive — notebook truyền thư mục đã tải):
    load_ground_truth -> load_runs_89r6b + load_runs_3a (xác thực khoá) -> diagnose_89r6b (§3.1: val + test) -> diagnose_3a + compare (§3.2: val)
    -> write_outputs.
  - Val: đích đồng thuận dựng lại bằng mã 2B (đối chiếu khoá 2A), ignore singleton như 2B. Test: hộp hội chẩn (evaluate.load_test_gt; 286 / 176).
  - Bảng test của 89r6b = MÔ TẢ sau khi đã xem kết quả 2B (đặc tả §3.1); 3A không chấm test.
  - Hàng "TB 3 seed" = trung bình của từng số qua 3 seed đầu (không gộp cặp).
Không ghi mã ảnh."""
import json
import os
import time

import numpy as np
import pandas as pd

from vindr_bench.r6 import audit as AUD
from vindr_bench.r6 import config as C2
from vindr_bench.r6 import detection as DET
from vindr_bench.r6 import evaluate as EV
from vindr_bench.r6 import protocol2b as P2
from vindr_bench.r6 import targets as T

from . import __version__
from . import config as C
from . import diagnostic as DG
from . import protocol as PROT

KEY_COLS = ('nguon', 'encoder', 'dau', 'recipe', 'tap')
MEAN_LABEL = 'TB 3 seed'


def load_ground_truth(cfg, parent_lock, log=print):
    '''cfg: chỉ mục kcb + 2 CSV train + `annotations_test_csv` / `image_labels_test_csv`. -> dict(val_ids, val_gt, val_sing, test_ids, test_gt, ...).'''
    P2.verify_parent_lock(parent_lock)
    cfg_tr = {k: v for k, v in cfg.items() if k not in ('annotations_test_csv', 'image_labels_test_csv')}
    inp = T.build_probe_inputs(cfg_tr, parent_lock, with_per_reader=False, log=log)
    test_size = {k: inp['size_map'][k] for k in inp['test_ids']}
    gt, st = EV.load_test_gt(cfg['annotations_test_csv'], cfg['image_labels_test_csv'], inp['test_ids'], test_size,
                             check_pinned=bool(cfg.get('check_pinned', True)))
    log(f"val: {len(inp['val_ids']):,} phim, {inp['primary_summary']['val_fused_instances']} o dong thuan / {inp['primary_summary']['val_pos_images']} phim "
        f"duong (ignore singleton nhu 2B) | test: {st['n_boxes']} hop hoi chan / {st['n_pos_images']} phim (moc {st['historical_boxes']} / "
        f"{st['historical_pos_images']}), theo co {st['size_buckets']}")
    return dict(val_ids=inp['val_ids'], val_gt=inp['val_gt'], val_sing=inp['val_sing'], test_ids=inp['test_ids'], test_gt=gt, test_gt_stats=st,
                fingerprints=inp['fingerprints'], test_md5_khoa=inp['test_md5_khoa'], primary_summary=inp['primary_summary'],
                all_ids=inp['fit_ids'] + inp['val_ids'] + inp['test_ids'])


def _json(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def _npz(p):
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def load_runs_89r6b(run_dirs, parent_lock, gtd):
    '''{encoder: thư mục} (khoá 2B, manifest, dự đoán val + test) -> (khoá 2B, {encoder: dict(manifest, val, test)}). Xác thực như lượt chấm 2B.'''
    need = (C2.PROBE_LOCK_JSON, C2.PROBE_MANIFEST_JSON, C2.VAL_PRED_NPZ, C2.TEST_PRED_NPZ)
    runs = {}
    for e in C.DIAG_ENCODERS:
        d = run_dirs[e]
        miss = [f for f in need if not os.path.exists(os.path.join(d, f))]
        if miss:
            raise P2.LockError(f'{C2.run_tag_probe(e)}: thieu {miss} -> DUNG')
        runs[e] = dict(lock=_json(os.path.join(d, C2.PROBE_LOCK_JSON)), manifest=_json(os.path.join(d, C2.PROBE_MANIFEST_JSON)),
                       val=DET.unpack_predictions(_npz(os.path.join(d, C2.VAL_PRED_NPZ)), gtd['val_ids']),
                       test=DET.unpack_predictions(_npz(os.path.join(d, C2.TEST_PRED_NPZ)), gtd['test_ids']))
    shas = {r['lock']['lock_sha256'] for r in runs.values()}
    if len(shas) != 1:
        raise P2.LockError(f'5 luot 89r6b dung khoa 2B KHAC nhau ({len(shas)} khoa) -> DUNG')
    lock = next(iter(runs.values()))['lock']
    P2.verify_probe_lock(lock, parent_lock)
    info = P2.verify_runs({e: r['manifest'] for e, r in runs.items()}, lock)
    if AUD.canonical_sha256(lock['split_fingerprints']) != AUD.canonical_sha256(gtd['fingerprints']) or info['test_md5_khoa'] != gtd['test_md5_khoa']:
        raise P2.LockError('van tay tach / khoa test cua chi muc dang doc KHAC cac luot 89r6b -> DUNG')
    for e, r in runs.items():
        if set(r['val']) != set(r['manifest']['runs']) or set(r['test']) != set(r['manifest']['runs']):
            raise P2.LockError(f'{e}: tep du doan val / test co luot khac manifest -> DUNG')
    return lock, runs, info


def load_runs_3a(run_dirs, probe_lock, gtd):
    '''{encoder: thư mục} (khoá 3A, manifest, dự đoán val) -> (khoá 3A, {encoder: dict(manifest, val)}, tóm tắt cổng).'''
    need = (C.LOCK_JSON, C.READER_MANIFEST_JSON, C.READER_VAL_PRED_NPZ)
    runs = {}
    for e in C.READER_ENCODERS:
        d = run_dirs[e]
        miss = [f for f in need if not os.path.exists(os.path.join(d, f))]
        if miss:
            raise PROT.LockError(f'{C.run_tag_reader(e)}: thieu {miss} -> chay 95a_doc_{e} truoc. DUNG')
        runs[e] = dict(lock=_json(os.path.join(d, C.LOCK_JSON)), manifest=_json(os.path.join(d, C.READER_MANIFEST_JSON)),
                       val=DET.unpack_predictions(_npz(os.path.join(d, C.READER_VAL_PRED_NPZ)), gtd['val_ids']))
    shas = {r['lock']['lock_sha256'] for r in runs.values()}
    if len(shas) != 1:
        raise PROT.LockError('hai luot 3A dung khoa 3A KHAC nhau -> DUNG')
    lock = next(iter(runs.values()))['lock']
    PROT.verify_reader_lock(lock, probe_lock)
    info = PROT.verify_reader_runs({e: r['manifest'] for e, r in runs.items()}, lock)
    for e, r in runs.items():
        if set(r['val']) != set(r['manifest']['runs']):
            raise PROT.LockError(f'{e}: tep du doan val 3A co luot khac manifest -> DUNG')
    return lock, runs, info


def _cond(source, enc, head, recipe, split, n_img):
    feat = f"dac trung dong cung {enc} ({C2.BACKBONE_NOTE[enc]})"
    if source == '89r6b':
        h = f"dau Linear(768,5) da luu cua 89r6b, recipe {recipe}"
    else:
        h = f"dau {head} = {C.HEAD_TEXT[head]} (3A, hoc lai tren kho dac trung trich lai)"
    if split == 'val':
        s = f"VinDr val noi bo {n_img:,} phim, Nodule/Mass o >= 2 bac si, ignore singleton nhu 2B (PHAT TRIEN)"
    else:
        s = f"VinDr test {n_img:,} phim, hop hoi chan, khong ignore (MO TA sau khi da xem ket qua 2B)"
    return f"{s}; {feat}; {h}; TB trong so epoch 6-10"


def _run_rows(source, enc, head, recipe, seed, split, ids, gt, sing, preds):
    recs = DG.per_image(ids, gt, preds, sing, ignore=(split == 'val'))
    d, er, extra = DG.summarize_run(recs)
    meta = dict(nguon=source, encoder=enc, dau=head, recipe=recipe, tap=split, head_seed=str(seed),
                dieu_kien=_cond(source, enc, head, recipe, split, len(ids)))
    return [dict(meta, **r) for r in d], [dict(meta, **r) for r in er], extra


def _with_means(rows, extra_keys):
    '''Thêm hàng TB 3 seed cho mỗi nhóm (KEY_COLS + extra_keys): trung bình từng cột số qua các seed.'''
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    keys = list(KEY_COLS) + list(extra_keys)
    num = [c for c in df.columns if c not in keys + ['head_seed', 'dieu_kien'] and pd.api.types.is_numeric_dtype(df[c])]
    means = []
    for _, g in df.groupby(keys, sort=False, dropna=False):
        if g['head_seed'].nunique() < 2:
            continue
        r = {k: g.iloc[0][k] for k in keys}
        r.update(head_seed=MEAN_LABEL, dieu_kien=g.iloc[0]['dieu_kien'] + f"; {MEAN_LABEL} ({', '.join(sorted(g['head_seed']))}) — TB tung so")
        r.update({c: float(g[c].astype('float64').mean()) for c in num})
        means.append(r)
    return pd.concat([df, pd.DataFrame(means)], ignore_index=True)


def diagnose_89r6b(gtd, runs, log=print):
    '''§3.1 trên dự đoán đã có của 5 lượt 89r6b: val (phát triển) + test (mô tả). -> (hàng diag, hàng sai số, phụ).'''
    t0 = time.time()
    rd, re_, ex = [], [], {}
    for e in C.DIAG_ENCODERS:
        for rk in sorted(runs[e]['val']):
            recipe, seed = rk.rsplit('_s', 1)
            for split, ids, gt, sing in (('val', gtd['val_ids'], gtd['val_gt'], gtd['val_sing']), ('test', gtd['test_ids'], gtd['test_gt'], None)):
                d, er, x = _run_rows('89r6b', e, 'h0_89r6b', recipe, int(seed), split, ids, gt, sing, runs[e][split][rk])
                rd += d; re_ += er
                ex[f'89r6b|{e}|{rk}|{split}'] = x
        log(f"  {e}: {len(runs[e]['val'])} luot x val + test xong ({(time.time() - t0) / 60:.1f} phut)")
    return rd, re_, ex


def diagnose_3a(gtd, runs, log=print):
    t0 = time.time()
    rd, re_, ex = [], [], {}
    for e in C.READER_ENCODERS:
        for rk in sorted(runs[e]['val']):
            h, s = C.parse_run_key(rk)
            d, er, x = _run_rows('3A', e, h, C.RECIPE, s, 'val', gtd['val_ids'], gtd['val_gt'], gtd['val_sing'], runs[e]['val'][rk])
            rd += d; re_ += er
            ex[f'3A|{e}|{rk}|val'] = x
        log(f"  {e}: {len(runs[e]['val'])} luot 3A tren val xong ({(time.time() - t0) / 60:.1f} phut)")
    return rd, re_, ex


def compare(gtd, runs3a, runs89, n_boot=C.N_BOOT, log=print):
    '''§3.2 trên val: bootstrap ghép cặp ba đầu + hiệu ghi ngược dưới từng đầu; H0 tính lại so với H0 đã lưu của 89r6b (AP50 val, cùng bộ chấm).'''
    preds = {(e, h, s): runs3a[e]['val'][C.run_key(h, s)] for e in C.READER_ENCODERS for h in C.HEADS for s in C.HEAD_SEEDS}
    res = DG.compare_heads(gtd['val_ids'], gtd['val_gt'], gtd['val_sing'], preds, n_boot=n_boot, log=log)
    par = {}
    for e in C.READER_ENCODERS:
        for s in C.HEAD_SEEDS:
            old = runs89[e]['val'][C2.run_key(C2.RECIPE_CONSENSUS, s)]
            ap_old = EV.ap_weighted(DG.prepare(gtd['val_ids'], gtd['val_gt'], old, gtd['val_sing'], ignore=True))['ap']
            par[f'{e}|s{s}'] = dict(val_ap50_h0_3a=res['ap50_by_run'][f'{e}|h0|s{s}'], val_ap50_h0_89r6b=ap_old,
                                    delta=res['ap50_by_run'][f'{e}|h0|s{s}'] - ap_old,
                                    head_parity=(runs3a[e]['manifest'].get('h0_parity') or {}).get(str(s)))
    res['h0_vs_89r6b'] = par
    return res


def summary_lines(diag, errs, cmp_):
    '''Dòng in gọn (3 chữ số thập phân; SD 4) cho notebook.'''
    out = []
    D = diag[diag['head_seed'] == MEAN_LABEL]
    for tap in ('val', 'test'):
        for src in ('89r6b', '3A'):
            sub = D[(D['tap'] == tap) & (D['nguon'] == src) & (D['recipe'] == C2.RECIPE_CONSENSUS)]
            if sub.empty:
                continue
            out.append(f"== {src} | {tap} | TB 3 seed | " + ('PHAT TRIEN' if tap == 'val' else 'MO TA sau khi da xem ket qua 2B') + ' ==')
            out.append('   encoder         dau   AP10   AP30   AP50 | R@1FP50 | tam@1FP  tam-top1  oracleIoU50 | R@1FP50 <1 / 1-2 / >=2 patch | '
                       'tam@1FP <1 / 1-2 / >=2')
            for (enc, dau), g in sub.groupby(['encoder', 'dau'], sort=False):
                a = g[g['nhom'] == 'tat_ca'].iloc[0]
                b = {r['nhom']: r for _, r in g[g['nhom_loai'] == 'co'].iterrows()}
                out.append(f"   {enc:>15} {dau:>8} {a['ap10']:.3f}  {a['ap30']:.3f}  {a['ap50']:.3f} |  {a['recall_1fp_iou50']:.3f}  |  {a['center_recall_1fp']:.3f}"
                           f"    {a['top1_tam']:.3f}       {a['oracle_iou50']:.3f}    |  "
                           + ' / '.join(f"{b[k]['recall_1fp_iou50']:.3f}" for k in C.SIZE_BUCKETS) + '  |  '
                           + ' / '.join(f"{b[k]['center_recall_1fp']:.3f}" for k in C.SIZE_BUCKETS))
    E = errs[(errs['head_seed'] == MEAN_LABEL) & (errs['nhom_loai'].isin(['tat_ca', 'co'])) & (errs['diem_lam_viec'] == 'nguong_1fp')]
    if not E.empty:
        out.append('== sai so tren cap ghep IoU >= 0,10 tai nguong 1 FP/phim (TB 3 seed cua trung vi): tam / duong cheo GT | log(w/w_GT) | log(h/h_GT) | '
                   'n ghep / n GT ==')
        for (src, tap, enc, dau), g in E[E['recipe'] == C2.RECIPE_CONSENSUS].groupby(['nguon', 'tap', 'encoder', 'dau'], sort=False):
            out.append(f"   {src:>5} {tap:>4} {enc:>15} {dau:>8}: " + ' | '.join(
                f"{r['nhom']}: {r['tam_trung_vi']:.3f} {r['logw_trung_vi']:+.3f} {r['logh_trung_vi']:+.3f} ({r['n_ghep']:.0f}/{r['n_gt']:.0f})"
                for _, r in g.iterrows()))
    if cmp_:
        st = cmp_['stats']
        out.append(f"== 3A val: AP50 TB 3 seed [CI95 bootstrap theo phim, {cmp_['n_boot_used']} lan rut] — PHAT TRIEN, val {cmp_['n_val_gt']} o ==")
        for e in C.READER_ENCODERS:
            out.append(f"   {e:>15}: " + ' | '.join(f"{h} {st[f'ap50|{e}|{h}']['point']:.3f} [{st[f'ap50|{e}|{h}']['ci95'][0]:.3f}; "
                                                     f"{st[f'ap50|{e}|{h}']['ci95'][1]:.3f}]" for h in C.HEADS))
            out.append('   ' + ' ' * 17 + ' | '.join(
                f"{k.split('|')[-1]} {st[k]['point']:+.3f} [{st[k]['ci95'][0]:+.3f}; {st[k]['ci95'][1]:+.3f}] (SD seed {st[k]['sd_over_seeds']:.4f})"
                for k in (f'dau|{e}|h1-h0', f'dau|{e}|h2-h0', f'dau|{e}|h2-h1')))
        out.append(f"   hieu ghi nguoc {cmp_['direction_writeback']}: " + ' | '.join(
            f"{h} {st[f'ghi_nguoc|{h}']['point']:+.3f} [{st[f'ghi_nguoc|{h}']['ci95'][0]:+.3f}; {st[f'ghi_nguoc|{h}']['ci95'][1]:+.3f}]" for h in C.HEADS))
        out.append('   H0 3A - H0 89r6b (AP50 val, cung bo cham): ' + ', '.join(f"{k} {v['delta']:+.4f}" for k, v in cmp_['h0_vs_89r6b'].items()))
        out.append('   (CI chua 0 = chua phat hien khac biet; val nho -> CI rong; khong chon gi tren val o 3A)')
    return out


def write_outputs(out_dir, diag, errs, cmp_, man, all_ids):
    os.makedirs(out_dir, exist_ok=True)
    sample = set(all_ids[:300]) | set(all_ids[-3000:])
    files = []
    for name, df in ((C.DIAG_CSV, diag), (C.ERRORS_CSV, errs)):
        txt = df.to_csv(index=False)
        assert not any(k in txt for k in sample), f'{name} chua ma anh VinDr -> VI PHAM LUAT PHYSIONET, DUNG'
        AUD.write_atomic_csv(os.path.join(out_dir, name), df)
        files.append(name)
    for name, obj in ((C.COMPARISON_JSON, cmp_), (C.DIAG_MANIFEST_JSON, man)):
        txt = json.dumps(AUD._jsonable(obj))
        assert not any(k in txt for k in sample), f'{name} chua ma anh VinDr -> VI PHAM LUAT PHYSIONET, DUNG'
        AUD.write_atomic_json(os.path.join(out_dir, name), obj)
        files.append(name)
    return files


def manifest(gtd, lock2b, info89, lock3a, info3a, timing, n_boot):
    return dict(schema_version=C.SCHEMA_VERSION, step=C.STEP, package_version=__version__, code_sha256=PROT.code_sha256(),
                r6_code_sha256=AUD.r6_code_sha256(), run_tag=C.RUN_TAG_DIAG, probe_lock_sha256=lock2b['lock_sha256'],
                reader_lock_sha256=(lock3a or {}).get('lock_sha256'), runs_89r6b_verified=info89, runs_3a_verified=info3a,
                test_ground_truth=gtd['test_gt_stats'], val_primary_summary=gtd['primary_summary'], n_boot=n_boot, timing=timing,
                columns=dict(
                    ap='AP 101 moc (bo cham 2B) o IoU 0,10 / 0,30 / 0,50; nhom phim mot_o / nhieu_o: tren phim cua nhom + MOI phim khong co o; nhom co: '
                       'khong co AP (FP khong gan duoc co)',
                    recall_1fp='GT duoc ghep o IoU t voi score >= nguong 1 FP/phim cua FROC IoU t tren CA tap; iou50 tat_ca = recall_at_1fp cua bo cham',
                    recall_max='GT duoc ghep o IoU t voi moi du doan sau NMS',
                    center=C.CENTER_RULE, top1=C.TOP1_RULE, oracle=C.ORACLE_RULE,
                    errors=('cap ghep mot-mot IoU >= 0,10 (match_single_image); moi_du_doan | nguong_1fp (score >= nguong 1 FP/phim FROC IoU 0,50); '
                            'n_bo_sot = GT khong co cap o diem lam viec do')))
