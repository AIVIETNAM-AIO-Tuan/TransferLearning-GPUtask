# -*- coding: utf-8 -*-
"""Lượt CPU của Bước 3B / 3C (notebook 95b_danh_gia; không Drive — notebook truyền thư mục đã tải):
    load_val_gt -> load_arm_runs (khoá + manifest + dự đoán val từng hàng x seed; cổng verify_adapt_runs) + load_b0 (95a_doc_vt_b4v2 = B0)
    -> compare (bootstrap ghép cặp, evaluation.compare_arms) + diagnose (bảng §3.1 mọi lượt) -> write_outputs.
  - Val: đích đồng thuận dựng lại bằng mã 2B (đối chiếu khoá 2A), ignore singleton như 2B. Không đọc hộp test.
  - Hàng chưa chạy (pilot: D / A / B trước, C sau) -> bỏ qua và IN RA phép so nào chưa tính; phải có ít nhất một hàng.
Không ghi mã ảnh."""
import json
import os
import time

import numpy as np
import pandas as pd

from vindr_bench.r6 import audit as AUD
from vindr_bench.r6 import detection as DET
from vindr_bench.r6 import protocol2b as P2
from vindr_bench.r6 import targets as T

from . import __version__
from . import config as C
from . import evaluation as EVA
from . import protocol as PROT

ARM_FILES = (C.ADAPT_LOCK_JSON, C.TRAIN_MANIFEST_JSON, C.PROBE_PRED_NPZ)
B0_FILES = (C.LOCK_JSON, C.READER_MANIFEST_JSON, C.READER_VAL_PRED_NPZ)


def _json(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def load_val_gt(cfg, parent_lock, log=print):
    P2.verify_parent_lock(parent_lock)
    inp = T.build_probe_inputs(cfg, parent_lock, with_per_reader=False, log=log)
    ps = inp['primary_summary']
    log(f"val: {len(inp['val_ids']):,} phim, {ps['val_fused_instances']} o dong thuan / {ps['val_pos_images']} phim duong (ignore singleton nhu 2B)")
    return dict(val_ids=inp['val_ids'], val_gt=inp['val_gt'], val_sing=inp['val_sing'], fingerprints=inp['fingerprints'], primary_summary=ps,
                all_ids=inp['fit_ids'] + inp['val_ids'] + inp['test_ids'])


def load_arm_runs(run_dirs, probe_lock, gtd):
    '''run_dirs = {(hàng, seed): thư mục | None}. Thư mục None / thiếu tệp -> bỏ qua (báo). -> ({(hàng, seed): dict(lock, manifest, preds)}, bỏ qua, cổng).'''
    runs, skipped = {}, []
    for (arm, seed), d in sorted(run_dirs.items()):
        if d is None or any(not os.path.exists(os.path.join(d, f)) for f in ARM_FILES):
            skipped.append(f'{arm}_s{seed}')
            continue
        preds, _ = _load_preds(os.path.join(d, C.PROBE_PRED_NPZ), gtd['val_ids'])
        runs[(arm, int(seed))] = dict(lock=_json(os.path.join(d, C.ADAPT_LOCK_JSON)), manifest=_json(os.path.join(d, C.TRAIN_MANIFEST_JSON)), preds=preds)
    if not runs:
        raise PROT.LockError('chua co luot thich nghi nao du tep -> chay 95b_thich_nghi_<hang>_s42 truoc. DUNG')
    info = PROT.verify_adapt_runs({k: dict(lock=r['lock'], manifest=r['manifest']) for k, r in runs.items()})
    lock = next(iter(runs.values()))['lock']
    if probe_lock is not None and lock['parent_lock']['sha256'] != P2.verify_probe_lock(probe_lock):
        raise PROT.LockError('luot thich nghi dan chieu khoa 2B KHAC khoa 89r6b_vt_b4v2 -> DUNG')
    if AUD.canonical_sha256(lock['split_fingerprints']) != AUD.canonical_sha256(gtd['fingerprints']):
        raise PROT.LockError('van tay tach cua chi muc dang doc KHAC luot thich nghi -> DUNG')
    for (arm, seed), r in runs.items():
        want = {EVA.measure_key(EVA.STAGE_AFTER, h, s) for h in C.MEASURE_HEADS for s in C.HEAD_SEEDS} | {EVA.P0_KEY}
        if arm == 'A':
            want |= {EVA.measure_key(EVA.STAGE_A0, h, s) for h in C.MEASURE_HEADS for s in C.HEAD_SEEDS}
        if set(r['preds']) != want:
            raise PROT.LockError(f'{arm}_s{seed}: tep du doan co luot {sorted(r["preds"])} != {sorted(want)} -> DUNG')
    return runs, skipped, info


def _load_preds(path, ids):
    with np.load(path) as z:
        arrs = {k: z[k] for k in z.files}
    prior = arrs.pop('gate_prior_fit', None)
    return DET.unpack_predictions(arrs, ids), prior


def load_b0(d, probe_lock, gtd):
    '''95a_doc_vt_b4v2 (= B0): khoá 3A hợp lệ, manifest encoder vt_b4v2 + cùng khoá 2B, H0 / H2 x 3 seed hữu hạn, đủ 10 epoch, đầu TB 6–10. -> {khoá 3A: dự đoán}.'''
    miss = [f for f in B0_FILES if not os.path.exists(os.path.join(d, f))]
    if miss:
        raise PROT.LockError(f'{C.run_tag_reader(C.SOURCE_ENCODER)}: thieu {miss} -> DUNG')
    lock3a, man = _json(os.path.join(d, C.LOCK_JSON)), _json(os.path.join(d, C.READER_MANIFEST_JSON))
    PROT.verify_reader_lock(lock3a, probe_lock)
    if man.get('encoder') != C.SOURCE_ENCODER or man.get('lock_sha256') != lock3a['lock_sha256'] or man.get('probe_lock_sha256') != lock3a['parent_lock']['sha256']:
        raise PROT.LockError('B0: manifest 95a_doc_vt_b4v2 lech encoder / khoa -> DUNG')
    with np.load(os.path.join(d, C.READER_VAL_PRED_NPZ)) as z:
        preds = DET.unpack_predictions({k: z[k] for k in z.files}, gtd['val_ids'])
    out = {}
    for h in C.MEASURE_HEADS:
        for s in C.HEAD_SEEDS:
            rk = C.run_key(h, s)
            m = (man.get('runs') or {}).get(rk) or {}
            if not m.get('finite') or list(m.get('avg_epochs') or []) != list(C.AVERAGE_EPOCHS) or len(m.get('epochs') or []) != C.EPOCHS or rk not in preds:
                raise PROT.LockError(f'B0 {rk}: luot khong du (huu han / 10 epoch / TB 6-10 / du doan) -> DUNG')
            out[rk] = preds[rk]
    return out, dict(lock_sha256=lock3a['lock_sha256'], probe_lock_sha256=man['probe_lock_sha256'],
                     init_sha256={rk: man['runs'][rk]['init_sha256'] for rk in out}, order_sha256={rk: man['runs'][rk]['order_sha256'] for rk in out})


def check_head_init(info, b0_info):
    '''Đầu đo sau thích nghi và B0 phải cùng khởi tạo + thứ tự lô theo (đầu, seed) (= recipe 2B / 3A) -> so được ghép cặp.'''
    for rk, v in b0_info['init_sha256'].items():
        if info['head_init_sha256'].get(rk) not in (None, v) or info['head_order_sha256'].get(rk) not in (None, b0_info['order_sha256'][rk]):
            raise PROT.LockError(f'B0 {rk}: khoi tao / thu tu lo dau do KHAC luot thich nghi -> DUNG')
    return True


def compare(gtd, runs, b0, n_boot=C.N_BOOT, log=print):
    arm_preds = {k: r['preds'] for k, r in runs.items()}
    preds = EVA.collect_preds(arm_preds, b0)
    res = EVA.compare_arms(gtd['val_ids'], gtd['val_gt'], gtd['val_sing'], preds, n_boot=n_boot, log=log)
    res['skipped_stats'] = expected_missing(res)
    return res, preds


def expected_missing(res):
    '''Phép so đã khai báo nhưng chưa tính được (thiếu hàng) -> danh sách tên.'''
    want = [f'hieu|{x}-{y}|{h}' for h in C.MEASURE_HEADS for x, y in EVA.PAIRS_MAIN + EVA.PAIRS_SUPP] + ['hieu_p0|C-B']
    want += [EVA.adapt_delta_key(h) for h in C.MEASURE_HEADS]
    return [k for k in want if k not in res['stats']]


def diagnose(gtd, preds, log=print):
    t0 = time.time()
    rd, re_ = EVA.diagnose_runs(gtd['val_ids'], gtd['val_gt'], gtd['val_sing'], preds)
    log(f"  bang §3.1: {len(preds)} luot tren val ({(time.time() - t0) / 60:.1f} phut)")
    return pd.DataFrame(rd), pd.DataFrame(re_)


def summary_lines(cmp_):
    st = cmp_['stats']
    out = [f"== 3B / 3C val: AP50 (ignore singleton bat, IoU 0,5) [CI95 bootstrap theo phim, {cmp_['n_boot_used']} lan rut] — PHAT TRIEN, val "
           f"{cmp_['n_val_gt']} o, {cmp_['n_val_images']:,} phim | hang co: {cmp_['arms']} (seed thich nghi {cmp_['adapt_seeds']}) =="]
    for h in C.MEASURE_HEADS:
        out.append(f"   dau do {h} (TB seed dau" + (', seed thich nghi' if any(len(v) > 1 for v in cmp_['adapt_seeds'].values()) else '') + '): ' + ' | '.join(
            f"{lab} {st[f'ap50|{lab}|{h}']['point']:.3f} [{st[f'ap50|{lab}|{h}']['ci95'][0]:.3f}; {st[f'ap50|{lab}|{h}']['ci95'][1]:.3f}]"
            for lab in list(C.ARMS) + [EVA.STAGE_A0, EVA.STAGE_B0] if f'ap50|{lab}|{h}' in st))
    for h in C.MEASURE_HEADS:
        for key, role in [(f'hieu|{x}-{y}|{h}', 'CHINH' if (x, y) in EVA.PAIRS_MAIN and h == 'h0' else 'bo sung') for x, y in EVA.PAIRS_MAIN + EVA.PAIRS_SUPP]:
            if key in st:
                s = st[key]
                out.append(f"   [{role}] {h}: AP50({key.split('|')[1].split('-')[0]}) - AP50({key.split('|')[1].split('-')[1]}) = {s['point']:+.3f} "
                           f"[{s['ci95'][0]:+.3f}; {s['ci95'][1]:+.3f}] ({s['n_pairs']} cap seed" + (f", SD {s['sd_over_pairs']:.4f}" if s['sd_over_pairs'] is not None else '')
                           + ')')
    for h in C.MEASURE_HEADS:
        if EVA.adapt_delta_key(h) in st:
            s = st[EVA.adapt_delta_key(h)]
            out.append(f"   [bo sung] {h}: Delta_adapt={EVA.ADAPT_DELTA_FORMULA} = {s['point']:+.3f} "
                       f"[{s['ci95'][0]:+.3f}; {s['ci95'][1]:+.3f}] ({s['n_pairs']} cap seed; chenh muc cai thien, khong loai bo moi anh huong checkpoint chung)")
    if 'hieu_p0|C-B' in st:
        s = st['hieu_p0|C-B']
        out.append(f"   [phu] P0(C) - P0(B) = {s['point']:+.3f} [{s['ci95'][0]:+.3f}; {s['ci95'][1]:+.3f}] (dau phu hoc cung encoder; tot chi o P0 = bo dinh vi chung tot hon)")
    p0 = [f"{a} {st[f'p0|{a}']['point']:.3f}" for a in C.ARMS if f'p0|{a}' in st and a != 'D']
    if p0:
        out.append('   P0 (AP50, mo ta): ' + ' | '.join(p0) + ('  (D: P0 khong hoc -> bo)' if 'p0|D' in st else ''))
    for h in C.MEASURE_HEADS:
        ks = [k for k in st if (k.startswith('thich_nghi|') or k.startswith('xuat_phat|')) and k.endswith(f'|{h}')]
        if ks:
            out.append(f"   mo ta {h}: " + ' | '.join(f"{k.split('|')[1]} {st[k]['point']:+.3f} [{st[k]['ci95'][0]:+.3f}; {st[k]['ci95'][1]:+.3f}]" for k in sorted(ks)))
    if cmp_.get('skipped_stats'):
        out.append(f"   CHUA TINH (thieu hang): {', '.join(cmp_['skipped_stats'])}")
    out.append('   (CI chua 0 = chua phat hien khac biet; val nho -> CI rong; mot seed thich nghi = sang loc; val la phat trien, khong chon gi)')
    return out


def write_outputs(out_dir, cmp_, diag, errs, man, all_ids):
    os.makedirs(out_dir, exist_ok=True)
    sample = set(all_ids[:300]) | set(all_ids[-3000:])
    files = []
    size = diag[diag['nhom_loai'] == 'co'] if len(diag) else diag
    for name, df in ((C.READER_DIAG_3B_CSV, diag), (C.SIZE_RECALL_CSV, size), (C.CENTER_ERRORS_3B_CSV, errs)):
        txt = df.to_csv(index=False)
        assert not any(k in txt for k in sample), f'{name} chua ma anh VinDr -> VI PHAM LUAT PHYSIONET, DUNG'
        AUD.write_atomic_csv(os.path.join(out_dir, name), df)
        files.append(name)
    for name, obj in ((C.PAIRED_DELTA_JSON, cmp_), (C.ADAPT_EVAL_MANIFEST_JSON, man)):
        txt = json.dumps(AUD._jsonable(obj))
        assert not any(k in txt for k in sample), f'{name} chua ma anh VinDr -> VI PHAM LUAT PHYSIONET, DUNG'
        AUD.write_atomic_json(os.path.join(out_dir, name), obj)
        files.append(name)
    return files


def manifest(gtd, runs, skipped, info, b0_info, timing, n_boot):
    return dict(schema_version=C.SCHEMA_VERSION, step=C.STEP_ADAPT, package_version=__version__, code_sha256=PROT.code_sha256(),
                r6_code_sha256=AUD.r6_code_sha256(), run_tag=C.RUN_TAG_ADAPT_EVAL, runs=sorted(f'{a}_s{s}' for a, s in runs), skipped=skipped,
                runs_verified=info, b0=b0_info, val_primary_summary=gtd['primary_summary'], n_boot=n_boot, timing=timing,
                notes=dict(stat='TB hieu AP50 tren cac cap (seed thich nghi, seed dau) khop nhau; diem xuat phat A0 / B0 khong co seed thich nghi',
                           delta_adapt='bo sung: (B-B0)-(A-A0), cung bootstrap phim cua ca bon AP; mo ta chenh muc cai thien, khong loai bo moi anh huong checkpoint chung',
                           ignore='val: ignore singleton bat nhu bo cham 2B', test='khong doc hop test o pilot 3B / 3C',
                           p0='P0 = dau phu hoc CUNG encoder; D khong hoc P0 (lambda_patch = 0) -> khong so'))
