# -*- coding: utf-8 -*-
"""Ô của notebook CPU `95b_danh_gia` (Bước 3B / 3C: so ghép cặp trên val). Chạy SAU các lượt G4 `95b_thich_nghi_<hàng>_s<seed>`; hàng chưa chạy -> bỏ qua
và in phép so chưa tính.
    C2 setup     khối Drive + phiên bản hai gói
    C3 inputs    khoá 2A + khoá 2B của 89r6b_vt_b4v2 + các lượt 95b (khoá, manifest, dự đoán val) + 95a_doc_vt_b4v2 (B0) + chỉ mục kcb + 2 CSV train
                 -> xác thực (phần chung trùng, vân tay khởi tạo trùng theo seed, đủ lượt đo); dựng lại đích val (đối chiếu khoá 2A)
    C4 compare   AP50 mọi lượt + hiệu ghép cặp C − B (chính), B − A, B − D (bổ sung) dưới H0 / H2, P0 C − B (phụ), điểm xuất phát A0 / B0
    C5 diagnose  bảng §3.1 (AP 0,10 / 0,30 / 0,50, recall theo cỡ, tâm, sai số) mọi lượt
    C6 sync      ghi tệp + dong_bo()"""
import os
import re
import shutil
import time

from vindr_bench.r6 import config as C2
from vindr_bench.r6 import notebook as R6NB
from vindr_bench.r6 import notebook_probe as R6B

from .. import __version__
from .. import adapt_scoring as AS
from .. import config as C
from . import common as NC

DEFAULT_RUNS = tuple((a, C.PILOT_SEED) for a in C.ARMS)


def setup(ns, log=print):
    import arre_spatial
    import vindr_bench
    drive = R6NB.drive_api(ns)
    assert drive['RUN_TAG'] == C.RUN_TAG_ADAPT_EVAL, f"RUN_TAG {drive['RUN_TAG']!r} != {C.RUN_TAG_ADAPT_EVAL!r} -> DUNG"
    log(f"95b danh gia CPU | arre_spatial {__version__} ({C.SCHEMA_VERSION}, buoc {C.STEP_ADAPT}) @ {str(getattr(arre_spatial, 'GOI_SHA', '?'))[:12]} | "
        f"vindr_bench {vindr_bench.__version__} @ {str(getattr(vindr_bench, 'GOI_SHA', '?'))[:12]} | {os.cpu_count()} CPU | -> cxrlt_2024/{C.FOLDER}/"
        f"{C.RUN_TAG_ADAPT_EVAL}")
    return dict(drive=drive, log=log, t0=time.time(), work_dir=R6B._work_dir(C.RUN_TAG_ADAPT_EVAL), timing={})


def fetch_run_if_any(drive, folder, run_tag, names, dst):
    '''Như common.fetch_run nhưng lượt chưa có đủ tệp -> None (không dừng).'''
    kk = drive['kiem_ke']((folder, run_tag), mau='|'.join(re.escape(f) for f in names))[1]
    if not all(kk.get(f) for f in names):
        return None
    return NC.fetch_run(drive, folder, run_tag, names, dst)


def inputs(ctx, runs=DEFAULT_RUNS, download_fn=None):
    '''C3. Tải + xác thực mọi đầu vào TRƯỚC khi tính.'''
    import json
    drive, log, wd = ctx['drive'], ctx['log'], ctx['work_dir']
    t0 = time.time()
    ctx['parent_lock'] = R6B._load_parent_lock(drive)
    with open(R6B.fetch_run_file(drive, C2.run_tag_probe(C.SOURCE_ENCODER), C2.PROBE_LOCK_JSON), encoding='utf-8') as f:
        ctx['lock89'] = json.load(f)
    dirs = {(a, int(s)): fetch_run_if_any(drive, C.FOLDER, C.run_tag_adapt(a, s), AS.ARM_FILES, os.path.join(wd, 'runs', C.run_tag_adapt(a, s)))
            for a, s in runs}
    b0_dir = NC.fetch_run(drive, C.FOLDER, C.run_tag_reader(C.SOURCE_ENCODER), AS.B0_FILES, os.path.join(wd, 'runs', C.run_tag_reader(C.SOURCE_ENCODER)))
    R6NB.fetch_inputs(ctx, download_fn=download_fn, fetch_sample_tar=False)
    ctx['gt'] = gtd = AS.load_val_gt(ctx['cfg'], ctx['parent_lock'], log=log)
    ctx['runs'], ctx['skipped'], ctx['info'] = AS.load_arm_runs(dirs, ctx['lock89'], gtd)
    ctx['b0'], ctx['b0_info'] = AS.load_b0(b0_dir, ctx['lock89'], gtd)
    AS.check_head_init(ctx['info'], ctx['b0_info'])
    ctx['timing']['inputs_s'] = time.time() - t0
    log(f"  luot 95b co du tep: {sorted(f'{a}_s{s}' for a, s in ctx['runs'])} | CHUA CO: {ctx['skipped'] or 'khong'} | phan chung {ctx['info']['common_sha256'][:12]} "
        f"(cung dac ta / ma / khoa 2B), van tay khoi tao trung theo seed, du H0 / H2 x 3 seed dau | B0 = {C.run_tag_reader(C.SOURCE_ENCODER)} (khoa 3A "
        f"{ctx['b0_info']['lock_sha256'][:12]}), khoi tao + thu tu lo dau do trung | {ctx['timing']['inputs_s'] / 60:.1f} phut")
    return dict(luot=sorted(f'{a}_s{s}' for a, s in ctx['runs']), chua_co=ctx['skipped'])


def compare(ctx, n_boot=C.N_BOOT):
    t0 = time.time()
    ctx['cmp'], ctx['preds'] = AS.compare(ctx['gt'], ctx['runs'], ctx['b0'], n_boot=n_boot, log=ctx['log'])
    ctx['n_boot'] = n_boot
    ctx['timing']['compare_s'] = time.time() - t0
    for line in AS.summary_lines(ctx['cmp']):
        ctx['log'](line)
    return dict(n_stats=len(ctx['cmp']['stats']), chua_tinh=ctx['cmp']['skipped_stats'])


def diagnose(ctx):
    t0 = time.time()
    ctx['diag'], ctx['errs'] = AS.diagnose(ctx['gt'], ctx['preds'], log=ctx['log'])
    ctx['timing']['diagnose_s'] = time.time() - t0
    d = ctx['diag']
    a = d[d['nhom_loai'] == 'tat_ca']
    ctx['log']('== bang §3.1 (TB seed dau): hang | dau | AP10 AP30 AP50 | R@1FP50 | tam@1FP | R@1FP50 <1 / 1-2 / >=2 patch ==')
    for (hang, sa, dau), g in a.groupby(['hang', 'seed_thich_nghi', 'dau'], sort=True):
        b = d[(d['nhom_loai'] == 'co') & (d['hang'] == hang) & (d['seed_thich_nghi'] == sa) & (d['dau'] == dau)]
        sz = ' / '.join(f"{b[b['nhom'] == k]['recall_1fp_iou50'].mean():.3f}" for k in C.SIZE_BUCKETS)    # pandas: bỏ NaN, nhóm rỗng -> nan, không cảnh báo
        ctx['log'](f"   {hang:>3} s{sa:>2} {dau:>3} | {g['ap10'].mean():.3f} {g['ap30'].mean():.3f} {g['ap50'].mean():.3f} | {g['recall_1fp_iou50'].mean():.3f} | "
                   f"{g['center_recall_1fp'].mean():.3f} | {sz}  ({len(g)} luot)")
    return dict(n_rows=len(d))


def sync(ctx):
    d, log = ctx['drive'], ctx['log']
    out = os.path.join(ctx['work_dir'], 'out')
    man = AS.manifest(ctx['gt'], ctx['runs'], ctx['skipped'], ctx['info'], ctx['b0_info'], ctx['timing'], ctx['n_boot'])
    files = AS.write_outputs(out, ctx['cmp'], ctx['diag'], ctx['errs'], man, ctx['gt']['all_ids'])
    for f in files:
        d['ghi'](f, lambda q, s=os.path.join(out, f): shutil.copyfile(s, q))
    ok = d['dong_bo']()
    on = d['ten_tren_drive']()
    du = set(files) <= set(on) if on else False
    log(f"C6: {len(files)} tep -> cxrlt_2024/{C.FOLDER}/{C.RUN_TAG_ADAPT_EVAL} | dong_bo {'DU' if ok else 'CHUA DU'} | tep tren Drive {'DU' if du else 'THIEU'} | "
        f"tong {(time.time() - ctx['t0']) / 60:.1f} phut" + (' -> gui Claude output C3-C6' if ok and du else ' | KHONG tat runtime; chay lai C6'))
    return dict(dong_bo=ok, du_tep=du, tep=files)
