# -*- coding: utf-8 -*-
"""Ô của notebook CPU `95a_chan_doan` (Bước 3A §3.1 + so ba đầu §3.2). Chạy SAU hai lượt G4 `95a_doc_<encoder>`.
    C2 setup      khối Drive + phiên bản hai gói
    C3 inputs     khoá 2A + chỉ mục kcb + 2 CSV train + 2 CSV test (sha256 = SUMS) + 5 lượt 89r6b (khoá 2B, manifest, dự đoán val / test)
                  + 2 lượt 3A (khoá 3A, manifest, dự đoán val) -> xác thực khoá; dựng lại đích val (đối chiếu khoá 2A) + hộp test hội chẩn
    C4 diagnose   §3.1 trên 5 lượt 89r6b: val (phát triển) + test (mô tả sau khi đã xem)
    C5 compare    §3.1 trên 18 lượt 3A (val) + bootstrap ghép cặp ba đầu + hiệu ghi ngược dưới từng đầu + H0 3A so với H0 89r6b
    C6 sync       ghi 4 tệp + dong_bo()"""
import os
import shutil
import time

from vindr_bench.r6 import config as C2
from vindr_bench.r6 import notebook as R6NB
from vindr_bench.r6 import notebook_probe as R6B

from .. import __version__
from .. import config as C
from .. import scoring as SC
from . import common as NC


def setup(ns, log=print):
    import arre_spatial
    import vindr_bench
    drive = R6NB.drive_api(ns)
    assert drive['RUN_TAG'] == C.RUN_TAG_DIAG, f"RUN_TAG {drive['RUN_TAG']!r} != {C.RUN_TAG_DIAG!r} -> DUNG"
    log(f"95a chan doan CPU | arre_spatial {__version__} ({C.SCHEMA_VERSION}, buoc {C.STEP}) @ {str(getattr(arre_spatial, 'GOI_SHA', '?'))[:12]} | "
        f"vindr_bench {vindr_bench.__version__} @ {str(getattr(vindr_bench, 'GOI_SHA', '?'))[:12]} | {os.cpu_count()} CPU | -> cxrlt_2024/{C.FOLDER}/"
        f"{C.RUN_TAG_DIAG}")
    return dict(drive=drive, log=log, t0=time.time(), work_dir=R6B._work_dir('r95a_chan_doan'), timing={})


def inputs(ctx, download_fn=None):
    '''C3. Tải + xác thực mọi đầu vào TRƯỚC khi tính (thiếu lượt nào -> dừng ở đây).'''
    drive, log, wd = ctx['drive'], ctx['log'], ctx['work_dir']
    t0 = time.time()
    ctx['parent_lock'] = R6B._load_parent_lock(drive)
    runs89 = {e: NC.fetch_run(drive, C2.FOLDER, C2.run_tag_probe(e), (C2.PROBE_LOCK_JSON, C2.PROBE_MANIFEST_JSON, C2.VAL_PRED_NPZ, C2.TEST_PRED_NPZ),
                              os.path.join(wd, 'runs', C2.run_tag_probe(e))) for e in C.DIAG_ENCODERS}
    runs3a = {e: NC.fetch_run(drive, C.FOLDER, C.run_tag_reader(e), (C.LOCK_JSON, C.READER_MANIFEST_JSON, C.READER_VAL_PRED_NPZ),
                              os.path.join(wd, 'runs', C.run_tag_reader(e))) for e in C.READER_ENCODERS}
    R6NB.fetch_inputs(ctx, download_fn=download_fn, fetch_sample_tar=False)
    csv = R6NB._fetch_vindr_train_csvs(drive, wd, log=log, download_fn=download_fn, names=(C2.TEST_ANNOT_CSV, C2.TEST_LABELS_CSV))
    ctx['cfg']['annotations_test_csv'] = csv[C2.TEST_ANNOT_CSV]
    ctx['cfg']['image_labels_test_csv'] = csv[C2.TEST_LABELS_CSV]
    ctx['gt'] = gtd = SC.load_ground_truth(ctx['cfg'], ctx['parent_lock'], log=log)
    ctx['lock2b'], ctx['runs89'], ctx['info89'] = SC.load_runs_89r6b(runs89, ctx['parent_lock'], gtd)
    ctx['lock3a'], ctx['runs3a'], ctx['info3a'] = SC.load_runs_3a(runs3a, ctx['lock2b'], gtd)
    ctx['timing']['inputs_s'] = time.time() - t0
    log(f"  khoa 2B {ctx['lock2b']['lock_sha256'][:12]} (5 luot 89r6b: cung khoa, cung khoi tao / thu tu lo) | khoa 3A {ctx['lock3a']['lock_sha256'][:12]} "
        f"(2 luot: cung khoa, du {len(C.HEADS)} dau x {len(C.HEAD_SEEDS)} seed, khoi tao / thu tu lo trung giua encoder) | {ctx['timing']['inputs_s'] / 60:.1f} phut")
    return dict(khoa_2b=ctx['lock2b']['lock_sha256'][:12], khoa_3a=ctx['lock3a']['lock_sha256'][:12])


def diagnose(ctx):
    '''C4. §3.1 trên 5 lượt 89r6b (val + test).'''
    t0 = time.time()
    ctx['rows89'] = SC.diagnose_89r6b(ctx['gt'], ctx['runs89'], log=ctx['log'])
    ctx['timing']['diagnose_89r6b_s'] = time.time() - t0
    return dict(n_rows=len(ctx['rows89'][0]))


def compare(ctx, n_boot=C.N_BOOT):
    '''C5. §3.1 trên 18 lượt 3A (val) + so ba đầu (bootstrap ghép cặp) -> in bảng gọn.'''
    t0 = time.time()
    rows3a = SC.diagnose_3a(ctx['gt'], ctx['runs3a'], log=ctx['log'])
    ctx['cmp'] = SC.compare(ctx['gt'], ctx['runs3a'], ctx['runs89'], n_boot=n_boot, log=ctx['log'])
    ctx['timing']['compare_s'] = time.time() - t0
    r89 = ctx['rows89']
    ctx['diag'] = SC._with_means(r89[0] + rows3a[0], ('nhom_loai', 'nhom'))
    ctx['errs'] = SC._with_means(r89[1] + rows3a[1], ('nhom_loai', 'nhom', 'diem_lam_viec'))
    ctx['n_boot'] = n_boot
    for line in SC.summary_lines(ctx['diag'], ctx['errs'], ctx['cmp']):
        ctx['log'](line)
    return dict(n_rows=len(ctx['diag']))


def sync(ctx):
    '''C6. Ghi 4 tệp + dong_bo().'''
    d, log = ctx['drive'], ctx['log']
    out = os.path.join(ctx['work_dir'], 'out')
    man = SC.manifest(ctx['gt'], ctx['lock2b'], ctx['info89'], ctx['lock3a'], ctx['info3a'], ctx['timing'], ctx['n_boot'])
    files = SC.write_outputs(out, ctx['diag'], ctx['errs'], ctx['cmp'], man, ctx['gt']['all_ids'])
    for f in files:
        d['ghi'](f, lambda q, s=os.path.join(out, f): shutil.copyfile(s, q))
    ok = d['dong_bo']()
    on = d['ten_tren_drive']()
    du = set(files) <= set(on) if on else False
    log(f"C6: {len(files)} tep -> cxrlt_2024/{C.FOLDER}/{C.RUN_TAG_DIAG} | dong_bo {'DU' if ok else 'CHUA DU'} | tep tren Drive {'DU' if du else 'THIEU'} | "
        f"tong {(time.time() - ctx['t0']) / 60:.1f} phut" + (' -> gui Claude output C3-C6' if ok and du else ' | KHONG tat runtime; chay lai C6'))
    return dict(dong_bo=ok, du_tep=du, tep=files)
