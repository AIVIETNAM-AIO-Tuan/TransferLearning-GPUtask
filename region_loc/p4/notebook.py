# -*- coding: utf-8 -*-
"""Adapter notebook Colab cho Bước 1 (P4: chấm T / C trên MS-CXR với ROI giải phẫu chung) — bọc hai entry point
`run_calibrate` và `run_evaluate` với khối Drive chuẩn của module 90. Không in mã ảnh / mã bệnh nhân ra output."""
import os
import shutil
import time

from .. import __version__
from .. import config as C0
from .. import images as IM
from .. import notebook as NB0
from . import config as C
from . import protocol as PR

WORK_DIR = '/content/p4_work'
IMAGE_DIR = '/content/anh_518_p4'
CACHE_DIR = '/content/p4_cache'


def _fetch_optional(drive, places, name):
    for where, path in places:
        vs = NB0._versions(drive, where, path, name)
        if vs:
            return drive['tai'](vs[0]), f"{'cxrlt_2024' if where == 'cxrlt' else 'My Drive'}/{'/'.join(path)}/{name}"
    return None, None


def _fetch_tc_branch(drive, branch):
    run = C.BRANCH_RUNS[branch]
    folder = (C.TC_STAGE_FOLDER, run)
    p_ck, w_ck = NB0.fetch_file(drive, [('cxrlt', folder)], C.TC_CKPT_FILE)
    p_cf, w_cf = _fetch_optional(drive, [('cxrlt', folder)], C.TC_CFG_FILE)
    p_vp, w_vp = _fetch_optional(drive, [('cxrlt', folder)], C.TC_VAL_PRED_FILE)
    return dict(ckpt=p_ck, cfg=p_cf, val_npy=p_vp, desc=w_ck, cfg_desc=w_cf, val_desc=w_vp)


def setup(ns, log=print):
    import torch
    import vindr_bench
    drive = NB0.drive_api(ns)
    assert drive['RUN_TAG'] == C.RUN_TAG_P4, (
        f"RUN_TAG cua C0 {drive['RUN_TAG']!r} KHAC {C.RUN_TAG_P4!r} -> DUNG")
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert dev == 'cuda', 'can GPU (Runtime > Change runtime type) -> DUNG'
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    log(f"region_loc {__version__} (p4 {C.SCHEMA_VERSION}) @ {str(ns.get('LOC_SHA', '?'))[:12]} | "
        f"vindr_bench {vindr_bench.__version__} @ {str(getattr(vindr_bench, 'GOI_SHA', '?'))[:12]} | "
        f"torch {torch.__version__} | {torch.cuda.get_device_name(0)}")
    log(f"RUN_TAG {C.RUN_TAG_P4} -> cxrlt_2024/{C.FOLDER}/{C.RUN_TAG_P4}")
    return dict(drive=drive, log=log, device=dev, t0=time.time(), work_dir=WORK_DIR, cache_dir=CACHE_DIR, image_dir=IMAGE_DIR)


def fetch_inputs(ctx):
    '''Tải bảng hộp, metadata, bảng đích 91, kho ảnh 518 (chỉ đúng 1.047 ảnh MS-CXR) và ba bộ checkpoint (Loc ep5, T ep4, C ep4).'''
    from vindr_bench.encoders import files as vb_files
    from vindr_bench.encoders.spec import SPECS
    from .. import tables as T

    drive, log = ctx['drive'], ctx['log']
    p_names, w0 = NB0.fetch_file(drive, NB0._imagenome_places(C0.REGION_LIST[0]), C0.REGION_LIST[1], C0.REGION_LIST[2])
    p_gold, w1 = NB0.fetch_file(drive, NB0._imagenome_places(C0.GOLD_BOX[0]), C0.GOLD_BOX[1], C0.GOLD_BOX[2])
    p_ms, w2 = NB0.fetch_file(drive, [('mydrive', C0.MSCXR_DIR)], C0.MSCXR_FILE[0], C0.MSCXR_FILE[1])
    p_order, w3 = NB0.fetch_file(drive, [('cxrlt', C0.ORDER_PATH[:-1])], C0.ORDER_PATH[-1])
    p_view, w3v = _fetch_optional(drive, [('cxrlt', ())], C.VIEW_RESOLVED_FILE)
    p_meta, w4 = NB0.fetch_file(drive, [('mydrive', C0.META_DIR)], C0.META_FILE)
    p_t91, w5 = NB0.fetch_file(drive, [('cxrlt', C.TARGETS_91_DIR)], C.TARGETS_91_TABLE[0], C.TARGETS_91_TABLE[1])
    p_m91, w6 = _fetch_optional(drive, [('cxrlt', C.TARGETS_91_DIR)], C.TARGETS_91_MANIFEST[0])
    for w in (w0, w1, w2, w3, w3v, w4, w5, w6):
        if w:
            log(f'  tep: {w}')

    # Trọng số ArrE s42 ep5 (Loc ROI chung)
    spec_b = SPECS[C0.ENCODER]
    vb_files.fetch(spec_b, drive, log=log)
    loc_ckpt = vb_files.weights_path(spec_b)
    loc_cfg = vb_files.weights_path(spec_b, 'backbone_ft.pt')

    # Trọng số T và C ep4 EMA
    tc_T = _fetch_tc_branch(drive, 'T')
    tc_C = _fetch_tc_branch(drive, 'C')
    log(f"  T: {tc_T['desc']} | cfg={bool(tc_T['cfg'])} | p_val={bool(tc_T['val_npy'])}")
    log(f"  C: {tc_C['desc']} | cfg={bool(tc_C['cfg'])} | p_val={bool(tc_C['val_npy'])}")

    # Chỉ rút đúng các ảnh MS-CXR (1.047 ảnh train + val + test) từ kho 518
    ms_ids = sorted(set(T.read_mscxr(p_ms)['dicom_id'].tolist()))
    st_img = IM.fetch_images(drive, ms_ids, ctx['image_dir'], log)
    log(f"anh MS-CXR: {st_img['n_can']} can | {st_img['n_co_san']} co san | {st_img['n_lay']} rut tu kho 518 trong {st_img['giay']}s ({st_img['cach']})")

    cfg = dict(
        mscxr_csv=p_ms,
        order_parquet=p_order,
        view_resolved_parquet=p_view,
        metadata_csv=p_meta,
        region_list_txt=p_names,
        gold_csv=p_gold,
        targets91_parquet=p_t91,
        targets91_manifest=p_m91,
        image_dir=ctx['image_dir'],
        cache_dir=ctx['cache_dir'],
        private_dir=os.path.join(ctx['work_dir'], 'private'),
        loc_ckpt=loc_ckpt,
        loc_cfg=loc_cfg,
        t_ckpt=tc_T['ckpt'],
        t_cfg=tc_T['cfg'],
        t_val_pred_npy=tc_T['val_npy'],
        c_ckpt=tc_C['ckpt'],
        c_cfg=tc_C['cfg'],
        c_val_pred_npy=tc_C['val_npy'],
        input_mean=float(spec_b.mean[0]),
        input_std=float(spec_b.std[0]),
        device=ctx['device'],
        check_pinned=True,
    )
    ctx['cfg'] = cfg
    return dict(n_mscxr_images=len(ms_ids), image_fetch=st_img)


def calibrate(ctx):
    out = PR.run_calibrate(ctx['cfg'], out_dir=ctx['work_dir'], log=ctx['log'])
    ctx['lock_path'] = out['lock_path']
    ctx['cal'] = out
    return out['lock']['calibration_summary']


def evaluate(ctx):
    assert 'lock_path' in ctx, 'chay calibrate(CTX) truoc de tao protocol.lock.json -> DUNG'
    out = PR.run_evaluate(ctx['cfg'], lock_path=ctx['lock_path'], out_dir=ctx['work_dir'], log=ctx['log'])
    ctx['eval'] = out
    drive = ctx['drive']
    for name in (C.LOCK_FILE, C.SUMMARY_FILE, C.WHOLE_CSV, C.ROI_CSV, C.COVERAGE_CSV):
        src = os.path.join(ctx['work_dir'], name)
        drive['ghi'](name, lambda q, s=src: shutil.copyfile(s, q))
    src_cal = os.path.join(ctx['work_dir'], 'p4_calibration_held_out.json')
    if os.path.exists(src_cal):
        drive['ghi']('p4_calibration_held_out.json', lambda q, s=src_cal: shutil.copyfile(s, q))
    src_pq = out['files']['units_parquet']
    drive['ghi'](C.UNITS_PARQUET, lambda q, s=src_pq: shutil.copyfile(s, q))
    return out['summary']['verdicts']


def sync(ctx):
    ctx['drive']['dong_bo']()
    ctx['log'](f"xong sau {(time.time() - ctx['t0']) / 60:.1f} phut")
