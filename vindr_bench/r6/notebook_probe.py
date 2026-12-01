# -*- coding: utf-8 -*-
"""Ô của các notebook Bước 2B (ArrE R6 §2B + §2C). Mỗi hàm = một ô; trạng thái đi theo dict CTX; mọi việc Drive qua hàm của khối Drive chuẩn ở C0.

Notebook G4 `89r6b_<encoder>` (5 hàng, chạy tuần tự từng encoder):
    C2 setup     thư viện notebook + CỔNG bộ thư viện Ver2 + GPU G4 (= ver2.setup)
    C3 inputs    khoá 2A từ `stage4_nb89/r89r6a_vindr_audit` (DỰNG, hash khớp) + chỉ mục kcb + 2 CSV train -> dựng lại đích, đối chiếu khoá 2A,
                 dựng khoá 2B (trước mọi đặc trưng test)
    C4 backbone  kho ảnh kcb 518 + trọng số (md5 = ghim) + lớp bọc + cổng nạp + số học bf16 so với fp32
    C5 smoke     trích + học thử trên tập con: tốc độ, đỉnh bộ nhớ, dự toán cả lượt, CỔNG <= 70 % bộ nhớ GPU
    C6 features  đặc trưng patch fit + val (15.000 ảnh, float16 trên GPU)
    C7 train     nhánh chính x 3 seed head (+ nhánh từng bác sĩ x 3 seed cho cặp chính), 10 epoch, head = TB trọng số epoch 6–10
    C8 val       head trung bình trên val (CHỈ theo dõi: AP50 ignore bật / tắt, detection bị ignore) + cổng ổn định
    C9 test      đặc trưng 3.000 ảnh test + dự đoán (KHÔNG mở hộp test)
    C10 sync     ghi tệp bàn giao + dong_bo()
Notebook CPU `89r6b_danh_gia` (sau khi đủ 5 lượt):
    C2 setup_eval · C3 inputs_eval (5 lượt + chỉ mục + 2 CSV test, sha256 = SUMS) · C4 evaluate_eval · C5 sync_eval"""
import os
import re
import shutil
import tempfile
import time

from .. import __version__
from ..data import vindr as V
from . import config as C
from . import notebook as R6NB

DRIVE_NAMES = R6NB.DRIVE_NAMES


def _colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def _work_dir(name):
    d = f'/content/{name}' if _colab() else tempfile.mkdtemp(prefix=f'{name}_')
    os.makedirs(d, exist_ok=True)
    return d


def fetch_run_file(drive, run_tag, fname):
    '''Tệp `fname` trong cxrlt_2024/stage4_nb89/<run_tag> -> đường dẫn cục bộ; thiếu / nhiều bản nội dung khác -> dừng.'''
    kk = drive['kiem_ke']((C.FOLDER, run_tag), mau=re.escape(fname))[1]
    v = kk.get(fname)
    assert v, f'thieu {fname} trong cxrlt_2024/{C.FOLDER}/{run_tag} -> chay luot do truoc. DUNG'
    assert not drive['xung_dot'](v), f'{fname}: {len(v)} ban NOI DUNG KHAC trong {run_tag} -> DUNG (khong biet ban nao dung)'
    return drive['tai'](v[0])


def _load_parent_lock(drive):
    import json
    p = fetch_run_file(drive, C.RUN_TAG_AUDIT, C.PROTOCOL_LOCK_JSON)
    with open(p, encoding='utf-8') as f:
        return json.load(f)


# ================================================================================================ notebook G4 89r6b_<encoder>

def setup(encoder, ns, log=print):
    '''C2. Như ver2.setup: cài thư viện notebook, CỔNG bộ thư viện đã chốt của Ver2, GPU G4. -> CTX.'''
    from ..protocols.chexfound_env import environment as E
    from ..protocols.ours import gates as G
    from ..protocols.ours import runtime as RT
    import vindr_bench
    assert encoder in C.PROBE_ENCODERS, f'{encoder!r} khong thuoc 5 hang 2B {C.PROBE_ENCODERS} -> DUNG'
    drive = R6NB.drive_api(ns)
    assert drive['RUN_TAG'] == C.run_tag_probe(encoder), f"RUN_TAG {drive['RUN_TAG']!r} != {C.run_tag_probe(encoder)!r} -> DUNG"
    mt = E.install_notebook_packages(min_free_gb=15)
    v = G.versions()
    lib_ok, lib_diff = G.library_gate(v)
    gpu = G.gpu_info()
    device, amp = RT.device_and_amp()
    log(f"89r6b {encoder} | vindr_bench {__version__} ({C.SCHEMA_VERSION_2B}) @ {str(getattr(vindr_bench, 'GOI_SHA', '?'))[:12]} | Python {v['python']} | "
        f"torch {v['torch']} (CUDA {v['cuda']}) | transformers {v['transformers']} | timm {v['timm']} | GPU {gpu['ten']} {gpu['tong_gib'] or 0:.0f} GiB | "
        f"autocast {str(amp).replace('torch.', '')} | dia trong {mt['dia_trong_gb'] or 0:.0f} GB")
    assert lib_ok, f'bo thu vien KHAC bo da chot cua Ver2 {G.VER2_LIBS}: {lib_diff} -> DUNG, gui Claude dong tren'
    assert device == 'cuda' and G.gpu_gate(gpu), f"GPU {gpu['ten']!r} khong phai G4 ({G.GPU_MARK}) -> Runtime > Change runtime type > G4"
    return dict(encoder=encoder, drive=drive, device=device, amp=amp, log=log, t0=time.time(), work_dir=_work_dir(f'r6b_{encoder}'),
                anh_dir=f'/content/vd518_{C.STORE}', moi_truong=dict(thu_vien=v, gpu=gpu, pip=mt),
                goi=dict(phien_ban=__version__, sha=getattr(vindr_bench, 'GOI_SHA', None)))


def inputs(ctx, download_fn=None):
    '''C3. Khoá 2A + chỉ mục + CSV train -> phiên 2B (đích đối chiếu khoá 2A, khoá 2B).'''
    from . import probe_run as PRUN
    drive, log = ctx['drive'], ctx['log']
    parent = _load_parent_lock(drive)
    R6NB.fetch_inputs(ctx, download_fn=download_fn, fetch_sample_tar=False)
    ctx['S'] = PRUN.open_session(ctx['cfg'], parent, ctx['encoder'], log=log)
    st = ctx['S']['inp']['stats']
    cf, cv = st['consensus']['fit'], st['consensus']['val']
    log(f"ignore (§2C.1): fit {cf['ignore_cells']:,} o = {cf['ignore_fraction_of_candidates']:.3%} o ung vien; rieng {cf['n_images_with_any_box']} phim co hop: "
        f"{cf['ignore_fraction_images_with_box']:.2%} | val {cv['ignore_cells']:,} o = {cv['ignore_fraction_of_candidates']:.3%}; rieng "
        f"{cv['n_images_with_any_box']} phim co hop: {cv['ignore_fraction_images_with_box']:.2%} | singleton fit theo co: "
        + ', '.join(f"{b} {v['n_singletons']} hop" for b, v in cf['singletons_by_size'].items()))
    return dict(khoa_2a=ctx['S']['probe_lock']['parent_lock']['sha256'][:12], khoa_2b=ctx['S']['probe_lock']['lock_sha256'][:12])


def backbone(ctx):
    '''C4. Kho ảnh kcb + trọng số + lớp bọc + cổng nạp + số học (dùng lại các hàm của Ver2).'''
    import torch
    from ..checks import weights as WT
    from ..data import loaders as L
    from ..encoders import ABLATION_ROWS, SPECS
    from ..encoders import files as W
    from ..notebook import ver2 as V2
    from ..protocols.ours import backbone as BB
    from ..protocols.ours import gates as G
    from ..protocols.ours import runtime as RT
    from . import probe_run as PRUN
    d, log, enc_name = ctx['drive'], ctx['log'], ctx['encoder']
    vd = V.load_vindr(d['kiem_ke'], d['tai'], d['xung_dot'], ctx['anh_dir'], store=C.STORE, log=log)
    key_index = {k: i for i, k in enumerate(vd.keys)}
    S = ctx['S']
    inp = S['inp']
    split_ok = (all(vd.split[key_index[k]] == 'train' for k in inp['fit_ids']) and all(vd.split[key_index[k]] == 'val' for k in inp['val_ids'])
                and all(vd.split[key_index[k]] == 'test' for k in inp['test_ids']))
    assert split_ok, 'tach cua kho anh (85) KHAC chi muc r6 -> DUNG'
    spec = SPECS[enc_name]
    tep = W.fetch(spec, d, log=log) if spec.drive_dir else None
    if tep:
        for t in [tep] + list(tep.get('phu') or []):
            log(f"tep tu Drive: {spec.drive_dir}/{t['tep']} | md5 {t['md5']} = ghim | {t['byte']:,} B | {t['so_ban']} ban tren Drive")
    with V2.quiet_hub():
        bb = BB.load(enc_name, ctx['device'], ctx['amp'])
    nap = bb.enc.nap
    log(f"nap trong so {'DAT' if nap['dat'] else 'TRUOT'} | {WT.loading_text(nap)}")
    if enc_name in ABLATION_ROWS:
        log(V2.ablation_text(nap))
    assert nap['dat'], 'nap trong so KHONG dat -> DUNG'
    _, tf_eval = L.build_transforms(bb.spec)
    ds = L.VinDrImages(vd.keys, vd.image_dir, tf_eval)
    x = torch.stack([ds[key_index[k]][0] for k in inp['val_ids'][:16]])
    g = G.numeric_check(bb, x)
    log(G.numeric_text(g))
    assert g['dat'], 'dac trung bf16 HONG NANG so voi fp32 -> DUNG, gui Claude dong tren'
    PRUN.attach(S, bb.enc, ds, key_index, ctx['device'], ctx['amp'], num_workers=RT.default_num_workers())
    ctx['cong'] = dict(nap=dict(dat=nap['dat']), so_hoc=g, tep=tep, encoder=dict(name=spec.name, title=spec.title, arch=spec.arch, weights=spec.weights,
                                                                                    drive_dir=spec.drive_dir, drive_file=spec.drive_file, md5=spec.file_md5),
                       backbone_note=C.BACKBONE_NOTE[enc_name])
    log(f"{spec.title}: {C.BACKBONE_NOTE[enc_name]} | dac trung = get_intermediate_layers(x, 1, return_class_token=False)[0] [B, {C.N_CELLS}, "
        f"{C.FEATURE_DIM}] | kho {C.STORE} {len(vd.keys):,} anh")
    return dict(nap=nap['dat'], so_hoc=g['dat'])


def smoke(ctx):
    from . import probe_run as PRUN
    return PRUN.smoke(ctx['S'])


def features(ctx):
    from . import probe_run as PRUN
    return PRUN.extract_fitval(ctx['S'])


def train(ctx):
    from . import probe_run as PRUN
    return PRUN.train_all(ctx['S'])


def val(ctx):
    from . import probe_run as PRUN
    return PRUN.val_report(ctx['S'])


def test(ctx):
    from . import probe_run as PRUN
    return PRUN.predict_test(ctx['S'])


def sync(ctx):
    '''C10. Ghi tệp bàn giao (một lần, lúc cuối) + dong_bo().'''
    from . import probe_run as PRUN
    S, d, log = ctx['S'], ctx['drive'], ctx['log']
    env = dict(moi_truong=ctx.get('moi_truong'), goi=ctx.get('goi'), cong=ctx.get('cong'))
    out = os.path.join(ctx['work_dir'], 'out')
    files = PRUN.write_outputs(S, out, env=env)
    for f in files:
        d['ghi'](f, lambda q, s=os.path.join(out, f): shutil.copyfile(s, q))
    ok = d['dong_bo']()
    on = d['ten_tren_drive']()
    du = set(files) <= set(on) if on else False
    log(f"C10: {len(files)} tep -> cxrlt_2024/{C.FOLDER}/{C.run_tag_probe(S['encoder'])} | dong_bo {'DU' if ok else 'CHUA DU'} | tep tren Drive "
        f"{'DU' if du else 'THIEU'} | tong {(time.time() - ctx['t0']) / 60:.1f} phut"
        + (' -> gui Claude output C2-C10; roi chay 89c (chep sang corntoun1505)' if ok and du else ' | KHONG tat runtime; chay lai C10'))
    return dict(dong_bo=ok, du_tep=du, tep=files)


# ================================================================================================ notebook CPU 89r6b_danh_gia

def setup_eval(ns, log=print):
    import vindr_bench
    drive = R6NB.drive_api(ns)
    assert drive['RUN_TAG'] == C.RUN_TAG_EVAL, f"RUN_TAG {drive['RUN_TAG']!r} != {C.RUN_TAG_EVAL!r} -> DUNG"
    log(f"89r6b cham CPU | vindr_bench {__version__} ({C.SCHEMA_VERSION_2B}) @ {str(getattr(vindr_bench, 'GOI_SHA', '?'))[:12]} | {os.cpu_count()} CPU | "
        f"-> cxrlt_2024/{C.FOLDER}/{C.RUN_TAG_EVAL}")
    return dict(drive=drive, log=log, t0=time.time(), work_dir=_work_dir('r6b_danh_gia'))


def inputs_eval(ctx, download_fn=None):
    '''C3. Khoá 2A + 5 lượt encoder (khoá 2B, manifest, val_final, dự đoán test) + chỉ mục + 2 CSV test (sha256 = SUMS).'''
    drive, log = ctx['drive'], ctx['log']
    ctx['parent_lock'] = _load_parent_lock(drive)
    R6NB.fetch_inputs(ctx, download_fn=download_fn, fetch_sample_tar=False)
    csv = R6NB._fetch_vindr_train_csvs(drive, ctx['work_dir'], log=log, download_fn=download_fn, names=(C.TEST_ANNOT_CSV, C.TEST_LABELS_CSV))
    ctx['cfg']['annotations_test_csv'] = csv[C.TEST_ANNOT_CSV]
    ctx['cfg']['image_labels_test_csv'] = csv[C.TEST_LABELS_CSV]
    run_dirs = {}
    for e in C.PROBE_ENCODERS:
        dst = os.path.join(ctx['work_dir'], 'runs', C.run_tag_probe(e))
        os.makedirs(dst, exist_ok=True)
        for f in (C.PROBE_LOCK_JSON, C.PROBE_MANIFEST_JSON, C.VAL_FINAL_CSV, C.TEST_PRED_NPZ):
            shutil.copyfile(fetch_run_file(drive, C.run_tag_probe(e), f), os.path.join(dst, f))
        run_dirs[e] = dst
    ctx['run_dirs'] = run_dirs
    log(f'  5 luot encoder: {list(run_dirs)} (khoa 2B, manifest, val cuoi, du doan test)')
    return dict(n_runs=len(run_dirs))


def evaluate_eval(ctx, n_boot=C.N_BOOT, n_perm=C.SWAP_N_PERM):
    from . import scoring as SC
    out = os.path.join(ctx['work_dir'], 'out')
    res = SC.evaluate_runs(ctx['cfg'], ctx['parent_lock'], ctx['run_dirs'], out, n_boot=n_boot, n_perm=n_perm,
                           check_pinned=bool(ctx['cfg'].get('check_pinned', True)), log=ctx['log'])
    for line in SC.summary_lines(res):
        ctx['log'](line)
    for f in res['files']:
        ctx['drive']['ghi'](f, lambda q, s=os.path.join(out, f): shutil.copyfile(s, q))
    ctx['res'] = res
    return dict(primary=res['paired']['primary']['point'], ci95=res['paired']['primary']['ci95'], files=res['files'])


def sync_eval(ctx):
    ok = ctx['drive']['dong_bo']()
    ctx['log'](f"89r6b_danh_gia dong_bo {'DU' if ok else 'CHUA DU'} sau {(time.time() - ctx['t0']) / 60:.1f} phut")
    return dict(dong_bo=ok)
