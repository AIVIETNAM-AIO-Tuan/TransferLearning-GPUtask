# -*- coding: utf-8 -*-
"""Ô của notebook G4 `95a_doc_<encoder>` (Bước 3A §3.2; encoder ∈ vt_mot_chieu, vt_b4v2). Mỗi hàm = một ô; trạng thái theo dict CTX; Drive qua khối C0.
    C2 setup     thư viện notebook + CỔNG bộ thư viện Ver2 + GPU G4 (như 89r6b)
    C3 inputs    khoá 2A (89r6a) + khoá 2B / manifest / đầu đã lưu / val_final của lượt 89r6b cùng encoder + chỉ mục kcb + 2 CSV train ->
                 dựng lại khoá 2B (phải = khoá 89r6b) -> khoá 3A, đích đồng thuận fit / val (không đọc hộp test)
    C4 backbone  = notebook_probe.backbone của 2B (kho ảnh kcb, trọng số md5 ghim, lớp bọc, cổng nạp, số học bf16)
    C5 smoke     1 epoch mỗi đầu trên tập con: tốc độ, đỉnh bộ nhớ, dự toán, CỔNG <= 70 % + số tham số
    C6 features  đặc trưng patch fit + val (15.000 ảnh, float16 trên GPU) + cổng mặt nạ ô ứng viên
    C7 train     H0 / H1 / H2 x seed 42 / 43 / 44, 10 epoch, đầu = TB trọng số epoch 6–10
    C8 val       đầu TB trên val + đối chiếu H0 với 89r6b (báo cáo)
    C9 sync      ghi tệp bàn giao + dong_bo()"""
import json
import os
import shutil
import time

import pandas as pd

from vindr_bench.r6 import config as C2
from vindr_bench.r6 import notebook as R6NB
from vindr_bench.r6 import notebook_probe as R6B
from vindr_bench.r6 import probe_run as PRUN

from .. import __version__
from .. import config as C
from .. import session as SES


def setup(encoder, ns, log=print):
    '''C2. -> CTX.'''
    from vindr_bench.protocols.chexfound_env import environment as E
    from vindr_bench.protocols.ours import gates as G
    from vindr_bench.protocols.ours import runtime as RT
    import arre_spatial
    import vindr_bench
    assert encoder in C.READER_ENCODERS, f'{encoder!r} khong thuoc cap 3A {C.READER_ENCODERS} -> DUNG'
    drive = R6NB.drive_api(ns)
    assert drive['RUN_TAG'] == C.run_tag_reader(encoder), f"RUN_TAG {drive['RUN_TAG']!r} != {C.run_tag_reader(encoder)!r} -> DUNG"
    mt = E.install_notebook_packages(min_free_gb=15)
    v = G.versions()
    lib_ok, lib_diff = G.library_gate(v)
    gpu = G.gpu_info()
    device, amp = RT.device_and_amp()
    log(f"95a {encoder} | arre_spatial {__version__} ({C.SCHEMA_VERSION}, buoc {C.STEP}) @ {str(getattr(arre_spatial, 'GOI_SHA', '?'))[:12]} | vindr_bench "
        f"{vindr_bench.__version__} @ {str(getattr(vindr_bench, 'GOI_SHA', '?'))[:12]} | Python {v['python']} | torch {v['torch']} (CUDA {v['cuda']}) | "
        f"transformers {v['transformers']} | timm {v['timm']} | GPU {gpu['ten']} {gpu['tong_gib'] or 0:.0f} GiB | autocast {str(amp).replace('torch.', '')} | "
        f"dia trong {mt['dia_trong_gb'] or 0:.0f} GB")
    assert lib_ok, f'bo thu vien KHAC bo da chot cua Ver2 {G.VER2_LIBS}: {lib_diff} -> DUNG, gui Claude dong tren'
    assert device == 'cuda' and G.gpu_gate(gpu), f"GPU {gpu['ten']!r} khong phai G4 ({G.GPU_MARK}) -> Runtime > Change runtime type > G4"
    return dict(encoder=encoder, drive=drive, device=device, amp=amp, log=log, t0=time.time(), work_dir=R6B._work_dir(f'r95a_doc_{encoder}'),
                anh_dir=f'/content/vd518_{C2.STORE}', moi_truong=dict(thu_vien=v, gpu=gpu, pip=mt),
                goi=dict(arre_spatial=dict(phien_ban=__version__, sha=getattr(arre_spatial, 'GOI_SHA', None)),
                         vindr_bench=dict(phien_ban=vindr_bench.__version__, sha=getattr(vindr_bench, 'GOI_SHA', None))))


def inputs(ctx, download_fn=None):
    '''C3. Khoá 2A + tệp của lượt 89r6b cùng encoder + chỉ mục + CSV train -> phiên 3A.'''
    drive, log, enc = ctx['drive'], ctx['log'], ctx['encoder']
    parent = R6B._load_parent_lock(drive)
    tag89 = C2.run_tag_probe(enc)
    p = {f: R6B.fetch_run_file(drive, tag89, f) for f in (C2.PROBE_LOCK_JSON, C2.PROBE_MANIFEST_JSON, C2.HEADS_NPZ, C2.VAL_FINAL_CSV)}
    with open(p[C2.PROBE_LOCK_JSON], encoding='utf-8') as f:
        lock89 = json.load(f)
    with open(p[C2.PROBE_MANIFEST_JSON], encoding='utf-8') as f:
        man89 = json.load(f)
    R6NB.fetch_inputs(ctx, download_fn=download_fn, fetch_sample_tar=False)
    S = SES.open_session(ctx['cfg'], parent, lock89, enc, log=log)
    S['ref89'] = dict(heads=PRUN.load_heads(p[C2.HEADS_NPZ]), val_final=pd.read_csv(p[C2.VAL_FINAL_CSV]), manifest=man89)
    ctx['S'] = S
    ps = S['inp']['primary_summary']
    log(f"  so ca: fit {len(S['inp']['fit_ids']):,} phim ({ps['fit_pos_images']} phim duong, {ps['fit_fused_instances']} o, {ps['fit_pos_cells']} o duong tren "
        f"luoi) | val {len(S['inp']['val_ids']):,} phim ({ps['val_pos_images']} phim duong, {ps['val_fused_instances']} o) | pos_weight "
        f"{S['inp']['consensus']['pos_weight']:,.1f} | dau doi chieu: {sorted(S['ref89']['heads'])} cua {tag89}")
    return dict(khoa_2b=S['probe_lock']['lock_sha256'][:12], khoa_3a=S['lock']['lock_sha256'][:12])


def backbone(ctx):
    '''C4. = notebook_probe.backbone của 2B (gắn lớp bọc vào phiên 3A).'''
    return R6B.backbone(ctx)


def smoke(ctx):
    return SES.smoke(ctx['S'])


def features(ctx):
    return SES.extract_fitval(ctx['S'])


def train(ctx):
    return SES.train_all(ctx['S'])


def val(ctx):
    return SES.val_report(ctx['S'])


def sync(ctx):
    '''C9. Ghi tệp bàn giao (một lần, lúc cuối) + dong_bo().'''
    S, d, log = ctx['S'], ctx['drive'], ctx['log']
    env = dict(moi_truong=ctx.get('moi_truong'), goi=ctx.get('goi'), cong=ctx.get('cong'))
    out = os.path.join(ctx['work_dir'], 'out')
    files = SES.write_outputs(S, out, env=env)
    for f in files:
        d['ghi'](f, lambda q, s=os.path.join(out, f): shutil.copyfile(s, q))
    ok = d['dong_bo']()
    on = d['ten_tren_drive']()
    du = set(files) <= set(on) if on else False
    log(f"C9: {len(files)} tep -> cxrlt_2024/{C.FOLDER}/{C.run_tag_reader(S['encoder'])} | dong_bo {'DU' if ok else 'CHUA DU'} | tep tren Drive "
        f"{'DU' if du else 'THIEU'} | tong {(time.time() - ctx['t0']) / 60:.1f} phut"
        + (' -> gui Claude output C2-C9; roi chay 95c (chep sang corntoun1505)' if ok and du else ' | KHONG tat runtime; chay lai C9'))
    return dict(dong_bo=ok, du_tep=du, tep=files)
