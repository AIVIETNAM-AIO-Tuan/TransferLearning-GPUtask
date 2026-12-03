# -*- coding: utf-8 -*-
"""Ô của notebook G4 `95b_thich_nghi_<hàng>_s<seed>` (Bước 3B / 3C; hàng ∈ D, A, B, C). Mỗi hàm = một ô; trạng thái theo dict CTX; Drive qua khối C0
(ghi cuối + resume `_resume_<RUN_TAG>.pt`).
    C2  setup     thư viện notebook + CỔNG bộ thư viện Ver2 + GPU G4 (như 89r6b / 95a) + hàm resume của khối ghi cuối
    C3  inputs    khoá 2A + khoá 2B của 89r6b_vt_b4v2 + chỉ mục kcb + 2 CSV train -> dựng lại khoá 2B (PHẢI = khoá 89r6b) -> khoá 3B/3C; nhãn ảnh, kiểm toán
    C4  backbone  = notebook_probe.backbone của 2B (vt_b4v2 = nguồn: kho ảnh kcb, md5 ghim, cổng nạp, số học bf16) -> bộ chuyển hàng + cổng số tham số
                  + cổng tái lập + vân tay; có tệp resume -> nạp
    C5  smoke     bản sao sâu: vài lô epoch 1 / 2 + kiểm gradient + báo từng nguồn + val / trích 64 ảnh -> đo, dự toán, CỔNG <= 70 % bộ nhớ GPU
    C6  start     A: A0 (tắt ghi ngược, trước thích nghi); mọi hàng: val ở trạng thái xuất phát + báo từng nguồn lúc khởi đầu
    C7  adapt     epoch tiếp theo .. 6 (resume sau mỗi epoch)
    C8  export    encoder epoch 6 + đầu phụ -> 2 tệp .pt (tải lên ở lần lưu resume ngay sau)
    C9  measure   P0 cuối + H0 / H2 mới x seed đầu 42 / 43 / 44 trên đặc trưng export đông cứng (§4.4) + cổng đầu đo độc lập P0
    C10 diagnose  thống kê gate / norm ghi; C: prior fit + 5 chế độ gate (§5.3)
    C11 sync      ghi tệp bàn giao + dong_bo()"""
import os
import shutil
import time

import torch

from vindr_bench.r6 import config as C2
from vindr_bench.r6 import notebook as R6NB
from vindr_bench.r6 import notebook_probe as R6B

from .. import __version__
from .. import adapt_session as ADS
from .. import config as C

RESUME_NAMES = ('luu_resume', 'tim_moi_noi', 'cho_nho', 'khoi_phuc_cho', 'TEN_RESUME')


def setup(arm, seed, ns, log=print):
    '''C2. -> CTX.'''
    from vindr_bench.protocols.chexfound_env import environment as E
    from vindr_bench.protocols.ours import gates as G
    from vindr_bench.protocols.ours import runtime as RT
    import arre_spatial
    import vindr_bench
    assert arm in C.ARMS and int(seed) in C.ADAPT_SEEDS, (arm, seed)
    drive = R6NB.drive_api(ns)
    tag = C.run_tag_adapt(arm, seed)
    assert drive['RUN_TAG'] == tag, f"RUN_TAG {drive['RUN_TAG']!r} != {tag!r} -> DUNG"
    miss = [k for k in RESUME_NAMES if k not in ns]
    assert not miss, f'thieu {miss} cua khoi ghi cuoi trong C0 -> DUNG'
    assert ns['TEN_RESUME'] == f'_resume_{tag}.pt', ns['TEN_RESUME']
    mt = E.install_notebook_packages(min_free_gb=15)
    v = G.versions()
    lib_ok, lib_diff = G.library_gate(v)
    gpu = G.gpu_info()
    device, amp = RT.device_and_amp()
    log(f"95b {C.ARM_NAME[arm]} s{seed} | arre_spatial {__version__} ({C.SCHEMA_VERSION}, buoc {C.STEP_ADAPT}) @ {str(getattr(arre_spatial, 'GOI_SHA', '?'))[:12]} | "
        f"vindr_bench {vindr_bench.__version__} @ {str(getattr(vindr_bench, 'GOI_SHA', '?'))[:12]} | Python {v['python']} | torch {v['torch']} (CUDA {v['cuda']}) | "
        f"transformers {v['transformers']} | timm {v['timm']} | GPU {gpu['ten']} {gpu['tong_gib'] or 0:.0f} GiB | autocast {str(amp).replace('torch.', '')} | "
        f"dia trong {mt['dia_trong_gb'] or 0:.0f} GB")
    assert lib_ok, f'bo thu vien KHAC bo da chot cua Ver2 {G.VER2_LIBS}: {lib_diff} -> DUNG, gui Claude dong tren'
    assert device == 'cuda' and G.gpu_gate(gpu), f"GPU {gpu['ten']!r} khong phai G4 ({G.GPU_MARK}) -> Runtime > Change runtime type > G4"
    return dict(arm=arm, seed=int(seed), encoder=C.SOURCE_ENCODER, drive=drive, resume={k: ns[k] for k in RESUME_NAMES}, device=device, amp=amp, log=log,
                t0=time.time(), work_dir=R6B._work_dir(tag), anh_dir=f'/content/vd518_{C2.STORE}', moi_truong=dict(thu_vien=v, gpu=gpu, pip=mt),
                goi=dict(arre_spatial=dict(phien_ban=__version__, sha=getattr(arre_spatial, 'GOI_SHA', None)),
                         vindr_bench=dict(phien_ban=vindr_bench.__version__, sha=getattr(vindr_bench, 'GOI_SHA', None))))


def _save_fn(ctx):
    r = ctx['resume']
    return lambda state: r['luu_resume'](lambda q: torch.save(dict(state, cho=r['cho_nho']()), q))


def inputs(ctx, download_fn=None):
    '''C3. Khoá 2A + khoá 2B của 89r6b_vt_b4v2 + chỉ mục + CSV train -> phiên 3B/3C.'''
    import json
    drive, log = ctx['drive'], ctx['log']
    parent = R6B._load_parent_lock(drive)
    p = R6B.fetch_run_file(drive, C2.run_tag_probe(C.SOURCE_ENCODER), C2.PROBE_LOCK_JSON)
    with open(p, encoding='utf-8') as f:
        lock89 = json.load(f)
    R6NB.fetch_inputs(ctx, download_fn=download_fn, fetch_sample_tar=False)
    S = ADS.open_session(ctx['cfg'], parent, lock89, ctx['arm'], ctx['seed'], log=log)
    ctx['S'] = S
    return dict(khoa_2b=S['probe_lock']['lock_sha256'][:12], khoa=S['adapt_lock']['lock_sha256'][:12])


def backbone(ctx):
    '''C4. Lớp bọc nguồn (2B) -> bộ chuyển + cổng; tệp resume có sẵn -> nạp.'''
    R6B.backbone(ctx)
    S = ctx['S']
    S['device'], S['amp'] = ctx['device'], ctx['amp']
    out = ADS.build(S)
    r = ctx['resume']
    p = r['tim_moi_noi'](r['TEN_RESUME'])
    out['resume_epoch'] = 0
    if p:
        done, cho = ADS.resume(S, p)
        r['khoi_phuc_cho'](cho)
        out['resume_epoch'] = done
    else:
        ctx['log'](f"khong co {r['TEN_RESUME']} -> bat dau tu epoch 1")
    return out


def smoke(ctx):
    return ADS.smoke(ctx['S'])


def start(ctx):
    '''C6. A: A0; mọi hàng: trạng thái xuất phát (bỏ qua phần đã có trong tệp resume).'''
    return ADS.start(ctx['S'], save_fn=_save_fn(ctx))


def adapt(ctx):
    '''C7. Thích nghi tới epoch 6; lưu resume sau mỗi epoch.'''
    v = ADS.adapt(ctx['S'], save_fn=_save_fn(ctx))
    T_ = ctx['S']['T']
    ctx['log'](f"thich nghi xong {T_.epoch_done} / {C.ADAPT_EPOCHS} epoch | phien nay {ctx['S']['timing']['adapt_session_s'] / 60:.1f} phut | GPU dinh "
               f"{ctx['S']['memory']['peak_after_adapt_gib']:.1f} GiB")
    return dict(epoch_done=T_.epoch_done, val_moi=v is not None)


def export(ctx):
    '''C8. Hai tệp .pt -> ghi() + lưu resume (tệp lớn tải lên ngay ở lần lưu này).'''
    S, d = ctx['S'], ctx['drive']
    out = os.path.join(ctx['work_dir'], 'export')
    names, rec = ADS.export(S, out)
    for f in names:
        d['ghi'](f, lambda q, s=os.path.join(out, f): shutil.copyfile(s, q))
    _save_fn(ctx)(S['T'].state(S['adapt_lock']['lock_sha256']))
    ctx['export_files'] = names
    return rec


def measure(ctx):
    S = ctx['S']
    m = ADS.measure(S, save_fn=_save_fn(ctx))
    return {k: (r.get('final') or {}).get('ap50_ignore_on') for k, r in m['extra']['runs'].items()}


def diagnose(ctx):
    d = ADS.diagnose(ctx['S'])
    return dict(gate=len(d['gate']), write=len(d['write']), modes=len(d['modes']))


def sync(ctx):
    '''C11. Ghi tệp bàn giao (một lần, lúc cuối) + dong_bo().'''
    S, d, log = ctx['S'], ctx['drive'], ctx['log']
    env = dict(moi_truong=ctx.get('moi_truong'), goi=ctx.get('goi'), cong=ctx.get('cong'))
    out = os.path.join(ctx['work_dir'], 'out')
    files = ADS.write_outputs(S, out, env=env)
    for f in files:
        d['ghi'](f, lambda q, s=os.path.join(out, f): shutil.copyfile(s, q))
    ok = d['dong_bo']()
    on = d['ten_tren_drive']()
    want = set(files) | set(ctx.get('export_files') or (C.ENCODER_PT, C.AUX_HEADS_PT))
    du = want <= set(on) if on else False
    tag = C.run_tag_adapt(S['arm'], S['seed'])
    log(f"C11: {len(files)} tep + 2 tep export -> cxrlt_2024/{C.FOLDER}/{tag} | dong_bo {'DU' if ok else 'CHUA DU'} | tep tren Drive {'DU' if du else 'THIEU'} | "
        f"tong {(time.time() - ctx['t0']) / 60:.1f} phut" + (' -> gui Claude output C2-C11; roi chay 95c (chep sang corntoun1505)' if ok and du else
                                                             ' | KHONG tat runtime; chay lai C11'))
    return dict(dong_bo=ok, du_tep=du, tep=sorted(want))
