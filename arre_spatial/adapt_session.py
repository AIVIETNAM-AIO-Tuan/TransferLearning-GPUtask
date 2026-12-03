# -*- coding: utf-8 -*-
"""Điều phối MỘT lượt G4 của Bước 3B / 3C — một hàng (D / A / B / C) x một seed thích nghi. Không gọi Drive: notebook truyền hàm của khối C0.
    open_session -> (notebook_probe.backbone của 2B gắn lớp bọc vt_b4v2 = NGUỒN) -> build -> smoke -> start -> adapt -> export -> measure -> diagnose
    -> write_outputs
  - open_session: khoá 2A hợp lệ -> dựng lại khoá 2B bằng mã 2B ở commit ghim, PHẢI = khoá của 89r6b_vt_b4v2 -> khoá 3B/3C (hàng, seed) -> đích đồng
    thuận fit / val, nhãn ảnh (cổng đếm = khoá 2A), pos_weight ảnh, lô cố định, kiểm toán dữ liệu (không đọc hộp test, không trích test).
  - build: AdaptedEncoder (chép sâu nguồn) + AuxHeads -> cổng số tham số (= đặc tả) + cổng TÁI LẬP trước can thiệp: D / B / C (u = 0, và C gamma = 1 ở
    u = 1) = đường export của lớp bọc nguồn; A = forward_luong gốc trên bản sao luồng vùng hai_chieu = False. Ngưỡng = độ lệch nền của hai lần chạy
    nguồn liền nhau (CPU / GPU tất định -> phải trùng từng bit). Vân tay khởi tạo (§9.1).
  - smoke: trên BẢN SAO SÂU (trạng thái thật không đổi): vài lô epoch 1 + kiểm gradient + vài lô epoch 2 + báo từng nguồn + val 64 ảnh + trích 64 ảnh;
    đo thời gian / đỉnh bộ nhớ, dự toán cả lượt -> cổng <= 70 % bộ nhớ GPU.
  - start: A -> A0 (vt_b4v2 tắt ghi ngược, trước thích nghi: H0 / H2 x 3 seed đầu); mọi hàng -> Trainer.begin (val ở trạng thái xuất phát).
  - adapt: epoch tiếp theo .. 6, lưu trạng thái resume sau MỖI epoch (save_fn). export: encoder + đầu phụ (tệp .pt).
  - measure: P0 cuối + H0 / H2 mới x 3 seed đầu trên đặc trưng export đông cứng + cổng đầu đo độc lập với P0.
  - diagnose: thống kê gate (A / B / C) + norm ghi (mọi hàng); C: prior fit + 5 chế độ gate (§5.3 mục 5).
Mọi tệp ghi theo chỉ số ảnh; cổng PhysioNet chặn mã ảnh trong JSON / CSV."""
import copy
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch

import vindr_bench
from vindr_bench.encoders import vt as VT
from vindr_bench.r6 import audit as AUD
from vindr_bench.r6 import config as C2
from vindr_bench.r6 import detection as DET
from vindr_bench.r6 import probe as PR
from vindr_bench.r6 import protocol2b as P2
from vindr_bench.r6 import targets as T

from . import __version__
from . import config as C
from . import evaluation as EVA
from . import model as M
from . import protocol as PROT
from . import session as SES
from . import train as TR


# ---------------------------------------------------------------- mở phiên

def _nopos_batches(pos_fit, seed, n_fit):
    '''Số lô không có phim dương (tâm đồng thuận) theo thứ tự lô của từng epoch (§4.3: log, không oversample).'''
    out = {}
    for e in range(1, C.ADAPT_EPOCHS + 1):
        o = PR.epoch_order(seed, e, n_fit)
        out[str(e)] = int(sum(not pos_fit[o[b:b + C.ADAPT_BATCH]].any() for b in range(0, n_fit, C.ADAPT_BATCH)))
    return out


def open_session(cfg, parent_lock, probe_lock_89, arm, seed, log=print):
    assert arm in C.ARMS and int(seed) in C.ADAPT_SEEDS, (arm, seed)
    t0 = time.time()
    P2.verify_parent_lock(parent_lock)
    probe_lock = P2.make_probe_lock(parent_lock, AUD.r6_code_sha256())
    if probe_lock['lock_sha256'] != probe_lock_89.get('lock_sha256'):
        raise PROT.LockError(f"khoa 2B dung lai {probe_lock['lock_sha256'][:12]} != khoa cua luot {C2.run_tag_probe(C.SOURCE_ENCODER)} "
                             f"{str(probe_lock_89.get('lock_sha256'))[:12]} (goi vindr_bench khac commit 89r6b?) -> DUNG")
    P2.verify_probe_lock(probe_lock_89, parent_lock)
    lock = PROT.make_adapt_lock(probe_lock, arm, seed)
    inp = T.build_probe_inputs(cfg, parent_lock, with_per_reader=False, log=log)
    ps, cons = inp['primary_summary'], inp['consensus']
    lab_fit, n_fit_lab = TR.image_labels(cons['fit_cls'], ps, 'fit')
    lab_val, n_val_lab = TR.image_labels(cons['val_cls'], ps, 'val')
    pw_img = TR.image_pos_weight(lab_fit)
    log_rows = TR.log_batch_rows(lab_fit)
    n_fit = len(inp['fit_ids'])
    pos_fit = (cons['fit_cls'] == 1).any(1)
    audit = dict(schema_version=C.SCHEMA_VERSION, step=C.STEP_ADAPT, arm=arm, seed=int(seed), lock_sha256=lock['lock_sha256'],
                 common_sha256=lock['common_sha256'], split_fingerprints=inp['fingerprints'], primary_summary=ps,
                 image_labels=dict(fit=n_fit_lab, val=n_val_lab, rule=C.ADAPT_CONVENTIONS['image_label'], gate='so dem = audit_primary_summary cua khoa 2A: DAT'),
                 pos_weight=dict(image=pw_img, cell=float(cons['pos_weight'])),
                 log_batches=dict(n=len(log_rows), per_batch=[dict(duong=int((lab_fit[r] == 1).sum()), am_sach=int((lab_fit[r] == 0).sum())) for r in log_rows],
                                  rule=C.ADAPT_CONVENTIONS['log_batches']),
                 batches=dict(batch=C.ADAPT_BATCH, steps_per_epoch=int(math.ceil(n_fit / C.ADAPT_BATCH)), without_pos_center=_nopos_batches(pos_fit, seed, n_fit),
                              order='probe.epoch_order(seed thich nghi, epoch, n_fit) cua 2B; khong oversample'),
                 target_stats=inp.get('stats'), augment=False, test_used=False)
    log(f"khoa 2A {probe_lock['parent_lock']['sha256'][:12]} -> khoa 2B {probe_lock['lock_sha256'][:12]} (= luot {C2.run_tag_probe(C.SOURCE_ENCODER)}) -> khoa "
        f"3B/3C {lock['lock_sha256'][:12]} (phan chung {lock['common_sha256'][:12]}) | hang {C.ARM_NAME[arm]}, seed thich nghi {seed} | chi val (khong test)")
    log(f"  nhan anh fit: {n_fit_lab['pos']} duong / {n_fit_lab['clean_neg']} am sach / {n_fit_lab['singleton_only']} chi singleton (unknown, mask khoi loss anh) | "
        f"val: {n_val_lab['pos']} / {n_val_lab['clean_neg']} / {n_val_lab['singleton_only']} | = khoa 2A: DAT | pos_weight anh {pw_img:.2f}, o {cons['pos_weight']:,.1f} | "
        f"lo khong tam duong moi epoch: " + ', '.join(f"e{k} {v}" for k, v in audit['batches']['without_pos_center'].items())
        + f" / {audit['batches']['steps_per_epoch']}")
    return dict(encoder=C.SOURCE_ENCODER, arm=arm, seed=int(seed), cfg=cfg, parent_lock=parent_lock, probe_lock=probe_lock, adapt_lock=lock, inp=inp, log=log,
                lab_fit=lab_fit, lab_val=lab_val, pw_img=pw_img, audit=audit, timing=dict(open_s=time.time() - t0), memory={}, smoke=None)


# ---------------------------------------------------------------- dựng + cổng tái lập

def _maxdiff(a, b):
    return float((a.float() - b.float()).abs().max()) if a.numel() else 0.0


@torch.no_grad()
def parity_gate(S, enc, n=16):
    '''Cổng tái lập trước can thiệp (§5.3 mục 1, §9.2) trên n ảnh val, cùng autocast của phiên. Tham chiếu: D / B / C = get_intermediate_layers của lớp
       bọc NGUỒN (C ở u = 0, và chế độ gamma = 1 ở u = 1); A = forward_luong gốc trên bản sao luồng vùng hai_chieu = False. Ngưỡng = lệch nền giữa hai lần
       chạy tham chiếu liền nhau (0 -> phải trùng từng bit). C thêm: gate CHƯA HỌC ở u = 1 phải làm đầu ra khác (gate có tác động).'''
    src, dev, amp = S['enc'], S['device'], S['amp']
    nfi = len(S['inp']['fit_ids'])
    x = torch.stack([S['ds'][int(i)][0] for i in S['ds_fitval'][nfi:nfi + n]]).to(dev)

    def ref():
        with TR._autocast(dev, amp):
            if enc.arm == 'A':
                lu = copy.deepcopy(src.luong)
                lu.hai_chieu = False
                h = VT.forward_luong(src.model, lu, src.to_native(x), src.neo, 1)[0][0]
                return h[:, 1:], h[:, 0]
            p, c = src.get_intermediate_layers(x, 1, return_class_token=True)[0]
            return p, c

    def got(u, mode=None):
        old_u, old_d = enc.u, enc.diag
        enc.u, enc.diag = float(u), (None if mode is None else dict(mode=mode, prior=None, cand=None))
        try:
            with TR._autocast(dev, amp):
                p, c = enc.get_intermediate_layers(x, 1, return_class_token=True)[0]
        finally:
            enc.u, enc.diag = old_u, old_d
        return p, c

    r1, r2 = ref(), ref()
    nen = max(_maxdiff(r1[0], r2[0]), _maxdiff(r1[1], r2[1]))
    out = dict(n_anh=int(x.shape[0]), nen=nen)
    g0 = got(0.0 if enc.gated else C.U_INFER)
    out['lech'] = max(_maxdiff(g0[0], r1[0]), _maxdiff(g0[1], r1[1]))
    ok = out['lech'] <= nen
    if enc.gated:
        g1 = got(C.U_INFER, 'gamma1')
        out['lech_gamma1_u1'] = max(_maxdiff(g1[0], r1[0]), _maxdiff(g1[1], r1[1]))
        gp = got(C.U_INFER)
        out['lech_gate_chua_hoc_u1'] = _maxdiff(gp[0], r1[0])
        ok = ok and out['lech_gamma1_u1'] <= nen and out['lech_gate_chua_hoc_u1'] > nen
    out['dat'] = bool(ok)
    out['tham_chieu'] = ('forward_luong goc, ban sao luong hai_chieu = False' if enc.arm == 'A' else
                         'get_intermediate_layers cua lop boc nguon (vt_b4v2)') + (', C o u = 0 va gamma = 1 o u = 1' if enc.gated else '')
    return out


def build(S):
    '''Bộ chuyển + đầu phụ + cổng số tham số / tái lập + Trainer. -> S['T'].'''
    log, arm, seed = S['log'], S['arm'], S['seed']
    t0 = time.time()
    enc = M.AdaptedEncoder(S['enc'], arm, seed)
    heads = M.AuxHeads(seed)
    pc = enc.param_counts()
    pc.update(p0=int(sum(p.numel() for p in heads.p0.parameters())), img=int(sum(p.numel() for p in heads.img.parameters())))
    pc_ok = all(pc[k] == v for k, v in C.EXPECTED_TRAINABLE.items())
    n_open = enc.open_encoder(True)
    n_declared = sum(p.numel() for _, p in enc.declared_params())
    enc.open_encoder(False)
    enc.requires_grad_(False)
    open_ok = n_open == n_declared == C.EXPECTED_TRAINABLE['blocks'] + C.EXPECTED_TRAINABLE['layernorm'] + C.EXPECTED_TRAINABLE['luong']
    fp = M.init_fingerprints(enc, heads)
    par = parity_gate(S, enc)
    T_ = TR.Trainer(S, enc, heads, log=log)
    S.update(T=T_, param_counts=pc, init_fingerprints=fp, parity=par)
    S['timing']['build_s'] = time.time() - t0
    log(f"bo chuyen {C.ARM_NAME[arm]}: tham so block 8-11 {pc['blocks']:,} + LN cuoi {pc['layernorm']:,} + luong vung {pc['luong']:,} + gate {pc['gate']:,} + "
        f"P0 {pc['p0']:,} + dau anh {pc['img']:,} ({'= dac ta' if pc_ok else 'KHAC dac ta ' + str(C.EXPECTED_TRAINABLE)}) | mo encoder {n_open:,} tham so "
        f"({'DAT' if open_ok else 'TRUOT'}) | dong cung (embeddings + block 0-7) {pc['frozen']:,}")
    log(f"  cong tai lap ({par['tham_chieu']}, {par['n_anh']} anh val): lech {par['lech']:.2e} / nen hai lan chay {par['nen']:.2e}"
        + (f" | C gamma = 1 o u = 1: lech {par['lech_gamma1_u1']:.2e} | gate chua hoc o u = 1 lam doi dau ra {par['lech_gate_chua_hoc_u1']:.2e}" if enc.gated else '')
        + f" -> {'DAT' if par['dat'] else 'TRUOT'} | van tay khoi tao: " + ', '.join(f'{k} {v[:10]}' for k, v in fp.items()))
    assert pc_ok and open_ok, 'so tham so / danh sach mo gradient KHAC dac ta -> DUNG'
    assert par['dat'], 'cong tai lap TRUOT (bo chuyen khac duong goc truoc can thiep) -> DUNG, gui Claude dong tren'
    return dict(param_counts=pc, parity=par['dat'])


def resume(S, path):
    '''Nạp trạng thái resume (torch.load weights_only) vào Trainer -> epoch đã xong, gói tệp chờ của khối ghi cuối.'''
    st = torch.load(path, map_location='cpu', weights_only=True)
    done = S['T'].load_state(st, S['adapt_lock']['lock_sha256'])
    S['log'](f"resume: {os.path.basename(path)} -> da xong {done} / {C.ADAPT_EPOCHS} epoch" + (f", co {sorted(S['T'].extra)}" if S['T'].extra else ''))
    return done, st.get('cho')


# ---------------------------------------------------------------- chạy thử trên bản sao

def smoke(S, mem_limit=C.MEM_LIMIT, n_steps=6):
    '''Bản sao sâu encoder + đầu phụ (trạng thái thật không đổi): val 64 ảnh, n_steps lô epoch 1, kiểm gradient, n_steps lô epoch 2, báo từng nguồn 1 lô
       cố định, trích 64 ảnh. Đo thời gian / ĐỈNH bộ nhớ -> dự toán cả lượt -> cổng. Số loss / AP ở đây VÔ NGHĨA.'''
    log, dev, T0 = S['log'], S['device'], S['T']
    t0 = time.time()
    if dev == 'cuda':
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base_alloc = torch.cuda.memory_allocated() if dev == 'cuda' else 0
    Ts = TR.Trainer(S, copy.deepcopy(T0.enc), copy.deepcopy(T0.heads), log=lambda *a: None)
    Ts.log_rows = Ts.log_rows[:1]
    tm = {}
    t1 = time.time()
    v = Ts.val_pass(rows=range(min(C.VAL_BATCH, Ts.n_val)))
    tm['val_s_per_img'] = (time.time() - t1) / max(1, len(v['rows']))
    rows = {}
    for e in (1, 2):
        if e == 2:
            Ts.grad_checks()
        t1 = time.time()
        rows[e] = Ts.train_epoch(e, limit=n_steps)
        tm[f'step_s_epoch{e}'] = (time.time() - t1) / n_steps
        Ts.enc.open_encoder(False)
    t1 = time.time()
    Ts.source_report('chay_thu', 0.5)
    tm['source_s_per_batch'] = time.time() - t1
    t1 = time.time()
    feats, st = PR.extract_patch_features(Ts.enc, S['ds'], S['ds_fitval'][:C.VAL_BATCH], dev, S['amp'], num_workers=S['nw'])
    tm['extract_img_per_s'] = C.VAL_BATCH / max(1e-9, time.time() - t1)
    del feats
    finite = bool(Ts.finite and all(math.isfinite(r['train_total']) for r in rows.values()))
    grad = Ts.checks.get('grad_epoch2')
    peak = torch.cuda.max_memory_allocated() if dev == 'cuda' else 0
    total = torch.cuda.get_device_properties(0).total_memory if dev == 'cuda' else 0
    del Ts, v
    if dev == 'cuda':
        torch.cuda.synchronize(); torch.cuda.empty_cache()
    resident = torch.cuda.memory_allocated() if dev == 'cuda' else 0
    n_tr = sum(p.numel() for p in T0._groups()['blocks'] + T0._groups()['layernorm'] + T0._groups()['luong'] + T0._groups()['gate']
               + T0._groups()['p0'] + T0._groups()['img'])
    opt_b = 2 * 4 * n_tr                                       # AdamW: exp_avg + exp_avg_sq float32 cho mọi tham số học (trước bước đầu chưa cấp)
    inp = S['inp']
    n_all = len(inp['fit_ids']) + len(inp['val_ids'])
    store_b = n_all * C.N_CELLS * C.FEATURE_DIM * 2
    val_b = len(inp['val_ids']) * C.N_CELLS * C.FEATURE_DIM * 2
    tgt_b = sum(inp['consensus'][k].nbytes for k in ('fit_cls', 'fit_reg', 'val_cls', 'val_reg'))
    need_train = peak                                          # cận trên: đỉnh lúc thử = bản gốc + BẢN SAO (mô hình + AdamW đã cấp) + kích hoạt
    need_measure = resident + opt_b + store_b + tgt_b + n_all * C.N_CELLS + SES.chunk_bytes() + (2 * val_b if S['arm'] == 'C' else 0)
    need = max(need_train, need_measure)
    frac = need / total if total else 0.0
    steps = int(math.ceil(len(inp['fit_ids']) / C.ADAPT_BATCH))
    n_val = len(inp['val_ids'])
    est = dict(epoch1_min=steps * tm['step_s_epoch1'] / 60, epoch_open_min=steps * tm['step_s_epoch2'] / 60, val_min=n_val * tm['val_s_per_img'] / 60,
               source_min=C.LOG_BATCHES * tm['source_s_per_batch'] / 60, extract_min=n_all / tm['extract_img_per_s'] / 60)
    n_val_pass = C.ADAPT_EPOCHS + 1 + (1 if S['arm'] == 'A' else 0) + (len(C.GATE_MODES) if S['arm'] == 'C' else 0)
    est['adapt_total_min'] = (est['epoch1_min'] + (C.ADAPT_EPOCHS - 1) * est['epoch_open_min'] + n_val_pass * est['val_min']
                              + (C.ADAPT_EPOCHS + 1) * est['source_min'] + (est['extract_min'] * len(inp['fit_ids']) / n_all if S['arm'] == 'C' else 0.0))
    ok_mem = (dev != 'cuda') or frac <= mem_limit
    S['smoke'] = sm = dict(dat=bool(finite and ok_mem), finite=finite, mem_ok=ok_mem, peak_gib=peak / 2 ** 30, total_gib=total / 2 ** 30,
                           base_alloc_gib=base_alloc / 2 ** 30, resident_gib=resident / 2 ** 30, opt_state_gib=opt_b / 2 ** 30, store_gib=store_b / 2 ** 30,
                           need_train_gib=need_train / 2 ** 30, need_measure_gib=need_measure / 2 ** 30, projected_fraction=frac, timing=tm, estimate=est,
                           n_steps=n_steps, minutes=(time.time() - t0) / 60, extract_stats=st, grad=grad)
    log(f"chay thu tren BAN SAO {'DAT' if sm['dat'] else 'TRUOT'} ({sm['minutes']:.1f} phut; {n_steps} lo epoch 1 + kiem gradient + {n_steps} lo epoch 2 + bao "
        f"tung nguon 1 lo + val {C.VAL_BATCH} anh + trich {C.VAL_BATCH} anh; so loss VO NGHIA) | loss {'huu han' if finite else 'KHONG HUU HAN'} | do: "
        f"buoc epoch 1 {tm['step_s_epoch1']:.2f} s, epoch 2 {tm['step_s_epoch2']:.2f} s (lo {C.ADAPT_BATCH}, gom khoi dong bo nap), val "
        f"{1000 * tm['val_s_per_img']:.1f} ms/anh, bao tung nguon {tm['source_s_per_batch']:.1f} s/lo, trich {tm['extract_img_per_s']:.0f} anh/s")
    log(f"  GPU: hoc = dinh luc thu {sm['peak_gib']:.1f} GiB (ban goc + ban sao + AdamW ban sao + kich hoat lo {C.ADAPT_BATCH}; can tren) | do sau thich "
        f"nghi: thuong tru {sm['resident_gib']:.1f} + AdamW + kho dac trung {sm['store_gib']:.1f} + dich / khuc = {sm['need_measure_gib']:.1f} GiB | max "
        f"{need / 2 ** 30:.1f} / {sm['total_gib']:.1f} GiB ({frac:.0%}, nguong {mem_limit:.0%}: {'DAT' if ok_mem else 'TRUOT'})")
    log(f"  du toan tu so do (chua do o co that): epoch 1 {est['epoch1_min']:.1f} phut, epoch mo encoder {est['epoch_open_min']:.1f} phut x "
        f"{C.ADAPT_EPOCHS - 1}, val {est['val_min']:.1f} phut x {n_val_pass}, bao tung nguon {est['source_min']:.1f} phut x {C.ADAPT_EPOCHS + 1} -> thich nghi "
        f"~{est['adapt_total_min']:.0f} phut; trich dac trung do {est['extract_min']:.1f} phut / lan; hoc 6 dau do (H0 / H2 x 3 seed): CHUA DO o luot nay")
    assert sm['dat'], f"chay thu TRUOT ({'khong huu han' if not finite else 'vuot nguong bo nho'}) -> DUNG truoc luot day du, gui Claude dong tren"
    return sm


# ---------------------------------------------------------------- xuất phát, thích nghi, export

def _pack(preds, ids):
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in DET.pack_predictions(preds, ids).items()}


def _unpack(packed, ids):
    return DET.unpack_predictions({k: v.numpy() for k, v in packed.items()}, ids)


def _measure_extra(measure):
    '''Phép đo -> phần lưu qua resume (bản ghi lượt + trọng số đầu TB + dự đoán val đóng gói).'''
    return dict(runs={k: EVA.run_record(r) for k, r in measure['runs'].items()},
                avg_state={k: {n: torch.from_numpy(np.ascontiguousarray(a)) for n, a in r['avg_state'].items()} for k, r in measure['runs'].items()
                           if r.get('avg_state') is not None},
                preds=None, feature_stats=measure['feature_stats'], timing=measure['timing'])


def start(S, save_fn=None):
    '''A: A0 (encoder nguồn tắt ghi ngược, trước thích nghi) nếu chưa có; mọi hàng: Trainer.begin nếu chưa có trạng thái xuất phát. save_fn(state) sau mỗi phần.'''
    T_, log, inp = S['T'], S['log'], S['inp']
    out = {}
    if S['arm'] == 'A' and 'A0' not in T_.extra:
        log(f"A0: {C.SOURCE_ENCODER} dong cung, TAT ghi nguoc, TRUOC thich nghi -> H0 / H2 x seed {list(C.HEAD_SEEDS)} (diem xuat phat cua hang A)")
        enc0 = M.AdaptedEncoder(S['enc'], 'A', S['seed'])
        if M.tensors_sha256(enc0.model.state_dict().items()) != S['init_fingerprints']['backbone']:
            raise TR.AdaptError('A0: backbone khac van tay khoi tao -> DUNG')
        m0 = EVA.probe_frozen(S, enc0, EVA.STAGE_A0)
        del enc0
        ex = _measure_extra(m0)
        ex['preds'] = _pack(m0['preds'], inp['val_ids'])
        T_.extra['A0'] = ex
        out['A0'] = {k: (r.get('final') or {}).get('ap50_ignore_on') for k, r in m0['runs'].items()}
        if save_fn:
            save_fn(T_.state(S['adapt_lock']['lock_sha256']))
        if S['device'] == 'cuda':
            torch.cuda.empty_cache()
    if T_.start is None:
        row = T_.begin()
        out['xuat_phat'] = row
        log(f"  trang thai xuat phat (u = 0, truoc epoch 1): val AP50 P0 khoi tao {row['val_p0_ap50']:.3f} (VO NGHIA), AUROC anh {row['val_img_auroc']:.3f} | ghi / h "
            f"tang 11 {row['ghi_sau_tran_tb_tang11']:.4f}, cham tran {row['cham_tran_tang11']:.0%} | {row['seconds_val']:.0f} s")
        if save_fn:
            save_fn(T_.state(S['adapt_lock']['lock_sha256']))
    return out


def adapt(S, save_fn=None):
    '''Epoch epoch_done + 1 .. 6; trạng thái resume sau MỖI epoch. -> lượt val cuối (epoch cuối chạy trong phiên này) | None.'''
    T_ = S['T']
    t0 = time.time()
    v = None
    for e in range(T_.epoch_done + 1, C.ADAPT_EPOCHS + 1):
        _, v = T_.run_epoch(e)
        if save_fn:
            save_fn(T_.state(S['adapt_lock']['lock_sha256']))
    S['v_last'] = v
    S['timing']['adapt_session_s'] = time.time() - t0
    S['memory']['peak_after_adapt_gib'] = TR._gpu_peak() / 2 ** 30
    return v


def export(S, out_dir):
    '''§4.3 mục 5: encoder epoch 6 + đầu phụ -> hai tệp .pt (local). -> (tên tệp, bản ghi export).'''
    os.makedirs(out_dir, exist_ok=True)
    enc_d, aux_d = S['T'].export(S['adapt_lock']['lock_sha256'], PROT.source_block())
    files = {}
    for name, obj in ((C.ENCODER_PT, enc_d), (C.AUX_HEADS_PT, aux_d)):
        p = os.path.join(out_dir, name)
        torch.save(obj, p)
        back = torch.load(p, map_location='cpu', weights_only=True)
        files[name] = os.path.getsize(p)
        if name == C.ENCODER_PT and M.tensors_sha256(back['state'].items()) != enc_d['state_sha256']:
            raise TR.AdaptError('export encoder: nap lai KHAC ban luu -> DUNG')
    S['export'] = dict(epoch=enc_d['epoch'], state_sha256=enc_d['state_sha256'], p0_sha256=aux_d['p0_sha256'], frozen_sha256=enc_d['frozen_sha256'],
                       bytes=files, u_infer=enc_d['u_infer'], write_mode=enc_d['write_mode'])
    S['log'](f"export epoch {enc_d['epoch']}: {C.ENCODER_PT} {files[C.ENCODER_PT] / 2 ** 20:.0f} MB (block 8-11 + LN cuoi + luong + gate; phan dong cung = tep nguon "
             f"md5 ghim) | {C.AUX_HEADS_PT} (P0 + dau anh, rieng) | nap lai weights_only = ban luu: DAT")
    return list(files), S['export']


# ---------------------------------------------------------------- đo + chẩn đoán

def measure(S, save_fn=None):
    '''P0 cuối epoch 6 + H0 / H2 mới x 3 seed đầu trên đặc trưng export đông cứng (u = 1) + cổng đầu đo độc lập P0. Kết quả giữ qua resume.'''
    T_, inp, log = S['T'], S['inp'], S['log']
    if T_.epoch_done != C.ADAPT_EPOCHS:
        raise TR.AdaptError(f'do sau thich nghi o epoch {T_.epoch_done} != {C.ADAPT_EPOCHS} -> DUNG')
    v = S.get('v_last') or T_.val_pass()
    S['v_last'] = v
    p0_preds, p0m = EVA.p0_final(T_, v)
    S['p0'] = dict(preds=p0_preds, metrics=p0m)
    log(f"  P0 cuoi epoch {C.ADAPT_EPOCHS} (dau phu hoc cung encoder): AP50 val {p0m['ap50_ignore_on']:.3f} (ignore tat {p0m['ap50_ignore_off']:.3f}) | AP75 "
        f"{p0m['ap75_ignore_on']:.3f} | R@1FP {p0m['recall_at_1fp']:.3f}" + ('  (D: P0 khong nhan gradient -> = khoi tao, VO NGHIA)' if S['arm'] == 'D' else ''))
    if 'sau' in T_.extra:
        log('  phep do sau thich nghi: da co trong tep resume -> dung lai (khong hoc lai)')
        S['measure'] = dict(runs=None, extra=T_.extra['sau'], val_feats=None)
        return S['measure']
    m = EVA.probe_frozen(S, T_.enc, EVA.STAGE_AFTER, keep_val_feats=(S['arm'] == 'C'))
    p0i = {k: v_.numpy() for k, v_ in M.AuxHeads(S['seed']).p0.state_dict().items()}
    p0f = {k: v_.detach().cpu().numpy() for k, v_ in T_.heads.p0.state_dict().items()}
    indep = EVA.head_independence(m, p0i, p0f)
    ex = _measure_extra(m)
    ex['preds'] = _pack(m['preds'], inp['val_ids'])
    ex['p0_metrics'] = p0m
    ex['head_independence'] = indep
    T_.extra['sau'] = ex
    S['measure'] = dict(runs=m['runs'], extra=ex, val_feats=m['val_feats'])
    log(f"  dau do doc lap voi P0 (khoi tao H0 != P0 khoi tao / cuoi; dau TB H0 != P0 cuoi): {'DAT' if indep['dat'] else 'TRUOT'}")
    if save_fn:
        save_fn(T_.state(S['adapt_lock']['lock_sha256']))
    if not indep['dat']:
        raise TR.AdaptError('dau do H0 trung tham so P0 -> DUNG')
    return S['measure']


def _measure_runs(S):
    '''Lượt đo dạng dùng được để chấm lại (head + seed + avg_state + final) — từ phiên hoặc từ resume.'''
    m = S['measure']
    if m.get('runs') is not None:
        return m['runs']
    ex = m['extra']
    return {k: dict(r, avg_state={n: a.numpy() for n, a in ex['avg_state'][k].items()}) for k, r in ex['runs'].items() if k in ex['avg_state']}


def diagnose(S):
    '''Thống kê gate (A / B / C — gate học bằng L_gate) + norm ghi (mọi hàng) từ lượt val cuối; C: prior fit + 5 chế độ gate.'''
    T_, inp, log = S['T'], S['inp'], S['log']
    t0 = time.time()
    v = S['v_last']
    R = EVA.region_masks(inp['val_ids'], inp['val_gt'], inp['consensus']['val_cls'], S['lab_val'])
    prior = None
    out = dict(gate=[], write=[], modes=[])
    if S['arm'] == 'C':
        t1 = time.time()
        prior = EVA.fit_prior(T_)
        S['timing']['prior_s'] = time.time() - t1
        S['prior'] = prior
    if C.LAMBDAS[S['arm']][1] > 0:
        out['gate'] = EVA.gate_stats(v['gate'], R, prior=None if prior is None else prior.numpy())
    out['write'] = EVA.write_stats(v['per_img'], v['per_tok'], R, gated=T_.enc.gated)
    for g in out['gate']:
        log(f"  gate tang {g['tang']}: TB moi o {g['khoi_luong_tb_moi_o']:.3f} | dien tich >= 0,1 / 0,5 / 0,9: {g['dien_tich_ge_0.1']:.3f} / {g['dien_tich_ge_0.5']:.3f} / "
            f"{g['dien_tich_ge_0.9']:.3f} | o tam >= 0,5: {g['trung_tam_ge_0.5']:.3f} | g tam {g['g_tam_tb']:.3f} vs nen {g['g_nen_tb']:.3f} (AUROC {g['auroc_tam_vs_nen']:.3f}"
            + (f"; prior fit {g['auroc_tam_vs_nen_prior']:.3f}" if 'auroc_tam_vs_nen_prior' in g else '') + f") | top-1 trong hop {g['top1_trong_hop']:.3f}")
    for w in out['write']:
        log(f"  ghi tang {w['tang']}: token sau tran trong hop {w['sau_tran_trong_hop']:.3f} / ngoai hop {w['sau_tran_ngoai_hop']:.3f} / phim am {w['sau_tran_phim_am']:.3f}"
            f" (truoc gate {w['truoc_gate_trong_hop']:.3f} / {w['truoc_gate_ngoai_hop']:.3f}) | CLS truoc / sau tran {w['cls_truoc_tran_tb']:.3f} / "
            f"{w['cls_sau_tran_tb']:.3f} | ghi / h {w['ghi_sau_tran_tren_h_tb']:.4f}, cham tran {w['cham_tran']:.0%}")
    if S['arm'] == 'C':
        meas = dict(runs=_measure_runs(S), val_feats=S['measure'].get('val_feats'))
        out['modes'] = EVA.gate_modes(T_, meas, prior, R, log=log)
        S['measure']['val_feats'] = None
    S['diag'] = out
    S['timing']['diagnose_s'] = time.time() - t0
    if S['device'] == 'cuda':
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- tệp bàn giao

def _no_ids(text, ids):
    SES._no_ids(text, ids)


def _probe_rows(S):
    inp = S['inp']
    nv = len(inp['val_ids'])
    rows = []

    def add(stage, label, a, k, rec):
        f = rec.get('final') or {}
        h, s = C.parse_run_key(k.split('-', 1)[1])
        rows.append(dict(buoc=C.ARM_STEP[S['arm']] if stage == EVA.STAGE_AFTER else 'xuat_phat', hang=label, seed_thich_nghi=a, giai_doan=stage, dau=h,
                         head_seed=s, dieu_kien=EVA.cond_text(label, a, h, s, nv), finite=rec.get('finite'), n_params=rec.get('n_params'),
                         val_ap50_ignore_on=f.get('ap50_ignore_on'), val_ap50_ignore_off=f.get('ap50_ignore_off'), val_ap75_ignore_on=f.get('ap75_ignore_on'),
                         val_recall_at_1fp=f.get('recall_at_1fp'), val_max_recall=f.get('max_recall'),
                         **{f'val_recall_1fp_{b}': (f.get('size_recall_at_1fp') or {}).get(b) for b in C.SIZE_BUCKETS},
                         val_loss=f.get('val_loss'), val_loss_init_head=f.get('val_loss_init_head'), learned=f.get('learned')))

    for k, r in S['T'].extra['sau']['runs'].items():
        add(EVA.STAGE_AFTER, S['arm'], S['seed'], k, r)
    if 'A0' in S['T'].extra:
        for k, r in S['T'].extra['A0']['runs'].items():
            add(EVA.STAGE_A0, EVA.STAGE_A0, '-', k, r)
    p = S['p0']['metrics']
    rows.append(dict(buoc=C.ARM_STEP[S['arm']], hang=S['arm'], seed_thich_nghi=S['seed'], giai_doan='P0', dau='p0', head_seed='-',
                     dieu_kien=EVA.cond_text(S['arm'], S['seed'], 'p0', '-', nv) + ('; D: P0 KHONG nhan gradient (lambda_patch = 0) -> = khoi tao, VO NGHIA'
                                                                                if S['arm'] == 'D' else ''), finite=True, n_params=C.EXPECTED_TRAINABLE['p0'],
                     val_ap50_ignore_on=p['ap50_ignore_on'], val_ap50_ignore_off=p['ap50_ignore_off'], val_ap75_ignore_on=p.get('ap75_ignore_on'),
                     val_recall_at_1fp=p['recall_at_1fp'], val_max_recall=p.get('max_recall'),
                     **{f'val_recall_1fp_{b}': (p.get('size_recall_at_1fp') or {}).get(b) for b in C.SIZE_BUCKETS}, val_loss=p.get('val_loss')))
    return pd.DataFrame(rows)


def manifest(S, env=None):
    T_ = S['T']
    ex = T_.extra
    return dict(schema_version=C.SCHEMA_VERSION, step=C.STEP_ADAPT, arm_step=C.ARM_STEP[S['arm']], package_version=__version__, code_sha256=PROT.code_sha256(),
                vindr_bench_version=vindr_bench.__version__, r6_code_sha256=AUD.r6_code_sha256(), arm=S['arm'], seed=S['seed'], arm_name=C.ARM_NAME[S['arm']],
                run_tag=C.run_tag_adapt(S['arm'], S['seed']), lock_sha256=S['adapt_lock']['lock_sha256'], common_sha256=S['adapt_lock']['common_sha256'],
                probe_lock_sha256=S['probe_lock']['lock_sha256'], source=PROT.source_block(), split_fingerprints=S['inp']['fingerprints'],
                param_counts=S['param_counts'], init_fingerprints=S['init_fingerprints'], parity=S['parity'], smoke=S.get('smoke'),
                epoch_done=T_.epoch_done, steps_per_epoch=T_.steps, checks=T_.checks, export=S.get('export'),
                measurement=dict(runs=ex['sau']['runs'], feature_stats=ex['sau']['feature_stats'], timing=ex['sau']['timing'],
                                 head_independence=ex['sau']['head_independence'], p0_final=ex['sau']['p0_metrics']),
                start_a0=(dict(runs=ex['A0']['runs'], feature_stats=ex['A0']['feature_stats'], timing=ex['A0']['timing']) if 'A0' in ex else None),
                timing=dict(S['timing'], trainer=T_.timing), memory=S['memory'], environment=env or {}, conventions=C.ADAPT_CONVENTIONS)


def write_outputs(S, out_dir, env=None):
    '''Tệp bàn giao (trừ hai tệp .pt của export) vào out_dir -> danh sách tên tệp.'''
    os.makedirs(out_dir, exist_ok=True)
    inp, T_ = S['inp'], S['T']
    all_ids = inp['fit_ids'] + inp['val_ids'] + inp['test_ids']
    files = []
    man = manifest(S, env)
    for name, obj in ((C.ADAPT_LOCK_JSON, S['adapt_lock']), (C.DATA_AUDIT_JSON, S['audit']), (C.TRAIN_MANIFEST_JSON, man)):
        _no_ids(json.dumps(AUD._jsonable(obj)), all_ids)
        AUD.write_atomic_json(os.path.join(out_dir, name), obj)
        files.append(name)
    meta = dict(hang=S['arm'], seed_thich_nghi=S['seed'])
    tabs = [(C.TRAIN_MONITOR_CSV, pd.DataFrame([dict(meta, **r) for r in T_.monitor])),
            (C.SOURCE_LOG_CSV, pd.DataFrame([dict(meta, **r) for r in T_.source_log])),
            (C.PATCH_PROBE_CSV, _probe_rows(S))]
    d = S.get('diag') or {}
    gate_rows = [dict(meta, loai='thong_ke_gate', **r) for r in d.get('gate', [])] + [dict(meta, loai='che_do_gate', **r) for r in d.get('modes', [])]
    tabs.append((C.GATE_DIAG_CSV, pd.DataFrame(gate_rows)))
    tabs.append((C.WRITE_DIAG_CSV, pd.DataFrame([dict(meta, **r) for r in d.get('write', [])])))
    for name, df in tabs:
        _no_ids(df.to_csv(index=False), all_ids)
        AUD.write_atomic_csv(os.path.join(out_dir, name), df)
        files.append(name)
    heads = {}
    for stage in ('sau', 'A0'):
        if stage in T_.extra:
            for k, st in T_.extra[stage]['avg_state'].items():
                for n, a in st.items():
                    heads[f'{k}__{n}'] = a.numpy()
    np.savez(os.path.join(out_dir, C.PROBE_HEADS_NPZ), **heads)
    files.append(C.PROBE_HEADS_NPZ)
    preds = {}
    for stage in ('sau', 'A0'):
        if stage in T_.extra:
            preds.update(_unpack(T_.extra[stage]['preds'], inp['val_ids']))
    preds[EVA.P0_KEY] = S['p0']['preds']
    arrs = DET.pack_predictions(preds, inp['val_ids'])
    if S.get('prior') is not None:
        arrs['gate_prior_fit'] = S['prior'].numpy()
    np.savez(os.path.join(out_dir, C.PROBE_PRED_NPZ), **arrs)
    files.append(C.PROBE_PRED_NPZ)
    return files


def load_heads(path):
    '''phase3_probe_heads.npz -> {khoá đo: {tên tham số: mảng}}.'''
    return SES.load_heads(path)


def load_predictions(path, ids):
    '''phase3_val_predictions.npz -> ({khoá: {iid: dự đoán}}, prior gate | None).'''
    with np.load(path) as z:
        arrs = {k: z[k] for k in z.files}
    prior = arrs.pop('gate_prior_fit', None)
    return DET.unpack_predictions(arrs, ids), prior
