# -*- coding: utf-8 -*-
"""Bước 3B / 3C (§4.1, §5.1): encoder thích nghi dựng từ lớp bọc `vt_b4v2` của module 89 + gate + đầu phụ.

  - AdaptedEncoder(src, arm, seed): CHÉP sâu backbone RAD-DINO + region stream của lớp bọc B4v2 đã nạp (cổng nạp của 89), rồi áp công tắc hàng:
      D / B  ghi ngược thường; A  luong.buoc(..., mo_ghi=False) (tắt toàn bộ ghi ngược); C  residual patch của ghi ngược x gamma_p trước trần.
    Gate (§5.1): mỗi tầng 8–11, trên patch SAU block, TRƯỚC ghi ngược: logit = dot(W_h LN(h_pre[p]), e) / sqrt(64) + b, chung 4 tầng; mọi hàng đều
    tính gate (A / B / C học bằng L_gate, D không có loss gate). Đổi lớp `ca_h` của mỗi lớp JCA sang CrossAttnGamma (cùng tham số, cùng khoá
    state_dict): _gamma None -> đầu ra GIỮ NGUYÊN object (đường ghi thường TỪNG BIT); _gamma [B, N] -> nhân phần patch, CLS giữ nguyên; trần rho của
    LopJCANeoTran (mã gốc) áp lên TOÀN BỘ residual mới của ảnh.
    Giao diện export = get_intermediate_layers của EncoderWrapper (đặc trưng = LayerNorm cuối, u = 1). forward_core = đường học / chẩn đoán.
  - AuxHeads(seed): P0 = Linear(768, 5) trên patch export; đầu ảnh = Linear(768, 1) trên CLS export. Lưu riêng khỏi encoder.
  - declared_params / frozen_params: danh sách mở gradient của §4.3 (block 8–11, LayerNorm cuối, region stream) và phần đông cứng (embeddings +
    block 0–7). open_encoder bật / tắt requires_grad ĐÚNG danh sách đó và trả số tham số.
Không đổi mã của vindr_bench; mọi lớp gốc (LuongVungNeo, LopJCANeoTran, LinearNhan) dùng nguyên."""
import contextlib
import copy
import hashlib
import math

import numpy as np
import torch
import torch.nn as nn

from vindr_bench.encoders import b_src as S
from vindr_bench.encoders.base import EncoderWrapper

from . import config as C


# ---------------------------------------------------------------- gate + gamma

class GateHead(nn.Module):
    '''§5.1. h_pre [B, N, 768] -> logit [B, N] float32. LN(768) -> Linear(768, 64) (bias như nn.Linear mặc định); query e [64]; b vô hướng.
       Tích vô hướng với e tính bằng nhân từng phần tử + tổng ở float32 (không qua matmul autocast).'''
    def __init__(s, d=C.FEATURE_DIM, k=C.GATE_DIM):
        super().__init__()
        s.k = int(k)
        s.ln, s.proj = nn.LayerNorm(d), nn.Linear(d, s.k)
        s.e = nn.Parameter(torch.randn(s.k))
        s.b = nn.Parameter(torch.zeros(()))

    def forward(s, h):
        z = s.proj(s.ln(h)).float()
        return (z * s.e.float()).sum(-1) / math.sqrt(s.k) + s.b.float()


class CrossAttnGamma(S.CrossAttnBias):
    '''ca_h của lớp JCA (đổi lớp, cùng tham số). _gamma None -> đầu ra của lớp cha (CÙNG object). _gamma [B, N] -> [CLS, patch x gamma] (nhân ở float32,
       đổi về kiểu đầu ra). _rec dict -> ghi norm từng token (không grad) trước / sau gamma.'''
    _gamma = None
    _rec = None

    def forward(s, q, kv, bias=None):
        out = super().forward(q, kv, bias)
        g, rec = s._gamma, s._rec
        if rec is not None:
            with torch.no_grad():
                rec['pre_cls'] = out[:, 0].float().norm(dim=-1)
                rec['pre_tok'] = out[:, 1:].float().norm(dim=-1)
        if g is None:
            return out
        new = torch.cat([out[:, :1], (out[:, 1:].float() * g[..., None].float()).to(out.dtype)], 1)
        if rec is not None:
            with torch.no_grad():
                rec['gate_tok'] = new[:, 1:].float().norm(dim=-1)
        return new


def gamma_of(g, u):
    '''§5.1: gamma_p(t) = 1 - u(t) + u(t) g_p.'''
    return 1.0 - float(u) + float(u) * g


def u_at(epoch, step_in_epoch, steps_per_epoch):
    '''u(t) của §5.1 tại bước tối ưu `step_in_epoch` (0-based) của `epoch` (1-based): epoch 1 -> 0; epoch 2–3 -> k / (2 x bước mỗi epoch), k = 0..;
       epoch >= 4 -> 1.'''
    e0, e1 = C.RAMP_EPOCHS
    if epoch < e0:
        return 0.0
    if epoch > e1:
        return 1.0
    n = (e1 - e0 + 1) * int(steps_per_epoch)
    return float((epoch - e0) * int(steps_per_epoch) + int(step_in_epoch)) / n


# ---------------------------------------------------------------- encoder thích nghi

class AdaptedEncoder(EncoderWrapper):
    '''Xem đầu tệp. src = lớp bọc B4v2 của vindr_bench (đã nạp, cổng nạp đạt). arm ∈ D / A / B / C; seed = seed thích nghi (khởi tạo gate).'''
    n_prefix = 1

    def __init__(s, src, arm, seed):
        assert arm in C.ARMS, arm
        assert type(src).__name__ == 'B4v2' and src.spec.name == C.SOURCE_ENCODER, f'nguon {type(src).__name__} / {src.spec.name} khong phai B4v2 vt_b4v2'
        super().__init__(src.spec)
        dev = src.scale.device
        with torch.no_grad():
            s.scale.copy_(src.scale)
            s.shift.copy_(src.shift)
        s.model = copy.deepcopy(src.model)
        s.luong = copy.deepcopy(src.luong)
        s.neo = float(src.neo)
        s.arm, s.seed = arm, int(seed)
        s.write = C.WRITE_MODE[arm] != 'tat'
        s.gated = C.WRITE_MODE[arm] == 'gate'
        assert tuple(s.luong.tang) == C.UNFROZEN_BLOCKS and len(s.model.encoder.layer) == C.UNFROZEN_BLOCKS[-1] + 1, (s.luong.tang, len(s.model.encoder.layer))
        for lop in s.luong.lop:
            assert type(lop).__name__ == 'LopJCANeoTran' and type(lop.ca_h) is S.CrossAttnBias and type(lop.ca_h.o) is S.LinearNhan, (
                f'lop JCA {type(lop).__name__} / ca_h {type(lop.ca_h).__name__} khac J v3b (tran + he so g) -> DUNG')
            lop.ca_h.__class__ = CrossAttnGamma
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(C.init_seed(seed, 'gate'))
            s.gate = GateHead()
        s.to(dev)                           # scale / shift (lớp cha dựng trên CPU) + gate -> thiết bị của lớp bọc nguồn
        s.u = C.U_INFER
        s.diag = None                       # chẩn đoán §5.3 mục 5: dict(mode, prior [4, N], cand [B, N], donor_gate [4, B, N]) — chỉ khi suy luận
        s.eval()
        s.requires_grad_(False)

    # ---- tham số ----
    def declared_params(s):
        '''§4.3 mục 2: block 8–11, LayerNorm cuối, region stream (mọi tham số) -> list (tên, tham số).'''
        out = []
        for i in C.UNFROZEN_BLOCKS:
            out += [(f'model.encoder.layer.{i}.{n}', p) for n, p in s.model.encoder.layer[i].named_parameters()]
        out += [(f'model.layernorm.{n}', p) for n, p in s.model.layernorm.named_parameters()]
        out += [(f'luong.{n}', p) for n, p in s.luong.named_parameters()]
        return out

    def frozen_params(s):
        ids = {id(p) for _, p in s.declared_params()}
        return [(f'model.{n}', p) for n, p in s.model.named_parameters() if id(p) not in ids]

    def param_counts(s):
        blk = sum(p.numel() for i in C.UNFROZEN_BLOCKS for p in s.model.encoder.layer[i].parameters())
        return dict(blocks=int(blk), layernorm=int(sum(p.numel() for p in s.model.layernorm.parameters())),
                    luong=int(sum(p.numel() for p in s.luong.parameters())), gate=int(sum(p.numel() for p in s.gate.parameters())),
                    frozen=int(sum(p.numel() for _, p in s.frozen_params())))

    def open_encoder(s, on):
        '''Bật / tắt requires_grad ĐÚNG danh sách declared_params (gate luôn học; phần đông cứng luôn tắt). -> số tham số encoder đang mở.'''
        for _, p in s.declared_params():
            p.requires_grad_(bool(on))
        for _, p in s.frozen_params():
            p.requires_grad_(False)
        s.gate.requires_grad_(True)
        return int(sum(p.numel() for _, p in s.declared_params() if p.requires_grad))

    def trainable_state(s):
        '''Phần thay đổi khi thích nghi (export §4.3 mục 5): block 8–11, LayerNorm cuối, luong, gate -> {tên: tensor CPU}.'''
        out = {n: p.detach().cpu().clone() for n, p in s.declared_params()}
        out.update({f'luong.{n}': b.detach().cpu().clone() for n, b in s.luong.named_buffers()})
        out.update({f'gate.{n}': p.detach().cpu().clone() for n, p in s.gate.state_dict().items()})
        return out

    def load_trainable_state(s, state):
        own = dict(s.declared_params())
        bufs = {f'luong.{n}': b for n, b in s.luong.named_buffers()}
        gate_sd = {k[len('gate.'):]: v for k, v in state.items() if k.startswith('gate.')}
        want = set(own) | set(bufs) | {f'gate.{k}' for k in s.gate.state_dict()}
        assert set(state) == want, f'trang thai encoder thieu {sorted(want - set(state))[:5]} / thua {sorted(set(state) - want)[:5]} -> DUNG'
        with torch.no_grad():
            for n, p in own.items():
                assert tuple(p.shape) == tuple(state[n].shape), n
                p.copy_(state[n].to(p.device, p.dtype))
            for n, b in bufs.items():
                b.copy_(state[n].to(b.device, b.dtype))
        s.gate.load_state_dict(gate_sd, strict=True)

    # ---- forward ----
    def _gamma(s, z, u, k):
        '''z = logit gate [B, N] float32 của tầng thứ k (0..3) -> gamma [B, N] | None (None = đường ghi thường nguyên vẹn).'''
        if not s.gated or float(u) <= 0.0:
            return None
        d = s.diag
        mode = 'du_doan' if d is None else d['mode']
        assert mode in C.GATE_MODES, mode
        if mode == 'gamma1':
            return None
        g = torch.sigmoid(z)
        if mode == 'prior_fit':
            g = d['prior'][k].to(g.device, g.dtype)[None].expand_as(g)
        elif mode == 'hoan_doi':
            # Gate của ảnh cho lấy từ đường C gốc (u = 1), không từ trajectory đang bị can thiệp.
            # val_pass chọn ảnh cho bằng hoán vị toàn val đã khoá theo ID, cùng một ảnh cho ở mọi tầng.
            donor = d.get('donor_gate')
            assert donor is not None and donor.dtype == torch.float32 and donor.ndim == 3 and tuple(donor[k].shape) == tuple(g.shape), (
                'hoan_doi can cache gate goc float32 [4, B, N]; khong duoc roll trong lo')
            g = donor[k].to(device=g.device, dtype=g.dtype)
        elif mode == 'vo_huong':
            cand = d['cand'].to(g.device).to(g.dtype)
            m = (g * cand).sum(1, keepdim=True) / cand.sum(1, keepdim=True).clamp_min(1.0)
            g = m.expand_as(g)
        return gamma_of(g, u)

    def forward_core(s, x, u=None, train_enc=False, rec=None):
        '''x = ảnh chuẩn hoá GỐC [B, 3, 518, 518]. -> dict(out = LayerNorm(h cuối) [B, 1 + N, d], outs = h sau 4 tầng luồng vùng (chưa LN),
           gate = list 4 logit [B, N] float32, st = trạng thái luồng vùng). Embeddings + block 0..7 luôn không grad; block 8..11 + luồng + LN có grad
           khi train_enc. rec = list -> mỗi tầng một dict norm (chẩn đoán, không grad).'''
        u = s.u if u is None else float(u)
        B, layers, lu = int(x.shape[0]), s.model.encoder.layer, s.luong
        t0 = lu.tang[0]
        with torch.no_grad():
            h = s.model.embeddings(x)
            for i in range(t0):
                h = S._out_luong(layers[i](h))
        ctx = contextlib.nullcontext if train_enc else torch.no_grad
        lu.dat_neo(torch.full((B,), s.neo, device=x.device))
        st = lu.bat_dau(B)
        logits, outs = [], []
        for k, l in enumerate(range(t0, len(layers))):
            with ctx():
                h = S._out_luong(layers[l](h))
            z = s.gate(h[:, 1:])
            logits.append(z)
            lop = lu.lop[lu._vt[l]]
            r = {} if rec is not None else None
            lop.ca_h._gamma = s._gamma(z, u, k)
            lop.ca_h._rec = r
            h_in = h
            try:
                with ctx():
                    h = lu.buoc(l, h, st, s.write)
            finally:
                lop.ca_h._gamma = None
                lop.ca_h._rec = None
            if rec is not None:
                with torch.no_grad():
                    d = (h.float() - h_in.float())
                    r.update(h_norm=h_in.float().reshape(B, -1).norm(dim=1), post_cls=d[:, 0].norm(dim=-1), post_tok=d[:, 1:].norm(dim=-1),
                             post_all=d.reshape(B, -1).norm(dim=1))
                    if 'pre_tok' in r:
                        tok = r['gate_tok'] if 'gate_tok' in r else r['pre_tok']
                        r['new_all'] = (r['pre_cls'].square() + tok.square().sum(1)).sqrt()
                        r['ratio'] = r['new_all'] / r['h_norm'].clamp_min(1e-12)
                        r['cap_hit'] = r['ratio'] > float(lop.rho)
                rec.append(r)
            outs.append(h)
        with ctx():
            o = s.model.layernorm(h)
        return dict(out=o, outs=outs, gate=logits, st=st)

    def _blocks(s, x, n):
        '''Giao diện EncoderWrapper (export): n tầng cuối (đầu ra block 8..11 SAU bước luồng vùng) qua LayerNorm cuối, u = s.u.'''
        r = s.forward_core(x, s.u, train_enc=False)
        assert len(r['outs']) >= n, n
        return [s.model.layernorm(o) for o in r['outs'][-n:]]


class AuxHeads(nn.Module):
    '''Đầu phụ lúc thích nghi (lưu riêng): P0 = Linear(768, 5) trên patch export; img = Linear(768, 1) trên CLS export. Khởi tạo mặc định torch.nn,
       mỗi đầu một hạt init_seed(seed, phần) trên CPU.'''
    def __init__(s, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(C.init_seed(seed, 'p0'))
            s.p0 = nn.Linear(C.FEATURE_DIM, C.HEAD_OUT)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(C.init_seed(seed, 'img'))
            s.img = nn.Linear(C.FEATURE_DIM, 1)


# ---------------------------------------------------------------- băm

def tensors_sha256(named):
    '''named = iterable (tên, tensor) -> sha256 (tên + kiểu + hình + byte, theo tên tăng dần).'''
    h = hashlib.sha256()
    for k, v in sorted(((str(k), v) for k, v in named), key=lambda t: t[0]):
        a = v.detach().cpu().contiguous()
        h.update(k.encode() + str(a.dtype).encode() + str(tuple(a.shape)).encode())
        h.update(a.view(torch.uint8).numpy().tobytes() if a.dtype == torch.bfloat16 else np.ascontiguousarray(a.numpy()).tobytes())
    return h.hexdigest()


def init_fingerprints(enc, heads):
    '''Vân tay khởi tạo (§9.1): backbone, region stream, gate, P0, đầu ảnh — so giữa các hàng cùng seed.'''
    return dict(backbone=tensors_sha256(enc.model.state_dict().items()), luong=tensors_sha256(enc.luong.state_dict().items()),
                gate=tensors_sha256(enc.gate.state_dict().items()), p0=tensors_sha256(heads.p0.state_dict().items()),
                img=tensors_sha256(heads.img.state_dict().items()))


def frozen_sha256(enc):
    return tensors_sha256(enc.frozen_params())


def all_eval(module):
    return not any(m.training for m in module.modules())
