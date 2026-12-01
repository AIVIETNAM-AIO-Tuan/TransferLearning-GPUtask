# -*- coding: utf-8 -*-
"""Adapter nạp checkpoint T / C ep4 EMA (module 78 / 91) và dự đoán ROI giải phẫu chung bằng ArrE ep5 (module 90).

Các lớp suy luận của luồng vùng có token tổn thương và đầu đọc trong lượt chép NGUYÊN VĂN từ:
  - experiments/78_chi_anh/khoi/khoi_jca_ton_thuong.py
  - experiments/78_chi_anh/khoi/khoi_jca_v2.py (dau_h_v2)
  - experiments/78_chi_anh/khoi/khoi_jca_v3.py (NguonNhan, KenhCoDinh)
Bộ kiểm `tests/test_p4.py` đối chiếu cây cú pháp từng định nghĩa với tệp nguồn và đối chiếu đầu ra trên cùng batch."""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from vindr_bench.encoders import b_src as S
except ModuleNotFoundError:
    import os as _os
    import sys as _sys
    _cand89 = _os.path.normpath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..', '89_vindr_9_encoder'))
    if _os.path.isdir(_cand89) and _cand89 not in _sys.path:
        _sys.path.insert(0, _cand89)
    from vindr_bench.encoders import b_src as S

from .. import geometry as G
from .. import model as M90
from . import config as C

CrossAttnBias = S.CrossAttnBias
_ma_hoa_hop = S._ma_hoa_hop
_tuc_luong = S._tuc_luong
LuongVungNeo = S.LuongVungNeo
LopJCANeoTran = S.LopJCANeoTran


# ==== NGUYÊN VĂN khoi_jca_v2.py (78): dau_h_v2 ====
def dau_h_v2(m, patch, kv_vung=None):
    '''dau_h cua 78u (MLDecoder 38a) + y 1: K/V = [pin(patch) ; kv_vung] -> (logit, h = 40 dau ra query TRUOC GroupFC, kv = pin(patch)
       CHI phan patch). kv_vung None -> TRUNG dau_h tung bit.'''
    q = m.q.weight.unsqueeze(0).expand(patch.shape[0], -1, -1)
    kv = m.pin(patch)
    h, _ = m.img(q, kv if kv_vung is None else torch.cat([kv, kv_vung.to(kv.dtype)], 1), False)
    return m.out(h), h, kv


# ==== NGUYÊN VĂN khoi_jca_v3.py (78): NguonNhan, KenhCoDinh ====
class NguonNhan(nn.Module):
    '''Y C: offset cho K nguon / lop tren h [B, C, d] (dau ra query cua ML-Decoder, TRUOC GroupFC). delta(h) [B, C, K] = <h_j, w_jk>
       + b_jk (w, b khoi tao 0 -> khong rut so ngau nhien). gop(base [B, C], delta) = base + logsumexp_k(delta) - logsumexp_k(0)
       (CUNG thiet bi / kieu -> TRUNG base tung bit khi delta = 0) = logsumexp_k(base + delta_k) - log K.'''
    def __init__(s, C, d, K=5):
        super().__init__()
        s.K = int(K)
        s.w = nn.Parameter(torch.zeros(int(C), s.K, int(d)))
        s.b = nn.Parameter(torch.zeros(int(C), s.K))

    def delta(s, h):
        return torch.einsum('bcd,ckd->bck', h.float(), s.w) + s.b

    @staticmethod
    def gop(base, delta):
        return base + (torch.logsumexp(delta, -1) - torch.logsumexp(torch.zeros_like(delta), -1)).to(base.dtype)


class KenhCoDinh(nn.Module):
    '''Y D: logit_j += w_j * max_{k thuoc vung co dinh cua j} z[:, k, j] cho nhan j co vung co dinh (w khoi tao 0 -> luc dau TRUNG
       logit). co_dinh {chi so nhan: [chi so vung, ...]} (moi nhan >= 1 vung); R so vung. z [B, R, C] (DauVung.z).'''
    def __init__(s, co_dinh, R):
        super().__init__()
        idx = sorted(int(j) for j in co_dinh)
        m = torch.zeros(len(idx), int(R), dtype=torch.bool)
        for a, j in enumerate(idx):
            ks = sorted({int(k) for k in co_dinh[j]})
            assert ks and all(0 <= k < int(R) for k in ks), (j, ks)
            m[a, ks] = True
        s.register_buffer('idx', torch.as_tensor(idx, dtype=torch.long))
        s.register_buffer('mat_na', m)
        s.w = nn.Parameter(torch.zeros(len(idx)))

    def forward(s, logit, z):
        if not s.idx.numel(): return logit
        zz = z[:, :, s.idx].float().masked_fill(~s.mat_na.T[None], float('-inf')).amax(1)
        return logit.index_add(1, s.idx, (s.w * zz).to(logit.dtype))


# ==== NGUYÊN VĂN khoi_jca_ton_thuong.py (78): luồng 36 giải phẫu + 9 tổn thương ====
class CrossAttnMask(CrossAttnBias):
    '''CrossAttnBias + mat na CO DINH (buffer mn_tt [Lq | 1, Lk], 0 / -inf, KHONG luu) cong vao bias. Khong co buffer -> TRUNG CrossAttnBias
       tung bit (cung duong ma). Dung cho tu chu y (gp_sang_tt / tt_sang_gp) va ghi nguoc (ghi_tt).'''
    def forward(s, q, kv, bias=None):
        mn = s._buffers.get('mn_tt')
        if mn is not None:
            bias = mn[None, None] if bias is None else bias + mn
        return super().forward(q, kv, bias)


class CrossAttnTT(CrossAttnBias):
    '''CA_r cua lop JCA co token ton thuong: dau ra = CrossAttnBias (CUNG _qkv -> SDPA -> o, cung thu tu phep tinh -> TRUNG tung bit). Them: giu
       (Q cua cac truy van tu chi so k0 tro di [B, H, Lq - k0, dh], K [B, H, Lk, dh], bias cua cac hang do | None) -> s._qkb (CHI tham chieu tensor
       san co, KHONG phep tinh moi). LopJCATT doc va XOA _qkb NGAY trong forward cua no; attention tinh NGOAI checkpoint (attention_tt).'''
    k0 = None
    _qkb = None

    def forward(s, q, kv, bias=None):
        Q, K, V = s._qkv(q, kv)
        a = F.scaled_dot_product_attention(Q, K, V, attn_mask=None if bias is None else bias.to(Q.dtype), dropout_p=0.0)
        out = s.o(a.transpose(1, 2).reshape(q.shape[0], q.shape[1], -1))
        if s.k0 is not None and q.shape[1] > int(s.k0):                 # K = 0 -> khong giu gi (TRUNG luong cu ca ve bo nho)
            s._qkb = (Q[:, :, int(s.k0):], K, None if bias is None else bias[:, :, int(s.k0):])
        return out


class LopJCATT(LopJCANeoTran):
    '''LopJCANeoTran (J v3b) voi R + K token (K token ton thuong CUOI; cac lop con da doi lop o ap_ton_thuong). forward(h, r, hop, p, mo_ghi,
       neo) -> (h', r', hop', ti, q_tt, k, b_tt): (h', r', hop', ti) cua lop cha (moi phep tinh y nhu cu, tren R + K token); (q_tt, k, b_tt) cua
       CA_r cho attention_tt (ben goi tinh NGOAI checkpoint); None khi khong co truy van ton thuong.'''
    def forward(s, h, r, hop, p, mo_ghi, neo=None):
        s.ca_r._qkb = None
        h2, r2, hop2, ti = super().forward(h, r, hop, p, mo_ghi, neo)
        qkb, s.ca_r._qkb = s.ca_r._qkb, None
        q_tt, k, b_tt = qkb if qkb is not None else (None, None, None)
        return h2, r2, hop2, ti, q_tt, k, b_tt


def _f32(t):
    '''bf16 / fp16 -> float32; float32 / float64 giu nguyen (bo kiem gradcheck chay float64).'''
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


class _KhoiAttTT(torch.autograd.Function):
    '''att = TB_dau softmax(q k^T / sqrt(dh) + b) [B, K, N] (float32, tat autocast). q [B, H, K, dh], k [B, H, N, dh] (giu dtype goc), b [B, 1, K, N]
       | None (KHONG grad). Luu CHI q, k (tham chieu, khong ban sao) + xac suat P [B, H, K, N]; ban float32 cua k tao TAM trong forward / backward.
       Forward = phep tinh cu (matmul float32 / sqrt(dh) + b, softmax, TB dau) -> TRUNG tung bit; backward = softmax / matmul tay (bo kiem: gradcheck
       float64 + so voi autograd).'''
    @staticmethod
    def forward(ctx, q, k, b):
        with torch.autocast(device_type=q.device.type, enabled=False):
            S = torch.matmul(_f32(q), _f32(k).transpose(-1, -2)) / math.sqrt(q.shape[-1])
            if b is not None: S = S + _f32(b)
            P = S.softmax(-1)
        ctx.save_for_backward(q, k, P)
        return P.mean(1)

    @staticmethod
    def backward(ctx, g):
        q, k, P = ctx.saved_tensors
        with torch.autocast(device_type=q.device.type, enabled=False):
            dP = (g.to(P.dtype) / P.shape[1])[:, None]
            dS = P * (dP - (P * dP).sum(-1, keepdim=True)) / math.sqrt(q.shape[-1])
            dq = torch.matmul(dS, _f32(k)) if ctx.needs_input_grad[0] else None
            dk = torch.matmul(dS.transpose(-1, -2), _f32(q)) if ctx.needs_input_grad[1] else None
        return (None if dq is None else dq.to(q.dtype)), (None if dk is None else dk.to(k.dtype)), None


def attention_tt(q, k, b):
    '''Attention TB cac dau cua K truy van ton thuong tren N token patch [B, K, N] (float32, CO gradient toi q, k) - xem _KhoiAttTT.'''
    return _KhoiAttTT.apply(q, k, b)


class DauCoTT(nn.Module):
    '''Dau co / khong cua K token ton thuong: logit_k = <w_k, LN(r_k)> + b_k, float32. w khoi tao 0 (khong rut so), b = b0 (log-odds ti le duong
       tren anh POOL; None -> 0).'''
    def __init__(s, d, K, b0=None):
        super().__init__()
        s.ln = nn.LayerNorm(int(d))
        s.w = nn.Parameter(torch.zeros(int(K), int(d)))
        b = torch.zeros(int(K)) if b0 is None else torch.as_tensor(np.asarray(b0, dtype='float32'))
        assert tuple(b.shape) == (int(K),) and bool(torch.isfinite(b).all()), f'b0 phai [K] huu han: {tuple(b.shape)}'
        s.b = nn.Parameter(b.clone())

    def forward(s, r):
        return (s.ln(r.float()) * s.w).sum(-1) + s.b


class LuongVungTT(LuongVungNeo):
    '''LuongVungNeo + K token ton thuong (tao bang ap_ton_thuong, KHONG goi __init__ truc tiep). R = so token GIAI PHAU (khong doi); K = so token
       ton thuong; st['r'] / st['hop'] mang R + K hang. dau_ra: r / hop_cac_tang CHI R token giai phau (moi ben doc cu nhan dung thu nhu luong
       cu); them r_tt, hop_tt_cac_tang, att_tt, co_tt.'''
    K = 0

    def tham_so_tt(s):
        '''Tham so MOI cua token ton thuong (them vao nhom luong cua optimizer / cat gradient).'''
        return [s.e_tt] + list(s.dau_co.parameters())

    def bat_dau(s, B):
        st = super().bat_dau(B)
        if s.K:
            st['r'] = torch.cat([st['r'], s.e_tt[None].expand(int(B), -1, -1)], 1)
            st['hop'] = torch.cat([st['hop'], s.hop_tt_tb[None].expand(int(B), -1, -1)], 1)
        st['att'] = []
        return st

    def buoc(s, l, h, st, mo_ghi):
        '''= LuongVungNeo.buoc voi lop tra THEM (q_tt, k, b_tt) (ca nhanh checkpoint); attention token ton thuong tinh NGOAI checkpoint.'''
        i = s._vt.get(int(l))
        if i is None: return h
        lop, mg = s.lop[i], bool(mo_ghi and s.hai_chieu)
        p = s.pos(_ma_hoa_hop(st['hop'].detach(), s.n_pos))
        if s.ckpt and s.training and torch.is_grad_enabled():
            h, r, hop, ti, q_tt, k, b_tt = _tuc_luong.checkpoint(lop, h, st['r'], st['hop'], p, mg, st['neo'], use_reentrant=False)
        else:
            h, r, hop, ti, q_tt, k, b_tt = lop(h, st['r'], st['hop'], p, mg, st['neo'])
        st['r'], st['hop'] = r, hop
        st['hop_cac_tang'].append(hop)
        if ti is not None: st['ghi'].append(ti)
        if q_tt is not None: st['att'].append(attention_tt(q_tt, k, b_tt))
        return h

    def dau_ra(s, st):
        R, r = s.R, st['r']
        H = torch.stack(st['hop_cac_tang']) if st['hop_cac_tang'] else None
        return dict(r=r[:, :R], hop_cac_tang=(None if H is None else H[:, :, :R]), ghi=st['ghi'],
                    r_tt=r[:, R:], hop_tt_cac_tang=(None if H is None else H[:, :, R:]),
                    att_tt=(torch.stack(st['att']) if st['att'] else None), co_tt=s.dau_co(r[:, R:]))


def mat_na_cong_tac(R, K, gp_sang_tt=True, tt_sang_gp=True, ghi_tt=True):
    '''-> (mat na tu chu y [R + K, R + K] | None, mat na ghi nguoc [1, R + K] | None), float32 0 / -inf. Moi hang tu chu y luon con chinh no
       (khong hang nao toan -inf); ghi nguoc luon con R khoa giai phau.'''
    R, K = int(R), int(K)
    m_sa = m_gh = None
    if K and not (gp_sang_tt and tt_sang_gp):
        m_sa = torch.zeros(R + K, R + K)
        if not gp_sang_tt: m_sa[R:, :R] = float('-inf')
        if not tt_sang_gp: m_sa[:R, R:] = float('-inf')
    if K and not ghi_tt:
        m_gh = torch.zeros(1, R + K)
        m_gh[0, R:] = float('-inf')
    return m_sa, m_gh


def ap_ton_thuong(luong, hop_tt, hat, b0=None, gp_sang_tt=True, tt_sang_gp=True, ghi_tt=True):
    '''luong: LuongVungNeo voi MOI lop LopJCANeoTran (goi SAU tang_ghi_nguoc + ap_tran_ghi). -> LuongVungTT voi K = len(hop_tt) token ton
       thuong; tra K. hop_tt [K, 4] (cx, cy, w, h) chuan hoa trong (0, 1] = hop ban dau (manifest dich, PLAN_91 muc 3.2). Tham so cu KHONG doi;
       tham so moi rut tu generator CPU RIENG -> dong ngau nhien chung KHONG doi.'''
    assert type(luong) is LuongVungNeo, f'ap_ton_thuong: luong {type(luong).__name__} khong phai LuongVungNeo -> DUNG'
    assert all(type(l) is LopJCANeoTran for l in luong.lop), 'ap_ton_thuong: lop chua phai LopJCANeoTran (goi SAU ap_tran_ghi) -> DUNG'
    ht = torch.as_tensor(np.asarray(hop_tt, dtype='float32'))
    K = int(ht.shape[0])
    assert ht.dim() == 2 and tuple(ht.shape) == (K, 4) and bool(((ht > 0) & (ht <= 1)).all()), f'hop_tt phai [K, 4] trong (0, 1]: {tuple(ht.shape)}'
    dev, d, R = luong.e.device, int(luong.e.shape[1]), int(luong.R)
    g = torch.Generator().manual_seed(int(hat))
    e_tt = torch.randn(K, d, generator=g) * 0.02
    luong.__class__ = LuongVungTT
    luong.K = K
    luong.e_tt = nn.Parameter(e_tt.to(dev))
    luong.register_buffer('hop_tt_tb', ht.clone().to(dev))
    luong.dau_co = DauCoTT(d, K, b0).to(dev)
    luong.cong_tac = dict(gp_sang_tt=bool(gp_sang_tt), tt_sang_gp=bool(tt_sang_gp), ghi_tt=bool(ghi_tt))
    m_sa, m_gh = mat_na_cong_tac(R, K, gp_sang_tt, tt_sang_gp, ghi_tt)
    for l in luong.lop:
        l.__class__ = LopJCATT
        l.ca_r.__class__ = CrossAttnTT
        l.ca_r.k0 = R
        if m_sa is not None:
            l.sa.__class__ = CrossAttnMask
            l.sa.register_buffer('mn_tt', m_sa.to(dev), persistent=False)
        if m_gh is not None:
            l.ca_h.__class__ = CrossAttnMask
            l.ca_h.register_buffer('mn_tt', m_gh.to(dev), persistent=False)
    return K


# ==== Adapter suy luận T / C ====
def validate_tc_outputs(att_tt, hop_tt, probs, n_tokens=len(C.TOKENS_91), grid=C.GRID, n_labels=C.N_LABELS):
    '''Kiểm tra nghiêm ngặt tensor đầu ra của một nhánh (T hoặc C); lỗi tensor -> ném ngoại lệ dừng cả lượt chấm.'''
    if not isinstance(att_tt, torch.Tensor):
        att_tt = torch.as_tensor(att_tt)
    if not isinstance(hop_tt, torch.Tensor):
        hop_tt = torch.as_tensor(hop_tt)
    if not isinstance(probs, torch.Tensor):
        probs = torch.as_tensor(probs)
    B = int(att_tt.shape[0])
    if tuple(att_tt.shape) != (B, int(n_tokens), int(grid) * int(grid)):
        raise ValueError(f'att_tt sai hinh: {tuple(att_tt.shape)} != {(B, int(n_tokens), int(grid) * int(grid))}')
    if tuple(hop_tt.shape) != (B, int(n_tokens), 4):
        raise ValueError(f'hop_tt sai hinh: {tuple(hop_tt.shape)} != {(B, int(n_tokens), 4)}')
    if tuple(probs.shape) != (B, int(n_labels)):
        raise ValueError(f'probs sai hinh: {tuple(probs.shape)} != {(B, int(n_labels))}')
    if not (bool(torch.isfinite(att_tt).all()) and bool(torch.isfinite(hop_tt).all()) and bool(torch.isfinite(probs).all())):
        raise ValueError('tensor dau ra T/C chua NaN hoac Inf -> DUNG luot cham')
    if bool((att_tt < 0).any()):
        raise ValueError(f'att_tt co phan tu am (min={float(att_tt.min()):.3e}) -> DUNG luot cham')
    s = att_tt.float().sum(-1)
    if bool((s <= 0).any()) or float((s - 1.0).abs().max()) >= 1e-3:
        raise ValueError(f'att_tt tong khong bang 1 (min={float(s.min()):.6f}, max={float(s.max()):.6f}) -> DUNG luot cham')
    if bool(((hop_tt <= 0) | (hop_tt > 1.0)).any()):
        raise ValueError(f'hop_tt cxcywh ngoai (0, 1]: min={float(hop_tt.min()):.4f}, max={float(hop_tt.max()):.4f} -> DUNG luot cham')


def extract_finding_map_and_box(att_tt_img, hop_tt_img, finding_name, token_names=C.TOKENS_91, grid=C.GRID):
    '''Khớp THEO TÊN finding (8 lớp MS-CXR -> 9 token tổn thương) -> (A [grid, grid] float64 tổng 1, pred_xyxy [4] float64 trong [0, 1]).'''
    if finding_name not in token_names:
        raise KeyError(f'finding {finding_name!r} khong co trong danh sach token {token_names}')
    k = tuple(token_names).index(finding_name)
    a_all = np.asarray(att_tt_img, dtype='float64')
    h_all = np.asarray(hop_tt_img, dtype='float64')
    if a_all.shape != (len(token_names), int(grid) * int(grid)) or h_all.shape != (len(token_names), 4):
        raise ValueError(f'anh T/C sai hinh: att={a_all.shape}, hop={h_all.shape}')
    if not (np.isfinite(a_all).all() and np.isfinite(h_all).all()):
        raise ValueError('anh T/C chua NaN/Inf -> DUNG luot cham')
    row = a_all[k]
    if bool((row < 0).any()):
        raise ValueError(f'finding {finding_name}: attention am ({row.min():.3e}) -> DUNG')
    tot = float(row.sum())
    if not np.isfinite(tot) or tot <= 0.0 or abs(tot - 1.0) >= 1e-3:
        raise ValueError(f'finding {finding_name}: tong attention = {tot} khong hop le -> DUNG')
    A = (row / tot).reshape(int(grid), int(grid))
    xyxy = np.clip(G.cxcywh_to_xyxy(h_all[k]), 0.0, 1.0)
    if not (np.isfinite(xyxy).all() and xyxy[2] >= xyxy[0] and xyxy[3] >= xyxy[1]):
        raise ValueError(f'finding {finding_name}: hop du doan khong hop le {xyxy.tolist()} -> DUNG')
    return A, xyxy


class LesionTokenAdapter(nn.Module):
    '''Adapter suy luận đúng đường 78x (`fwd_luong_v2` + `dau_v2`) cho một checkpoint token tổn thương (T hoặc C).'''
    def __init__(self, bb_ft, luong, head, docv, dauv, dnguon, kcd, info):
        super().__init__()
        self.bb_ft = bb_ft
        self.luong = luong
        self.head = head
        self.docv = docv
        self.dauv = dauv
        self.dnguon = dnguon
        self.kcd = kcd
        self.info = info

    @torch.no_grad()
    def forward(self, x, neo=None):
        assert not self.training and not self.luong.training and not self.bb_ft.training, 'adapter phai o eval() -> DUNG'
        assert self.luong.hai_chieu is True and self.luong.cong_tac == {'gp_sang_tt': True, 'tt_sang_gp': True, 'ghi_tt': True}, (
            f'adapter: ghi nguoc / cong tac phai BAT nhu luc suy luan: hai_chieu={self.luong.hai_chieu}, cong_tac={self.luong.cong_tac}')
        B = int(x.shape[0])
        if neo is None:
            neo_t = torch.ones((B,), dtype=torch.float32, device=x.device)
        else:
            neo_t = torch.as_tensor(neo, dtype=torch.float32, device=x.device).reshape(B)
        layers = self.bb_ft.encoder.layer
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=x.is_cuda):
            h = self.bb_ft.embeddings(x)
            for i in range(0, self.luong.tang[0]):
                h = S._out_luong(layers[i](h))
            self.luong.dat_neo(neo_t)
            st = self.luong.bat_dau(B)
            for l in range(self.luong.tang[0], len(layers)):
                h = S._out_luong(layers[l](h))
                h = self.luong.buoc(l, h, st, True)
            h_norm = self.bb_ft.layernorm(h)
            patch = h_norm[:, 1:]
            ra = self.luong.dau_ra(st)
            zv = self.dauv.z(ra['r'])
            lg, h_q, _ = dau_h_v2(self.head, patch, self.docv(self.head.pin, ra['r']))
            dn = self.dnguon.delta(h_q)
            lg = self.kcd(self.dauv.mil(self.dnguon.gop(lg, dn), zv), zv)
            probs = torch.sigmoid(lg.float())
        att_tt = ra['att_tt'][-1].float()
        hop_tt = ra['hop_tt_cac_tang'][-1].float()
        hop_gp = ra['hop_cac_tang'][-1].float()
        box_anat = torch.stack([
            hop_gp[..., 0] - hop_gp[..., 2] / 2,
            hop_gp[..., 1] - hop_gp[..., 3] / 2,
            hop_gp[..., 0] + hop_gp[..., 2] / 2,
            hop_gp[..., 1] + hop_gp[..., 3] / 2,
        ], -1).clamp(0.0, 1.0)
        validate_tc_outputs(att_tt, hop_tt, probs, n_tokens=self.luong.K, grid=int(math.isqrt(patch.shape[1])), n_labels=probs.shape[1])
        return dict(
            att_tt=att_tt.cpu(),
            hop_tt=hop_tt.cpu(),
            probs=probs.cpu(),
            box_anat=box_anat.cpu(),
            co_tt=ra['co_tt'].float().cpu(),
        )


def _kcd_from_state_dict(sd, R):
    idx = sd['idx'].tolist()
    mat_na = sd['mat_na']
    co_dinh = {int(j): torch.nonzero(mat_na[a], as_tuple=True)[0].tolist() for a, j in enumerate(idx)}
    kcd = KenhCoDinh(co_dinh, R)
    kcd.load_state_dict(sd, strict=True)
    return kcd


def load_tc_checkpoint(branch, ckpt_path, cfg_path=None, expect_run=None, expect_md5=None, cfg_md5=None,
                       revision=None, attn=None, base_model_fn=None, head_kwargs=None):
    '''Nạp chặt checkpoint rs_J_bert_dong_ep4.pt của nhánh T hoặc C theo đúng thứ tự C4 + C6 của dung_78x_tt / dung_78x_tt_ghi.'''
    from vindr_bench.checks import safe_load
    from vindr_bench.encoders.raddino import REPO, REVISION
    from vindr_bench.heads.mldecoder import MLDecoder

    assert branch in C.BRANCHES, f'nhanh {branch!r} khong thuoc {C.BRANCHES} -> DUNG'
    expect_run = expect_run or C.BRANCH_RUNS[branch]
    ck, src_ck = safe_load.load_checkpoint(ckpt_path, expect_md5=expect_md5, allow=('torch_version', 'numpy_scalar'))
    assert isinstance(ck, dict), 'checkpoint khong phai dict -> DUNG'
    req_ck = ('bb', 'luong', 'head', 'docv', 'dauv', 'dnguon', 'kcd', 'cfg_d4', 'cfg_tt', 'ema', 'run', 'luot', 'ep')
    missing_ck = [k for k in req_ck if k not in ck]
    assert not missing_ck, f'{branch}: checkpoint thieu khoa {missing_ck} -> DUNG'
    assert not any(k in ck for k in ('bo_o7', 'dua_o', 'bo_o11', 'gop_o')), f'{branch}: checkpoint co module o cat -> DUNG'
    assert ck.get('run') == expect_run and ck.get('luot') == C.TC_LUOT and int(ck.get('ep', -1)) == C.TC_EPOCH - 1, (
        f"{branch}: run={ck.get('run')!r} / luot={ck.get('luot')!r} / ep={ck.get('ep')!r} KHAC ({expect_run!r}, {C.TC_LUOT!r}, {C.TC_EPOCH - 1}) -> DUNG")
    ema = ck.get('ema')
    assert isinstance(ema, dict) and ema.get('trong_so') == 'EMA' and int(ema.get('n', 0)) > 0, (
        f'{branch}: trong so KHONG phai EMA ({ema}) -> DUNG')
    ctt = ck['cfg_tt']
    assert isinstance(ctt, dict) and ctt.get('luot') == branch and tuple(ctt.get('token') or ()) == C.TOKENS_91, (
        f"{branch}: cfg_tt luot={ctt.get('luot')!r} / token={ctt.get('token')} KHAC ({branch!r}, {C.TOKENS_91}) -> DUNG")
    cong_tac = ctt.get('cong_tac') or {}
    assert cong_tac == {'gp_sang_tt': True, 'tt_sang_gp': True, 'ghi_tt': True}, (
        f'{branch}: cong_tac {cong_tac} KHAC mac dinh suy luan BAT het -> DUNG')
    cd4 = ck['cfg_d4']
    assert isinstance(cd4, dict) and cd4.get('ten') == 'dp_ema' and cd4.get('trong_so') == 'EMA', f'{branch}: cfg_d4 {cd4} sai -> DUNG'

    arch = dict(C.DEFAULT_J_ARCH)
    src_cfg = None
    if cfg_path is not None:
        cfj, src_cfg = safe_load.load_checkpoint(cfg_path, expect_md5=cfg_md5, allow=('torch_version', 'numpy_scalar'))
        assert cfj.get('run') == expect_run and cfj.get('luot_79a') == C.TC_LUOT_J and 'cfg_o' not in cfj, (
            f'{branch}: backbone_ft.pt khong phai cua {expect_run} -> DUNG')
        c79, cv2, cv3, cv3b = cfj['cfg_luong'], cfj['cfg_jv2'], cfj['cfg_jv3'], cfj['cfg_jv3b']
        luot_cfg = c79['luot'][c79['luot_chon']]
        arch.update(
            R=int(cfj['hop_tb'].shape[0]),
            tang=tuple(int(x) for x in c79['tang']),
            n_head=int(c79['n_head']),
            ff=int(c79['ff']),
            beta=float(c79['beta']),
            t_mem=float(c79['t_mem']),
            hai_chieu=bool(luot_cfg['hai_chieu']),
            neo=bool(luot_cfg['neo']),
            ghi_nguoc_g=float(cv3['ghi_nguoc_g']),
            tran_ghi_rho=float(cv3b['tran_ghi_rho']),
            view_neo=str(cv2['view_neo']),
        )
        assert torch.equal(cfj['hop_tb'].float().cpu(), ck['luong']['hop_tb'].float().cpu()), f'{branch}: hop_tb cfj != ck -> DUNG'
        if 'cfg_tt' in cfj:
            assert cfj['cfg_tt'].get('luot') == branch and tuple(cfj['cfg_tt'].get('token') or ()) == C.TOKENS_91, (
                f'{branch}: cfg_tt trong backbone_ft.pt khong khop -> DUNG')

    if base_model_fn is not None:
        bb_ft = base_model_fn()
        sd0 = {k: v.clone() for k, v in bb_ft.state_dict().items()}
        bb_ft.load_state_dict(S.doi_ten_dinov2(ck['bb'], sd0), strict=True)
        tv = 'custom'
    else:
        import transformers
        kw = dict(revision=revision or REVISION)
        if attn:
            kw['attn_implementation'] = attn
        bb_ft = transformers.AutoModel.from_pretrained(REPO, **kw)
        sd0 = {k: v.clone() for k, v in bb_ft.state_dict().items()}
        bb_ft.load_state_dict(S.doi_ten_dinov2(ck['bb'], sd0), strict=True)
        lech = max(float((sd0[k].float() - v.float()).abs().max()) for k, v in bb_ft.state_dict().items())
        assert lech > 1e-6, f'{branch}: backbone giong het RAD-DINO goc -> chua nap trong so tinh chinh -> DUNG'
        tv = transformers.__version__

    d = int(bb_ft.config.hidden_size)
    grid = int(C.SIZE // int(bb_ft.config.patch_size))
    hop_gp = ck['luong']['hop_tb'].float().cpu().numpy()
    hop_tt_init = np.asarray(ctt.get('hop_ban_dau') if ctt.get('hop_ban_dau') is not None else ck['luong']['hop_tt_tb'].float().cpu().numpy(), dtype='float32')
    assert hop_gp.shape == (arch['R'], 4) and hop_tt_init.shape == (len(C.TOKENS_91), 4), (hop_gp.shape, hop_tt_init.shape)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        luong = LuongVungNeo(
            hop_gp, d=d, R=arch['R'], tang=arch['tang'], n_head=arch['n_head'], ff=arch['ff'],
            beta=arch['beta'], t_mem=arch['t_mem'], hai_chieu=arch['hai_chieu'], neo=arch['neo'],
            luoi=grid, ckpt=False,
        )
        n_g = S.tang_ghi_nguoc(luong, arch['ghi_nguoc_g'])
        n_t = S.ap_tran_ghi(luong, arch['tran_ghi_rho'])
        n_k = ap_ton_thuong(luong, hop_tt_init, hat=int(ctt.get('hat', 42091)), **cong_tac)
    assert n_g == n_t == len(arch['tang']) and n_k == len(C.TOKENS_91), (n_g, n_t, n_k)
    expected_luong_keys = set(luong.state_dict().keys())
    assert set(ck['luong'].keys()) == expected_luong_keys, (
        f"{branch}: state_dict luong lech khoa: thieu={expected_luong_keys - set(ck['luong'])}, thua={set(ck['luong']) - expected_luong_keys}")
    luong.load_state_dict(ck['luong'], strict=True)

    n_labels = int(ck['dnguon']['w'].shape[0])
    head_kw = dict(head_kwargs or {})
    head = MLDecoder(n_labels, d, **head_kw)
    head.load_state_dict(ck['head'], strict=True)
    d_mld = int(head.pin.out_features)
    docv = M90.DocVung(arch['R'], d, d_mld)
    docv.load_state_dict(ck['docv'], strict=True)
    mil_idx = [int(i) for i in ck['dauv']['mil_idx'].tolist()]
    dauv = M90.DauVung(d, n_labels, mil_idx)
    dauv.load_state_dict(ck['dauv'], strict=True)
    dnguon = NguonNhan(n_labels, d_mld, int(ck['dnguon']['b'].shape[1]))
    dnguon.load_state_dict(ck['dnguon'], strict=True)
    kcd = _kcd_from_state_dict(ck['kcd'], arch['R'])

    info = dict(
        branch=branch,
        run=ck['run'],
        ep=int(ck['ep']) + 1,
        ep_zero_based=int(ck['ep']),
        ema={k: ema.get(k) for k in ('n', 'he_so', 'trong_so')},
        tokens=list(C.TOKENS_91),
        cong_tac=dict(cong_tac),
        arch=dict(arch, tang=list(arch['tang']), grid=grid, d=d),
        ckpt_source=src_ck,
        cfg_source=src_cfg,
        transformers=tv,
    )
    adapter = LesionTokenAdapter(bb_ft, luong, head, docv, dauv, dnguon, kcd, info).eval()
    adapter.requires_grad_(False)
    return adapter


def verify_val_pred_parity(probs_eval, saved_probs_eval, tol=C.PARITY_TOL, what='T'):
    '''Đối chiếu xác suất đầu đọc trong lượt trên các ảnh val được chấm với p_J_bert_dong_s42_ep4.npy của 78x.'''
    a = np.asarray(probs_eval, dtype='float64')
    b = np.asarray(saved_probs_eval, dtype='float64')
    assert a.shape == b.shape and a.ndim == 2 and a.shape[0] > 0, f'{what}: hinh xac suat khong khop {a.shape} vs {b.shape} -> DUNG'
    assert bool(np.isfinite(a).all() and np.isfinite(b).all()), f'{what}: xac suat chua NaN/Inf -> DUNG'
    diff = np.abs(a - b)
    mae = float(diff.mean())
    p999 = float(np.quantile(diff, 0.999))
    mx = float(diff.max())
    assert mae <= float(tol['mae']) and p999 <= float(tol['p999']), (
        f"{what}: xac suat lech p_ ep4 da luu (mae={mae:.3e} > {tol['mae']} hoac p999={p999:.3e} > {tol['p999']}, max={mx:.3e}) -> DUNG")
    return dict(n_images=int(a.shape[0]), mae=mae, p999=p999, max=mx, passed=True)


@torch.no_grad()
def verify_batch_reference_parity(adapter, ref_fn, x, neo, atol_prob=1e-5, atol_att=1e-5, atol_box=1e-5):
    '''Đối chiếu trực tiếp adapter với hàm forward gốc 78x trên một batch cố định (xác suất, attention, hộp) + kiểm nhạy thứ tự ảnh/token.'''
    out = adapter(x, neo)
    ref = ref_fn(x, neo)
    dp = float((out['probs'].float() - ref['probs'].float()).abs().max())
    da = float((out['att_tt'].float() - ref['att_tt'].float()).abs().max())
    db = float((out['hop_tt'].float() - ref['hop_tt'].float()).abs().max())
    assert dp <= atol_prob and da <= atol_att and db <= atol_box, (
        f'batch parity lech forward tham chieu: dp={dp:.3e}, da={da:.3e}, db={db:.3e} -> DUNG')
    perm_checks = {}
    if int(x.shape[0]) >= 2:
        rev_img = float((out['att_tt'] - ref['att_tt'].flip(0)).abs().max())
        perm_checks['image_flip_diff'] = rev_img
    if int(out['att_tt'].shape[1]) >= 2:
        rev_tok = float((out['att_tt'] - ref['att_tt'].flip(1)).abs().max())
        perm_checks['token_flip_diff'] = rev_tok
    return dict(max_prob_diff=dp, max_att_diff=da, max_box_diff=db, **perm_checks)
