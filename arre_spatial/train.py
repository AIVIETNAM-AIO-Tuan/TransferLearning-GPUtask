# -*- coding: utf-8 -*-
"""Bước 3B / 3C — vòng thích nghi (§4.2–§4.3, §5.1–§5.2):
  - image_labels: nhãn ảnh Nodule/Mass từ đích 2B (1 / 0 / -1 unknown) + cổng đếm với khoá 2A.
  - image_loss / cls_term / gate_loss: BCE ảnh có pos_weight (mask unknown); loss gate = phần cls của loss 2B trên logit gate từng tầng, TB 4 tầng.
  - log_batch_rows: 4 lô fit cố định (16 dương + 16 âm sạch) để báo loss / norm gradient từng nguồn.
  - Trainer: 6 epoch (epoch 1 encoder đông cứng; 2–6 mở block 8–11 + LN cuối + region stream), u(t) của hàng C, AdamW hai nhóm, cắt norm 5,
    kiểm gradient ở đầu epoch 2, theo dõi val cuối mỗi epoch (u = 1), báo từng nguồn trên lô cố định, trạng thái resume (optimizer, bước, RNG,
    vân tay khoá), export cuối epoch 6.
Mọi số trong log / tệp là chỉ số tổng hợp; không mã ảnh."""
import contextlib
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from vindr_bench.data import loaders as L
from vindr_bench.r6 import probe as PR

from . import config as C
from . import model as M


class AdaptError(RuntimeError):
    """Đầu vào / kiểm của lượt thích nghi không đạt -> dừng."""


# ---------------------------------------------------------------- nhãn ảnh + loss

def image_labels(cls, summary, split):
    '''cls int8 [N, 1369] (đích đồng thuận 2B) -> (nhãn int8 [N]: 1 / 0 / -1, đếm). Ô 1 chỉ sinh từ ổ đồng thuận, ô -1 chỉ từ singleton
       (detection.encode_image_targets) -> 1 = có ổ đồng thuận; -1 = chỉ singleton (unknown); 0 = phim âm sạch. Cổng: đếm = khoá 2A.'''
    c = np.asarray(cls)
    pos, ign = (c == 1).any(1), (c == -1).any(1)
    lab = np.where(pos, 1, np.where(ign, -1, 0)).astype('int8')
    got = dict(pos=int((lab == 1).sum()), singleton_only=int((lab == -1).sum()), clean_neg=int((lab == 0).sum()))
    want = dict(pos=int(summary[f'{split}_pos_images']), singleton_only=int(summary[f'{split}_singleton_only_images']),
                clean_neg=int(summary[f'{split}_clean_neg_images']))
    if got != want:
        raise AdaptError(f'nhan anh {split} tu dich 2B {got} KHAC khoa 2A {want} -> DUNG')
    return lab, got


def image_pos_weight(lab):
    lab = np.asarray(lab)
    n_pos, n_neg = int((lab == 1).sum()), int((lab == 0).sum())
    if n_pos == 0:
        raise AdaptError('fit khong co anh duong -> DUNG')
    return float(n_neg / n_pos)


def image_loss(logit, lab, pos_weight):
    '''BCE-with-logits có pos_weight, TB trên ảnh có nhãn biết (lab >= 0). Không đồng bộ GPU; lô không có nhãn biết -> 0 (giữ đồ thị).'''
    y = (lab == 1).to(logit.dtype)
    k = (lab >= 0).to(logit.dtype)
    pw = torch.as_tensor(float(pos_weight), dtype=logit.dtype, device=logit.device)
    per = F.binary_cross_entropy_with_logits(logit, y, pos_weight=pw, reduction='none')
    return (per * k).sum() / k.sum().clamp_min(1.0)


def cls_term(logit, y, pos_weight):
    '''= phần cls của probe._cls_reg_terms + _finish (2B): tổng BCE trên ô hữu hiệu / tổng trọng số ô hữu hiệu.'''
    valid = (y >= 0).to(logit.dtype)
    posf = (y == 1).to(logit.dtype)
    pw = float(pos_weight)
    num = (valid * (pw * posf * F.softplus(-logit) + (1.0 - posf) * F.softplus(logit))).sum()
    den = (valid * (pw * posf + (1.0 - posf))).sum()
    return num / den.clamp_min(1e-12)


def gate_loss(logits, y, pos_weight):
    '''§5.2: TB đều 4 tầng của cls_term(logit gate tầng, đích tâm 2B).'''
    return sum(cls_term(z.float(), y, pos_weight) for z in logits) / len(logits)


def log_batch_rows(lab_fit):
    '''4 lô fit cố định: theo hoán vị default_rng(LOG_SEED), lấy 64 phim dương + 64 phim âm sạch đầu tiên; lô b = 16 dương + 16 âm. -> list mảng hàng fit.'''
    perm = np.random.default_rng(C.LOG_SEED).permutation(len(lab_fit))
    k = C.LOG_BATCHES * C.LOG_POS_PER_BATCH
    pos = [int(i) for i in perm if lab_fit[i] == 1][:k]
    neg = [int(i) for i in perm if lab_fit[i] == 0][:k]
    if len(pos) < k or len(neg) < k:
        raise AdaptError(f'khong du phim cho lo co dinh ({len(pos)} duong / {len(neg)} am, can {k}) -> DUNG')
    q = C.LOG_POS_PER_BATCH
    return [np.asarray(pos[b * q:(b + 1) * q] + neg[b * q:(b + 1) * q], dtype='int64') for b in range(C.LOG_BATCHES)]


# ---------------------------------------------------------------- số đo nhỏ (numpy)

def auroc(score, y):
    '''AUROC = Mann–Whitney (hạng trung bình cho điểm hoà) — cùng số với sklearn.roc_auc_score; chỉ dùng phần tử y ∈ {0, 1}.'''
    score, y = np.asarray(score, dtype='float64').reshape(-1), np.asarray(y).reshape(-1)
    k = (y == 0) | (y == 1)
    score, y = score[k], y[k]
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(score, kind='mergesort')
    s = score[order]
    start = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    end = np.r_[start[1:], s.size]
    r = np.empty(s.size, dtype='float64')
    r[order] = np.repeat((start + end - 1) / 2.0 + 1.0, end - start)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def average_precision(score, y):
    '''AP bậc thang (cách của sklearn.average_precision_score: ngưỡng = các điểm phân biệt, giảm dần).'''
    score, y = np.asarray(score, dtype='float64'), np.asarray(y)
    n1 = int((y == 1).sum())
    if n1 == 0:
        return float('nan')
    order = np.argsort(-score, kind='mergesort')
    s, t = score[order], (y[order] == 1).astype('float64')
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(t)[last]
    prec = tp / (last + 1)
    rec = tp / n1
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def box_iou_cxcywh(a, b):
    ax1, ay1, ax2, ay2 = a[..., 0] - a[..., 2] / 2, a[..., 1] - a[..., 3] / 2, a[..., 0] + a[..., 2] / 2, a[..., 1] + a[..., 3] / 2
    bx1, by1, bx2, by2 = b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2, b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    return inter / np.clip(a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter, 1e-12, None)


def box_drift(boxes, ref):
    '''boxes / ref [4 tầng, N, 36, 4] (cx, cy, w, h) -> theo tầng: |delta| TB từng toạ độ + IoU TB.'''
    out = {}
    for k in range(boxes.shape[0]):
        d = np.abs(boxes[k] - ref[k]).reshape(-1, 4).mean(0)
        out[f'tang{C.UNFROZEN_BLOCKS[k]}'] = dict(abs_cx=float(d[0]), abs_cy=float(d[1]), abs_w=float(d[2]), abs_h=float(d[3]),
                                                   iou_tb=float(box_iou_cxcywh(boxes[k], ref[k]).mean()))
    return out


def plain(obj):
    '''Đổi về kiểu nạp được bằng torch.load(weights_only=True): số numpy -> số Python, mảng numpy -> tensor CPU, dict / list / tuple đệ quy
       (giữ NaN, khác audit._jsonable). Kiểu lạ -> lỗi ngay lúc lưu (không để hỏng lúc nạp lại).'''
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(plain(v) for v in obj)
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(obj))
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    raise TypeError(f'plain: kieu {type(obj).__name__} khong luu vao trang thai resume -> DUNG')


# ---------------------------------------------------------------- vòng thích nghi

def _autocast(dev, amp):
    if dev == 'cuda' and amp is not None:
        return torch.autocast('cuda', dtype=amp)
    return contextlib.nullcontext()


def _gpu_peak():
    return torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0


class Trainer:
    '''Một lượt thích nghi (một hàng x một seed). S = phiên (adapt_session.open_session + attach); enc = AdaptedEncoder; heads = AuxHeads.'''

    def __init__(s, S, enc, heads, log=print):
        s.S, s.enc, s.log = S, enc, log
        s.dev, s.amp, s.nw = S['device'], S['amp'], int(S['nw'])
        s.heads = heads.to(s.dev)
        s.arm, s.seed = enc.arm, enc.seed
        s.lp, s.lg = C.LAMBDAS[s.arm]
        inp, cons = S['inp'], S['inp']['consensus']
        s.n_fit, s.n_val = len(inp['fit_ids']), len(inp['val_ids'])
        s.steps = int(math.ceil(s.n_fit / C.ADAPT_BATCH))
        s.y_fit = torch.from_numpy(cons['fit_cls']).to(s.dev)
        s.rt_fit = torch.from_numpy(cons['fit_reg']).to(s.dev)
        s.y_val = torch.from_numpy(cons['val_cls']).to(s.dev)
        s.rt_val = torch.from_numpy(cons['val_reg']).to(s.dev)
        s.lab_fit_np, s.lab_val_np = S['lab_fit'], S['lab_val']
        s.lab_fit = torch.from_numpy(S['lab_fit']).to(s.dev)
        s.lab_val = torch.from_numpy(S['lab_val']).to(s.dev)
        s.pw_cell, s.pw_img = float(cons['pos_weight']), float(S['pw_img'])
        s.ds_fit = list(S['ds_fitval'][:s.n_fit])
        s.ds_val = list(S['ds_fitval'][s.n_fit:])
        s.pos_fit = (cons['fit_cls'] == 1).any(1)
        s.log_rows = log_batch_rows(s.lab_fit_np)
        s.opt = torch.optim.AdamW([dict(params=[p for _, p in enc.declared_params()], lr=C.LR_ENCODER, name='encoder'),
                                   dict(params=list(enc.gate.parameters()) + list(s.heads.parameters()), lr=C.LR_HEADS, name='dau_moi')],
                                  lr=C.LR_HEADS, betas=C.ADAPT_BETAS, eps=C.ADAPT_EPS, weight_decay=C.ADAPT_WEIGHT_DECAY)
        s.epoch_done = 0
        s.monitor, s.source_log, s.checks, s.timing = [], [], {}, dict(epoch_s={})
        s.extra = {}                        # kết quả cần giữ qua resume (A0, phép đo sau thích nghi): chỉ tensor / số / chuỗi
        s.frozen_sha0 = M.frozen_sha256(enc)
        s.start = None
        s.finite = True

    # ---- tiện ích ----
    def _trainable(s):
        ps = [p for _, p in s.enc.declared_params()] + list(s.enc.gate.parameters()) + list(s.heads.parameters())
        return [p for p in ps if p.requires_grad]

    def _groups(s):
        e = s.enc
        return dict(blocks=[p for i in C.UNFROZEN_BLOCKS for p in e.model.encoder.layer[i].parameters()], layernorm=list(e.model.layernorm.parameters()),
                    luong=list(e.luong.parameters()), gate=list(e.gate.parameters()), p0=list(s.heads.p0.parameters()), img=list(s.heads.img.parameters()))

    def _images(s, ds_idx):
        return torch.stack([s.S['ds'][int(i)][0] for i in ds_idx]).to(s.dev)

    def _forward(s, x, rows_t, u, train_enc, y=None, rt=None, lab=None, need=('img', 'patch', 'gate'), retain_out=False):
        '''Một lô: forward encoder (autocast) + đầu phụ float32 + 3 loss. need = nguồn tính CÓ grad; nguồn khác tính không grad (chỉ để báo).'''
        if y is None:
            y, rt, lab = s.y_fit.index_select(0, rows_t), s.rt_fit.index_select(0, rows_t), s.lab_fit.index_select(0, rows_t)
        with _autocast(s.dev, s.amp):
            r = s.enc.forward_core(s.enc.to_native(x), u, train_enc=train_enc)
        out = r['out'].float()
        if retain_out and out.requires_grad:
            out.retain_grad()
        cls_v, patch = out[:, 0], out[:, 1:]
        res = dict(out=out, gate=r['gate'], st=r['st'])
        with (contextlib.nullcontext() if 'img' in need else torch.no_grad()):
            res['L_img'] = image_loss(s.heads.img(cls_v).squeeze(-1), lab, s.pw_img)
        with (contextlib.nullcontext() if 'patch' in need else torch.no_grad()):
            z = s.heads.p0(patch)
            res['L_patch'], res['L_patch_cls'], res['L_patch_reg'] = PR.probe_losses(z, y, rt, s.pw_cell)
        with (contextlib.nullcontext() if 'gate' in need else torch.no_grad()):
            res['L_gate'] = gate_loss(r['gate'], y, s.pw_cell)
        return res

    def _need(s):
        return ('img',) + (('patch',) if s.lp > 0 else ()) + (('gate',) if s.lg > 0 else ())

    def _total(s, r):
        t = r['L_img']
        if s.lp > 0:
            t = t + s.lp * r['L_patch']
        if s.lg > 0:
            t = t + s.lg * r['L_gate']
        return t

    # ---- một epoch ----
    def train_epoch(s, e, limit=None):
        '''Một epoch theo thứ tự lô epoch_order(seed, e). limit = số lô (CHỈ chạy thử trên bản sao; bỏ cổng đủ bước).'''
        t0 = time.time()
        open_ = e not in C.FROZEN_EPOCHS
        n_open = s.enc.open_encoder(open_)
        order = PR.epoch_order(s.seed, e, s.n_fit)
        loader = L.eval_loader(s.S['ds'], [s.ds_fit[i] for i in order], C.ADAPT_BATCH, s.nw, pin_memory=(s.dev == 'cuda'))
        keys = ('total', 'L_img', 'L_patch', 'L_patch_cls', 'L_patch_reg', 'L_gate')
        acc = {k: torch.zeros((), dtype=torch.float64, device=s.dev) for k in keys}
        gns, n_nopos, u_first, u_last = [], 0, None, None
        for b, (x, j) in enumerate(loader):
            rows = order[b * C.ADAPT_BATCH:(b + 1) * C.ADAPT_BATCH]
            if [int(v) for v in j] != [s.ds_fit[i] for i in rows]:
                raise AdaptError('thu tu anh tu bo nap KHAC thu tu lo -> DUNG')
            u = M.u_at(e, b, s.steps)
            u_first = u if u_first is None else u_first
            u_last = u
            rows_t = torch.as_tensor(rows, device=s.dev)
            r = s._forward(x.to(s.dev, non_blocking=True), rows_t, u, open_, need=s._need())
            tot = s._total(r)
            s.opt.zero_grad(set_to_none=True)
            where = f'{s.arm} s{s.seed}, epoch {e}, batch {b + 1}/{s.steps}, u={u:.8f}'
            if not bool(torch.isfinite(tot).all()):
                s.finite = False
                raise AdaptError(f'{where}: loss KHONG huu han -> DUNG truoc backward / AdamW; nap lai checkpoint epoch truoc')
            tot.backward()
            try:
                gn = torch.nn.utils.clip_grad_norm_(s._trainable(), C.CLIP_NORM, error_if_nonfinite=True)
            except RuntimeError as err:
                s.finite = False
                raise AdaptError(f'{where}: norm gradient KHONG huu han -> DUNG truoc AdamW; nap lai checkpoint epoch truoc') from err
            gns.append(gn.detach())
            s.opt.step()
            r['total'] = tot
            for k in keys:
                acc[k] += r[k].detach().double()
            n_nopos += int(not s.pos_fit[rows].any())
            if limit is not None and b + 1 >= int(limit):
                break
        nb = b + 1
        if limit is None and nb != s.steps:
            raise AdaptError(f'epoch {e}: {nb} buoc != {s.steps} -> DUNG')
        g = torch.stack(gns).float().cpu().numpy()
        row = dict(epoch=e, encoder_open=bool(open_), n_open_params=int(n_open), u_first=u_first, u_last=u_last, steps=nb,
                   **{f'train_{k}': float(v.item()) / nb for k, v in acc.items()}, batches_without_pos_center=int(n_nopos),
                   grad_norm_median=float(np.median(g)), grad_norm_p90=float(np.quantile(g, 0.9)), grad_norm_max=float(g.max()),
                   clipped_fraction=float((g > C.CLIP_NORM).mean()))
        s.finite = bool(all(math.isfinite(row[f'train_{k}']) for k in keys) and np.isfinite(g).all())
        row['seconds_train'] = round(time.time() - t0, 2)
        return row

    # ---- kiểm gradient ở đầu epoch 2 (§4.3 mục 6) ----
    def grad_checks(s):
        e = s.enc
        e.open_encoder(True)
        rows = s.log_rows[0]
        x = s._images([s.ds_fit[i] for i in rows])
        rows_t = torch.as_tensor(rows, device=s.dev)
        out = {}

        def run(u):
            for p in s._trainable():
                p.grad = None
            r = s._forward(x, rows_t, u, True, need=('patch',), retain_out=True)
            r['L_patch'].backward()
            gn = lambda ps: float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in ps if p.grad is not None) + 0.0)) if any(  # noqa: E731
                p.grad is not None for p in ps) else None
            res = dict(blocks={str(i): gn(list(e.model.encoder.layer[i].parameters())) for i in C.UNFROZEN_BLOCKS},
                       layernorm=gn(list(e.model.layernorm.parameters())), h_out=float(r['out'].grad[:, 1:].norm()) if r['out'].grad is not None else None,
                       write_proj=gn([p for lop in e.luong.lop for p in lop.ca_h.parameters()]), luong=gn(list(e.luong.parameters())),
                       gate=gn(list(e.gate.parameters())), frozen_grad=any(p.grad is not None for _, p in e.frozen_params()))
            for p in s._trainable():
                p.grad = None
            return res

        out['u0'] = run(0.0)
        a = out['u0']
        ok = all((v or 0.0) > 0 for v in a['blocks'].values()) and (a['h_out'] or 0.0) > 0 and not a['frozen_grad']
        if s.arm in ('B', 'C', 'D'):
            ok = ok and (a['write_proj'] or 0.0) > 0
        out['luong_A'] = None
        if s.arm == 'A':
            out['luong_A'] = 'region stream KHONG nhan gradient tu L_patch (duong ghi tat; loss chi doc patch / CLS)' if not a['luong'] else (
                f"region stream nhan gradient {a['luong']:.3e}")
        if s.arm == 'C':
            out['u05'] = run(0.5)
            ok = ok and (out['u05']['gate'] or 0.0) > 0 and (out['u05']['write_proj'] or 0.0) > 0
        e.open_encoder(False)
        out['dat'] = bool(ok)
        s.checks['grad_epoch2'] = out
        txt = (f"kiem gradient dau epoch 2 (L_patch, lo co dinh 16 duong + 16 am, u 0): block 8-11 " + ' / '.join(f"{v:.2e}" for v in a['blocks'].values())
               + f" | H_out {a['h_out']:.2e} | phep chieu ghi nguoc {a['write_proj'] if a['write_proj'] is None else format(a['write_proj'], '.2e')}"
               + f" | block 0-7 + embeddings: {'CO grad (SAI)' if a['frozen_grad'] else 'khong grad'}"
               + (f" | A: {out['luong_A']}" if s.arm == 'A' else '')
               + (f" | C u 0,5: gate {out['u05']['gate']:.2e}, ghi nguoc {out['u05']['write_proj']:.2e}" if s.arm == 'C' else '')
               + f" -> {'DAT' if ok else 'TRUOT'}")
        s.log('  ' + txt)
        if not ok:
            raise AdaptError('kiem gradient epoch 2 TRUOT -> DUNG, gui Claude dong tren')
        return out

    # ---- báo từng nguồn trên lô cố định (§4.3 mục 3) ----
    def source_report(s, label, u):
        e = s.enc
        flags = [(p, p.requires_grad) for p in list(e.parameters()) + list(s.heads.parameters())]
        e.open_encoder(True)
        groups = s._groups()
        acc = {src: dict(loss=0.0, h_out=0.0, **{g: 0.0 for g in groups}) for src in ('img', 'patch', 'gate')}
        for rows in s.log_rows:
            x = s._images([s.ds_fit[i] for i in rows])
            rows_t = torch.as_tensor(rows, device=s.dev)
            r = s._forward(x, rows_t, u, True, retain_out=True)
            for src, key in (('img', 'L_img'), ('patch', 'L_patch'), ('gate', 'L_gate')):
                for p in s._trainable():
                    p.grad = None
                r['out'].grad = None
                r[key].backward(retain_graph=True)
                acc[src]['loss'] += float(r[key].detach())
                acc[src]['h_out'] += float(r['out'].grad[:, 1:].norm()) if r['out'].grad is not None else 0.0
                for g, ps in groups.items():
                    acc[src][g] += float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in ps if p.grad is not None) + 0.0)) if any(
                        p.grad is not None for p in ps) else 0.0
            del r
        for p in s._trainable():
            p.grad = None
        for p, f in flags:
            p.requires_grad_(f)
        n = len(s.log_rows)
        rows_out = []
        for src, a in acc.items():
            lam = 1.0 if src == 'img' else (s.lp if src == 'patch' else s.lg)
            rows_out.append(dict(moc=label, u=float(u), nguon=src, lambda_=lam, loss=a['loss'] / n, grad_h_out=a['h_out'] / n,
                                 **{f'grad_{g}': a[g] / n for g in groups}))
        s.source_log.extend(rows_out)
        return rows_out

    # ---- val (u = 1) ----
    @torch.no_grad()
    def val_pass(s, u=C.U_INFER, collect=True, keep_feats=False, diag_mode=None, prior=None, rows=None,
                 gate_cache=None, gate_donors=None, gate_dtype='float16'):
        '''-> dict: p0 [Nv, 1369, 5] float32, img [Nv], gate [4, Nv, 1369] float16 (sigmoid), boxes [4, Nv, 36, 4], ghi (per-ảnh / per-token),
           loss val; keep_feats: patch export float16 [Nv, 1369, 768] trên GPU (chấm đầu đã học ở chế độ gate khác).'''
        e = s.enc
        gate_dtype = np.dtype(gate_dtype)
        if gate_dtype not in (np.dtype('float16'), np.dtype('float32')):
            raise AdaptError('gate_dtype phai float16 / float32 -> DUNG')
        if diag_mode == 'hoan_doi':
            want = (len(C.UNFROZEN_BLOCKS), s.n_val, C.N_CELLS)
            if not isinstance(gate_cache, torch.Tensor) or gate_cache.device.type != 'cpu' or gate_cache.dtype != torch.float32 or tuple(gate_cache.shape) != want:
                raise AdaptError(f'hoan_doi: gate_cache phai tensor float32 CPU {want} -> DUNG')
            donors = np.asarray(gate_donors)
            if (donors.dtype != np.dtype('int64') or donors.shape != (s.n_val,) or
                    not np.array_equal(np.sort(donors), np.arange(s.n_val)) or np.any(donors == np.arange(s.n_val))):
                raise AdaptError('hoan_doi: gate_donors phai hoan vi int64 cua toan val, khong tu ghep -> DUNG')
        rows = list(range(s.n_val)) if rows is None else list(rows)
        loader = L.eval_loader(s.S['ds'], [s.ds_val[i] for i in rows], C.VAL_BATCH, s.nw, pin_memory=(s.dev == 'cuda'))
        nv = len(rows)
        p0 = np.empty((nv, C.N_CELLS, C.HEAD_OUT), dtype='float32')
        img = np.empty(nv, dtype='float32')
        gate = np.empty((len(C.UNFROZEN_BLOCKS), nv, C.N_CELLS), dtype=gate_dtype)
        boxes = np.empty((len(C.UNFROZEN_BLOCKS), nv, 36, 4), dtype='float32')
        per_img = {k: np.zeros((len(C.UNFROZEN_BLOCKS), nv), dtype='float32') for k in ('h_norm', 'post_all', 'post_cls', 'pre_cls', 'ratio', 'cap_hit')}
        per_tok = {k: np.zeros((len(C.UNFROZEN_BLOCKS), nv, C.N_CELLS), dtype='float16') for k in ('pre_tok', 'gate_tok', 'post_tok')}
        feats = torch.empty((nv, C.N_CELLS, C.FEATURE_DIM), dtype=torch.float16, device=s.dev) if keep_feats else None
        acc_p = PR._SetLoss(1)
        li = lg = 0.0
        n_known = 0.0
        pos = 0
        cand_all = s.y_val >= -1
        for x, j in loader:
            B = int(x.shape[0])
            sl = slice(pos, pos + B)
            if [int(v) for v in j] != [s.ds_val[i] for i in rows[sl]]:
                raise AdaptError('thu tu anh val tu bo nap KHAC danh sach yeu cau -> DUNG')
            rr = torch.as_tensor(rows[sl], device=s.dev)
            if diag_mode is not None:
                e.diag = dict(mode=diag_mode, prior=prior, cand=cand_all.index_select(0, rr))
                if diag_mode == 'hoan_doi':
                    donor_rows = torch.as_tensor(donors[np.asarray(rows[sl], dtype='int64')], dtype=torch.long)
                    e.diag['donor_gate'] = gate_cache.index_select(1, donor_rows)
            rec = [] if collect else None
            try:
                with _autocast(s.dev, s.amp):
                    r = e.forward_core(e.to_native(x.to(s.dev, non_blocking=True)), u, False, rec=rec)
            finally:
                e.diag = None
            out = r['out'].float()
            y, rt, lab = s.y_val.index_select(0, rr), s.rt_val.index_select(0, rr), s.lab_val.index_select(0, rr)
            z = s.heads.p0(out[:, 1:])
            acc_p.add(z, y, rt, s.pw_cell)
            zi = s.heads.img(out[:, 0]).squeeze(-1)
            k = float((lab >= 0).sum())
            li += float(image_loss(zi, lab, s.pw_img)) * k
            n_known += k
            lg += float(gate_loss(r['gate'], y, s.pw_cell)) * B
            p0[sl] = z.cpu().numpy()
            img[sl] = zi.float().cpu().numpy()
            for k_, zg in enumerate(r['gate']):
                gate[k_, sl] = torch.sigmoid(zg.float()).cpu().numpy().astype(gate_dtype)
            for k_, hb in enumerate(r['st']['hop_cac_tang']):
                boxes[k_, sl] = hb.float().cpu().numpy()
            if collect:
                for k_, d in enumerate(rec):
                    for key in per_img:
                        if key in d:
                            per_img[key][k_, sl] = d[key].float().cpu().numpy()
                    for key, dst in (('pre_tok', 'pre_tok'), ('gate_tok', 'gate_tok'), ('post_tok', 'post_tok')):
                        if key in d:
                            per_tok[dst][k_, sl] = d[key].float().cpu().numpy().astype('float16')
            if keep_feats:
                feats[sl] = out[:, 1:].to(torch.float16)
            pos += B
        assert pos == nv
        return dict(p0=p0, img=img, gate=gate, boxes=boxes, per_img=per_img, per_tok=per_tok, feats=feats, rows=rows,
                    loss_patch=acc_p.value(), loss_img=li / max(1.0, n_known), loss_gate=lg / max(1, nv))

    def val_summary(s, v, epoch):
        inp = s.S['inp']
        ids = [inp['val_ids'][i] for i in v['rows']]
        vm = PR.val_metrics(PR.decode(v['p0'], ids, inp['size_map']), ids, inp['val_gt'], inp['val_sing'])
        lab = s.lab_val_np[v['rows']]
        kn = lab >= 0
        row = dict(epoch=epoch, val_p0_ap50=vm['ap50_ignore_on'], val_p0_ap50_ignore_off=vm['ap50_ignore_off'], val_p0_recall_at_1fp=vm['recall_at_1fp'],
                   val_img_auroc=auroc(v['img'][kn], lab[kn]), val_img_ap=average_precision(v['img'][kn], lab[kn]), val_loss_img=v['loss_img'],
                   val_loss_patch=v['loss_patch'], val_loss_gate=v['loss_gate'])
        for k, l in enumerate(C.UNFROZEN_BLOCKS):
            row[f'ghi_ti_le_tb_tang{l}'] = float(v['per_img']['ratio'][k].mean())
            row[f'cham_tran_tang{l}'] = float(v['per_img']['cap_hit'][k].mean())
            row[f'ghi_sau_tran_tb_tang{l}'] = float((v['per_img']['post_all'][k] / np.clip(v['per_img']['h_norm'][k], 1e-12, None)).mean())
        if s.start is not None:
            for ref_name, ref in (('so_voi_dau', s.start['boxes']), ('so_voi_goc', s.start.get('boxes_goc'))):
                if ref is None:
                    continue
                dr = box_drift(v['boxes'], ref)
                last = dr[f'tang{C.UNFROZEN_BLOCKS[-1]}']
                row[f'drift_{ref_name}_iou_tang11'] = last['iou_tb']
                row[f'drift_{ref_name}_abs_cx_tang11'] = last['abs_cx']
        return row

    # ---- trước epoch 1 ----
    def begin(s):
        '''Trước epoch 1: val ở trạng thái XUẤT PHÁT (u = 0: hàng C = đường ghi thường = checkpoint gốc; gate chưa học không tác động) -> hộp
           anatomy gốc cho drift + báo từng nguồn lúc khởi đầu.'''
        t0 = time.time()
        v = s.val_pass(u=0.0)
        s.start = dict(boxes=v['boxes'])
        if s.arm == 'A':                                  # hộp của checkpoint gốc ở chế độ ghi thường (B) trên cùng ảnh
            s.enc.write = True
            try:
                s.start['boxes_goc'] = s.val_pass(u=0.0, collect=False)['boxes']
            finally:
                s.enc.write = False
        row = s.val_summary(v, 0)
        row.update(epoch=0, seconds_val=round(time.time() - t0, 2))
        s.monitor.append(row)
        s.source_report('khoi_dau', 0.0)
        return row

    def run_epoch(s, e):
        if e == C.FROZEN_EPOCHS[-1] + 1:
            s.grad_checks()
        row = s.train_epoch(e)
        s.enc.open_encoder(False)
        if not s.finite:
            s.monitor.append(row)
            raise AdaptError(f'epoch {e}: loss / gradient KHONG huu han -> DUNG')
        sha = M.frozen_sha256(s.enc)
        row['frozen_unchanged'] = bool(sha == s.frozen_sha0)
        row['all_eval'] = bool(M.all_eval(s.enc))
        if not (row['frozen_unchanged'] and row['all_eval']):
            raise AdaptError(f"epoch {e}: block 0-7 / embeddings {'DOI' if not row['frozen_unchanged'] else 'giu'}, eval {row['all_eval']} -> DUNG")
        t1 = time.time()
        v = s.val_pass()
        row.update(s.val_summary(v, e))
        row['seconds_val'] = round(time.time() - t1, 2)
        u_next = M.u_at(e + 1, 0, s.steps)
        s.source_report(f'cuoi_epoch_{e}', u_next)
        row['peak_gib'] = _gpu_peak() / 2 ** 30
        s.monitor.append(row)
        s.epoch_done = e
        s.timing['epoch_s'][str(e)] = round(time.time() - t1 + row['seconds_train'], 2)
        s.log(f"  [{s.arm} s{s.seed}] epoch {e}/{C.ADAPT_EPOCHS} ({'mo block 8-11 + LN + luong' if row['encoder_open'] else 'encoder dong cung'}, u "
              f"{row['u_first']:.2f}->{row['u_last']:.2f}): loss {row['train_total']:.4f} (anh {row['train_L_img']:.4f} | patch {row['train_L_patch']:.4f} | "
              f"gate {row['train_L_gate']:.4f}) | norm grad trung vi {row['grad_norm_median']:.2f}, cat {row['clipped_fraction']:.0%} | lo khong tam duong "
              f"{row['batches_without_pos_center']} | val: AP50 P0 {row['val_p0_ap50']:.3f}, AUROC anh {row['val_img_auroc']:.3f}, ghi/h tang 11 "
              f"{row['ghi_sau_tran_tb_tang11']:.3f}, cham tran {row['cham_tran_tang11']:.0%}"
              + (f", IoU hop so voi dau {row['drift_so_voi_dau_iou_tang11']:.3f}" if 'drift_so_voi_dau_iou_tang11' in row else '')
              + f" | {row['seconds_train']:.0f} + {row['seconds_val']:.0f} s")
        return row, v

    # ---- resume / export ----
    def state(s, lock_sha):
        '''Trạng thái resume (§9.1: optimizer, bước u(t) = epoch_done x bước mỗi epoch, RNG, vân tay khoá) — chỉ tensor / số / chuỗi (nạp được
           với torch.load(weights_only=True)). Không có RNG numpy: vòng học không rút số ngẫu nhiên nào ngoài thứ tự lô (tất định theo seed, epoch).'''
        start = None if s.start is None else {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in s.start.items() if v is not None}
        return dict(lock_sha256=lock_sha, arm=s.arm, seed=s.seed, epoch_done=s.epoch_done, global_step=s.epoch_done * s.steps, steps_per_epoch=s.steps,
                    enc=s.enc.trainable_state(), heads={k: v.detach().cpu().clone() for k, v in s.heads.state_dict().items()}, opt=s.opt.state_dict(),
                    monitor=plain(s.monitor), source_log=plain(s.source_log), checks=plain(s.checks), timing=plain(s.timing), extra=plain(s.extra),
                    start=start, rng=dict(torch=torch.get_rng_state(), cuda=(torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)))

    def load_state(s, st, lock_sha):
        if st.get('lock_sha256') != lock_sha or st.get('arm') != s.arm or int(st.get('seed', -1)) != s.seed or int(st.get('steps_per_epoch', -1)) != s.steps:
            raise AdaptError(f"tep resume cua khoa {str(st.get('lock_sha256'))[:12]} / hang {st.get('arm')} / seed {st.get('seed')} KHAC luot nay -> DUNG")
        done, step = st.get('epoch_done'), st.get('global_step')
        if type(done) is not int or not 0 <= done <= C.ADAPT_EPOCHS or type(step) is not int or step != done * s.steps:
            raise AdaptError(f'resume: epoch_done {done!r} / global_step {step!r} KHAC ranh gioi epoch hop le (0..{C.ADAPT_EPOCHS}, {s.steps} buoc/epoch) -> DUNG truoc khi nap trong so')
        s.enc.load_trainable_state(st['enc'])
        s.heads.load_state_dict(st['heads'], strict=True)
        s.opt.load_state_dict(st['opt'])
        s.epoch_done = done
        s.monitor, s.source_log, s.checks, s.timing = st['monitor'], st['source_log'], st['checks'], st['timing']
        s.extra = st.get('extra') or {}
        s.start = None if st['start'] is None else {k: v.numpy() for k, v in st['start'].items()}
        torch.set_rng_state(st['rng']['torch'])
        if st['rng'].get('cuda') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st['rng']['cuda'])
        if M.frozen_sha256(s.enc) != s.frozen_sha0:
            raise AdaptError('resume: block 0-7 / embeddings KHAC trang thai nguon -> DUNG')
        return s.epoch_done

    def export(s, lock_sha, source):
        '''§4.3 mục 5: encoder cuối epoch 6 (phần thay đổi + gate; phần đông cứng = tệp nguồn md5 ghim) và đầu phụ (P0 + đầu ảnh) RIÊNG.'''
        if s.epoch_done != C.EXPORT_EPOCH:
            raise AdaptError(f'export o epoch {s.epoch_done} != {C.EXPORT_EPOCH} -> DUNG')
        st = s.enc.trainable_state()
        enc = dict(schema_version=C.SCHEMA_VERSION, lock_sha256=lock_sha, arm=s.arm, seed=s.seed, epoch=s.epoch_done, write_mode=C.WRITE_MODE[s.arm],
                   u_infer=C.U_INFER, source=source, frozen_sha256=s.frozen_sha0, state=st, state_sha256=M.tensors_sha256(st.items()),
                   param_counts=s.enc.param_counts())
        aux = dict(schema_version=C.SCHEMA_VERSION, lock_sha256=lock_sha, arm=s.arm, seed=s.seed, epoch=s.epoch_done,
                   p0={k: v.detach().cpu().clone() for k, v in s.heads.p0.state_dict().items()},
                   img={k: v.detach().cpu().clone() for k, v in s.heads.img.state_dict().items()})
        aux['p0_sha256'] = M.tensors_sha256(aux['p0'].items())
        return enc, aux
