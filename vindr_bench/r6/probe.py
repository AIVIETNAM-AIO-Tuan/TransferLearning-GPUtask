# -*- coding: utf-8 -*-
"""Đầu dò patch `Linear(768, 5)` của Bước 2B (ArrE R6 §2B.2 + §2C.2–§2C.3) — phần torch:
  - extract_patch_features: token patch tầng cuối (qua layernorm cuối) của lớp bọc đông cứng, eval + no_grad, autocast bf16 trên CUDA như Ver2,
    lưu float16 [N, 1369, 768]; dừng nếu không hữu hạn sau khi đổi kiểu.
  - init_head / epoch_order: khởi tạo head và thứ tự lô CHỈ phụ thuộc seed (sinh trên CPU) -> trùng giữa mọi encoder; băm để lượt chấm kiểm.
  - probe_losses: BCE-with-logits có pos_weight, chuẩn hoá theo tổng trọng số ô hữu hiệu + SmoothL1 trên ô dương; nhánh từng bác sĩ = trung bình
    đều loss của 3 bản đích (cùng logit) trước backward.
  - train_run: AdamW lr 1e-3, wd 1e-4, lô 32, đủ 10 epoch, chụp head cuối mỗi epoch, head cuối = TRUNG BÌNH trọng số epoch 6–10. Val mỗi epoch chỉ
    để theo dõi (loss, AP50 ignore bật / tắt, recall tại 1 FP/phim) — không chọn gì.
  - decode / val_metrics / pack_predictions: giải mã + NMS (decode_and_nms_fast), chấm val, đóng gói dự đoán theo CHỈ SỐ ảnh (không mã ảnh)."""
import hashlib
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from . import detection as DET


# ---------------------------------------------------------------- trích đặc trưng

@torch.no_grad()
def extract_patch_features(enc, dataset, indices, device, amp=None, batch_size=C.EXTRACT_BATCH, num_workers=0, out=None, log=None):
    '''Token patch tầng cuối [len(indices), 1369, 768] float16 trên `out.device` (mặc định `device`). dataset[i] -> (ảnh [3, 518, 518] chuẩn hoá
       ImageNet, i). -> (tensor, thống kê: mean / std / max|x| / số ảnh / giây).'''
    from ..data import loaders as L
    idx = [int(i) for i in indices]
    n = len(idx)
    if out is None:
        out = torch.empty((n, C.N_CELLS, C.FEATURE_DIM), dtype=torch.float16, device=device)
    assert tuple(out.shape) == (n, C.N_CELLS, C.FEATURE_DIM) and out.dtype == torch.float16, (tuple(out.shape), out.dtype)
    was_training = enc.training
    enc.eval()
    loader = L.eval_loader(dataset, idx, batch_size, num_workers, pin_memory=(device == 'cuda'))
    s1 = torch.zeros((), dtype=torch.float64, device=device)
    s2 = torch.zeros((), dtype=torch.float64, device=device)
    mx = torch.zeros((), dtype=torch.float32, device=device)
    pos, t0 = 0, time.time()
    for x, j in loader:
        jj = [int(v) for v in j]
        assert jj == idx[pos:pos + len(jj)], 'thu tu anh tu bo nap KHAC danh sach yeu cau -> DUNG'
        x = x.to(device, non_blocking=True)
        if device == 'cuda' and amp is not None:
            with torch.autocast('cuda', dtype=amp):
                p = enc.get_intermediate_layers(x, 1, return_class_token=False)[0]
        else:
            p = enc.get_intermediate_layers(x, 1, return_class_token=False)[0]
        assert tuple(p.shape) == (len(jj), C.N_CELLS, C.FEATURE_DIM), f'dac trung {tuple(p.shape)} != (B, {C.N_CELLS}, {C.FEATURE_DIM}) -> DUNG'
        h = p.to(torch.float16)
        if not bool(torch.isfinite(h).all()):
            raise FloatingPointError('dac trung patch KHONG huu han sau khi doi float16 -> DUNG')
        hf = h.float()
        s1 += hf.sum(dtype=torch.float64)
        s2 += (hf * hf).sum(dtype=torch.float64)
        mx = torch.maximum(mx, hf.abs().max())
        out[pos:pos + len(jj)].copy_(h, non_blocking=True)
        pos += len(jj)
    assert pos == n, f'trich {pos} / {n} anh -> DUNG'
    if was_training:
        enc.train()
    if device == 'cuda':
        torch.cuda.synchronize()
    m = n * C.N_CELLS * C.FEATURE_DIM
    mean = float(s1.item() / max(1, m))
    std = float(math.sqrt(max(0.0, s2.item() / max(1, m) - mean * mean)))
    sec = time.time() - t0
    st = dict(n_images=n, mean=mean, std=std, max_abs=float(mx.item()), seconds=round(sec, 2), images_per_second=(n / sec if sec > 0 else float('nan')))
    if log:
        log(f'  trich dac trung {n:,} anh: {sec / 60:.1f} phut ({st["images_per_second"]:.0f} anh/s) | TB {mean:+.3f}, SD {std:.3f}, max|x| {st["max_abs"]:.1f}')
    return out, st


# ---------------------------------------------------------------- khởi tạo + thứ tự lô (chỉ phụ thuộc seed)

def init_head(seed):
    '''W [5, 768], b [5] ~ U(-1/sqrt(768), 1/sqrt(768)) (khoảng init mặc định của nn.Linear), sinh trên CPU bằng torch.Generator(seed).'''
    g = torch.Generator().manual_seed(int(seed))
    bound = 1.0 / math.sqrt(C.FEATURE_DIM)
    W = (torch.rand((C.HEAD_OUT, C.FEATURE_DIM), generator=g, dtype=torch.float32) * 2.0 - 1.0) * bound
    b = (torch.rand((C.HEAD_OUT,), generator=g, dtype=torch.float32) * 2.0 - 1.0) * bound
    return W, b


def tensor_sha256(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def epoch_order(seed, epoch, n):
    '''Hoán vị fit của epoch `epoch` (1..10) — CHỈ phụ thuộc (seed, epoch, n): trùng giữa encoder.'''
    return np.random.default_rng([int(seed), int(epoch)]).permutation(int(n)).astype('int64')


def order_sha256(seed, n, epochs=C.EPOCHS_2B):
    return tensor_sha256(*[epoch_order(seed, e, n) for e in range(1, int(epochs) + 1)])


# ---------------------------------------------------------------- loss

def _cls_reg_terms(z, y, rt, pos_weight):
    '''z [B, N, 5] fp32; y [B, N] int8 (1 / 0 / -1 / -2); rt [B, N, 4] -> (tử số BCE, mẫu số trọng số, tổng SmoothL1 trên ô dương, số phần tử hồi
       quy = 4 x số ô dương) — tensor vô hướng, không đồng bộ GPU. Ô ignore / ngoài khung: trọng số 0; ô không dương: hồi quy x 0.'''
    logit = z[..., 0]
    valid = (y >= 0).to(z.dtype)
    posf = (y == 1).to(z.dtype)
    pw = float(pos_weight)
    num = (valid * (pw * posf * F.softplus(-logit) + (1.0 - posf) * F.softplus(logit))).sum()
    den = (valid * (pw * posf + (1.0 - posf))).sum()
    sl1 = F.smooth_l1_loss(z[..., 1:], rt.to(z.dtype), beta=C.PROBE_RECIPE_2B['smooth_l1_beta'], reduction='none').sum(-1)
    rsum = (sl1 * posf).sum()
    rcnt = posf.sum() * 4.0
    return num, den, rsum, rcnt


def _finish(num, den, rsum, rcnt):
    '''cls = tử / mẫu (mẫu 0 -> 0); reg = tổng / số phần tử (lô không có ô dương -> 0).'''
    return num / den.clamp_min(1e-12), rsum / rcnt.clamp_min(1.0)


def probe_losses(z, y, rt, pos_weight):
    '''Loss một lô. y [B, N] (đồng thuận) hoặc [B, 3, N] (từng bác sĩ: trung bình đều 3 loss). -> (tổng, cls, reg) tensor vô hướng.'''
    if y.dim() == 2:
        cls, reg = _finish(*_cls_reg_terms(z, y, rt, pos_weight))
        return cls + reg, cls, reg
    R = y.shape[1]
    parts = [_finish(*_cls_reg_terms(z, y[:, s], rt[:, s], pos_weight)) for s in range(R)]
    cls = sum(p[0] for p in parts) / R
    reg = sum(p[1] for p in parts) / R
    return cls + reg, cls, reg


class _SetLoss:
    '''Loss trên CẢ một tập (val): cộng tử / mẫu / tổng hồi quy qua các khúc rồi chia một lần (không trung bình theo lô).'''
    def __init__(self, n_slots):
        self.R = n_slots
        self.acc = [[0.0, 0.0, 0.0, 0] for _ in range(max(1, n_slots))]

    def add(self, z, y, rt, pos_weight):
        if y.dim() == 2:
            pairs = [(y, rt)]
        else:
            pairs = [(y[:, s], rt[:, s]) for s in range(y.shape[1])]
        for a, (yy, rr) in zip(self.acc, pairs):
            num, den, rsum, rcnt = (float(v) for v in _cls_reg_terms(z, yy, rr, pos_weight))
            a[0] += num; a[1] += den; a[2] += rsum; a[3] += rcnt

    def value(self):
        vals = []
        for num, den, rsum, rcnt in self.acc:
            vals.append((num / den if den > 0 else 0.0) + (rsum / rcnt if rcnt > 0 else 0.0))
        return float(sum(vals) / len(vals))


# ---------------------------------------------------------------- suy luận + giải mã + chấm val

class CandCache:
    def __init__(self):
        self._c = {}

    def __call__(self, W, H):
        k = (int(W), int(H))
        if k not in self._c:
            self._c[k] = DET.candidate_mask(W, H)
        return self._c[k]


@torch.no_grad()
def head_outputs(feats, rows, W, b, chunk=C.PREDICT_CHUNK, losses=()):
    '''Đầu ra head [len(rows), 1369, 5] float32 (numpy) trên các hàng `rows` của kho đặc trưng; `losses` = [(_SetLoss, y_rows, rt_rows, pw)] cộng
       loss trên cùng lượt (y_rows / rt_rows đã cắt theo `rows`, cùng thiết bị với feats).'''
    dev = feats.device
    Wd, bd = W.to(dev), b.to(dev)
    rows = torch.as_tensor(np.asarray(rows, dtype='int64'), device=dev)
    out = np.empty((int(rows.numel()), C.N_CELLS, C.HEAD_OUT), dtype='float32')
    for s in range(0, int(rows.numel()), int(chunk)):
        r = rows[s:s + int(chunk)]
        z = F.linear(feats.index_select(0, r).float(), Wd, bd)
        for acc, y, rt, pw in losses:
            acc.add(z, y[s:s + int(chunk)], rt[s:s + int(chunk)], pw)
        out[s:s + int(r.numel())] = z.float().cpu().numpy()
    return out


def decode(outputs, ids, size_map, cache=None):
    '''Đầu ra head [N, 1369, 5] -> {iid: dict(boxes, scores, cell_ids)} (decode + clip + NMS 0,5, tối đa 100 / ảnh).'''
    cache = cache or CandCache()
    preds = {}
    for k, iid in enumerate(ids):
        W, H = size_map[iid]
        d = DET.decode_and_nms_fast(cache(W, H), outputs[k, :, 0], outputs[k, :, 1:], W, H)
        preds[iid] = dict(boxes=d['boxes'], scores=d['scores'], cell_ids=d['cell_ids'])
    return preds


def val_metrics(preds, val_ids, val_gt, val_sing, full=False):
    '''AP50 val với ignore singleton BẬT (quy ước 2A) và TẮT, số detection bị ignore, số phim có detection bị ignore; full: thêm AP75 + recall theo cỡ.'''
    on = DET.evaluate_detections(val_ids, val_gt, preds, singletons_by_img=val_sing, iou_thr=C.EVAL_IOU_50, ignore_singletons=True)
    off = DET.evaluate_detections(val_ids, val_gt, preds, singletons_by_img=None, iou_thr=C.EVAL_IOU_50, ignore_singletons=False)
    n_img_ign = 0
    for iid in val_ids:
        sb = val_sing.get(iid)
        if sb is None or np.asarray(sb).reshape(-1, 4).shape[0] == 0:
            continue
        p = preds.get(iid) or {}
        m = DET.match_single_image(p.get('boxes', np.zeros((0, 4))), p.get('scores', np.zeros(0)), val_gt.get(iid, np.zeros((0, 4))), sb,
                                   iou_thr=C.EVAL_IOU_50, ignore_singletons=True, pred_tie_ids=p.get('cell_ids'))
        n_img_ign += int(bool(m['is_ignore'].any()))
    out = dict(ap50_ignore_on=on['ap'], ap50_ignore_off=off['ap'], recall_at_1fp=on['recall_at_1fp'], recall_at_1fp_ignore_off=off['recall_at_1fp'],
               max_recall=on['max_recall'], n_detections=on['n_detections_total'], n_ignored_detections=on['n_ignored_singleton'],
               n_images_with_ignored_detections=n_img_ign, n_gt=on['n_gt'])
    if full:
        e75 = DET.evaluate_detections(val_ids, val_gt, preds, singletons_by_img=val_sing, iou_thr=C.EVAL_IOU_75, ignore_singletons=True)
        out.update(ap75_ignore_on=e75['ap'], size_recall_max=on['size_recall_max'], size_recall_at_1fp=on['size_recall_at_1fp'],
                   size_counts=on['size_counts'])
    return out


# ---------------------------------------------------------------- học một lượt (recipe x seed)

def train_run(feats, fit_rows, val_rows, fit_t, val_t, val_cons_t, pos_weight, pos_weight_cons, seed, recipe, val_ids, val_gt, val_sing, size_map,
              device, epochs=C.EPOCHS_2B, log=None):
    '''Một lượt head. feats: kho float16 [N_all, 1369, 768]; fit_rows / val_rows: hàng của fit / val trong kho; fit_t / val_t = (y, rt) đích của
       recipe (đồng thuận: [n, 1369]; từng bác sĩ: [n, 3, 1369]) trên cùng thiết bị với feats; val_cons_t = đích đồng thuận của val (loss so được giữa
       recipe). -> dict(recipe, seed, init/order sha, finite, epochs: [...], epoch_heads, avg_head, final).'''
    assert recipe in C.RECIPES
    rc = C.PROBE_RECIPE_2B
    n_fit = len(fit_rows)
    W0, b0 = init_head(seed)
    init_sha = tensor_sha256(W0, b0)
    dev = feats.device
    W = W0.clone().to(dev).requires_grad_(True)
    b = b0.clone().to(dev).requires_grad_(True)
    opt = torch.optim.AdamW([W, b], lr=rc['lr'], betas=tuple(rc['betas']), eps=rc['eps'], weight_decay=rc['weight_decay'])
    fit_rows_t = torch.as_tensor(np.asarray(fit_rows, dtype='int64'), device=dev)
    y_fit, rt_fit = fit_t
    cache = CandCache()
    epochs_log, heads, finite = [], [], True
    old_prec = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        for e in range(1, int(epochs) + 1):
            t0 = time.time()
            order = torch.as_tensor(epoch_order(seed, e, n_fit), device=dev)
            tl = torch.zeros((), dtype=torch.float64, device=dev)
            tc = torch.zeros((), dtype=torch.float64, device=dev)
            tr = torch.zeros((), dtype=torch.float64, device=dev)
            nb = 0
            for s in range(0, n_fit, int(rc['batch_size'])):
                bi = order[s:s + int(rc['batch_size'])]
                x = feats.index_select(0, fit_rows_t.index_select(0, bi)).float()
                z = F.linear(x, W, b)
                loss, cls, reg = probe_losses(z, y_fit.index_select(0, bi), rt_fit.index_select(0, bi), pos_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tl += loss.detach().double(); tc += cls.detach().double(); tr += reg.detach().double()
                nb += 1
            tl_v, tc_v, tr_v = float(tl.item()) / nb, float(tc.item()) / nb, float(tr.item()) / nb
            Wc, bc = W.detach().cpu().clone(), b.detach().cpu().clone()
            heads.append((Wc.numpy(), bc.numpy()))
            ok = math.isfinite(tl_v) and bool(torch.isfinite(Wc).all()) and bool(torch.isfinite(bc).all())
            row = dict(epoch=e, train_loss=tl_v, train_cls=tc_v, train_reg=tr_v)
            if ok:
                acc = _SetLoss(1 if val_t[0].dim() == 2 else val_t[0].shape[1])
                acc_c = _SetLoss(1)
                outs = head_outputs(feats, val_rows, Wc, bc, losses=[(acc, val_t[0], val_t[1], pos_weight),
                                                                    (acc_c, val_cons_t[0], val_cons_t[1], pos_weight_cons)])
                vm = val_metrics(decode(outs, val_ids, size_map, cache), val_ids, val_gt, val_sing)
                row.update(val_loss=acc.value(), val_loss_consensus=acc_c.value(), val_ap50_ignore_on=vm['ap50_ignore_on'],
                           val_ap50_ignore_off=vm['ap50_ignore_off'], val_recall_at_1fp=vm['recall_at_1fp'],
                           val_n_ignored_detections=vm['n_ignored_detections'])
            row['seconds'] = round(time.time() - t0, 2)
            epochs_log.append(row)
            if log:
                log(f"    [{recipe} s{seed}] epoch {e:2d}/{epochs}: loss train {tl_v:.4f} (cls {tc_v:.4f} + reg {tr_v:.4f})"
                    + (f" | val loss {row['val_loss']:.4f} | AP50 val {row['val_ap50_ignore_on']:.3f} (ignore tat {row['val_ap50_ignore_off']:.3f}) | "
                       f"R@1FP {row['val_recall_at_1fp']:.3f} | {row['seconds']:.0f} s" if ok else ' | KHONG HUU HAN -> dung luot'))
            if not ok:
                finite = False
                break
    finally:
        torch.set_float32_matmul_precision(old_prec)
    out = dict(recipe=recipe, seed=int(seed), run_key=C.run_key(recipe, seed), init_sha256=init_sha, order_sha256=order_sha256(seed, n_fit, epochs),
               finite=finite, epochs=epochs_log, epoch_heads=heads, avg_head=None, avg_epochs=None, final=None)
    if finite and len(heads) == int(epochs):
        out['avg_head'], out['avg_epochs'] = average_heads(heads)
    return out


def average_heads(heads, window=C.AVERAGE_EPOCHS):
    '''Trung bình (float64 -> float32) trọng số head của các epoch trong `window` (1-based). Lượt đủ 10 epoch: đúng epoch 6–10. Lượt ngắn hơn cửa sổ
       (chỉ ô chạy thử, 1 epoch): không có epoch nào trong cửa sổ -> dùng epoch cuối và trả số epoch thật đã dùng để ghi lại.'''
    use = [e for e in window if 1 <= e <= len(heads)] or [len(heads)]
    sel = [heads[e - 1] for e in use]
    Wa = np.mean(np.stack([np.asarray(h[0], dtype='float64') for h in sel]), axis=0).astype('float32')
    ba = np.mean(np.stack([np.asarray(h[1], dtype='float64') for h in sel]), axis=0).astype('float32')
    return (Wa, ba), list(use)


def final_val(run, feats, val_rows, val_t, val_cons_t, pos_weight, pos_weight_cons, val_ids, val_gt, val_sing, size_map):
    '''Head trung bình epoch 6–10 trên val: AP50 ignore bật / tắt, AP75, recall, detection bị ignore, loss -> run['final'] (+ dự đoán val).'''
    Wa, ba = (torch.from_numpy(a) for a in run['avg_head'])
    acc = _SetLoss(1 if val_t[0].dim() == 2 else val_t[0].shape[1])
    acc_c = _SetLoss(1)
    outs = head_outputs(feats, val_rows, Wa, ba, losses=[(acc, val_t[0], val_t[1], pos_weight), (acc_c, val_cons_t[0], val_cons_t[1], pos_weight_cons)])
    preds = decode(outs, val_ids, size_map)
    vm = val_metrics(preds, val_ids, val_gt, val_sing, full=True)
    init_val = None
    if run['epochs']:
        W0, b0 = init_head(run['seed'])
        acc0 = _SetLoss(1 if val_t[0].dim() == 2 else val_t[0].shape[1])
        head_outputs(feats, val_rows, W0, b0, losses=[(acc0, val_t[0], val_t[1], pos_weight)])
        init_val = acc0.value()
    run['final'] = dict(vm, val_loss=acc.value(), val_loss_consensus=acc_c.value(), val_loss_init_head=init_val,
                        learned=(init_val is not None and acc.value() < init_val))
    return preds


pack_predictions = DET.pack_predictions      # đặt ở detection.py (numpy) để lượt chấm CPU không cần torch
unpack_predictions = DET.unpack_predictions
