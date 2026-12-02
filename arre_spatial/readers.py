# -*- coding: utf-8 -*-
"""Ba đầu đọc của Bước 3A (§3.2) trên kho đặc trưng patch đông cứng [N, 1369, 768] float16 của 2B:
  - H0 = Linear(768, 5) của 89r6b: học bằng ĐÚNG `vindr_bench.r6.probe.train_run` (cùng khởi tạo, thứ tự lô, loss, TB trọng số) -> so được từng bit
    với đầu đã lưu của 89r6b khi đặc trưng trùng.
  - H1 / H2: mô-đun torch, đầu ra [B, 1369, 5] cùng bố cục với H0 (logit tâm, dx, dy, log(w/14), log(h/14)) -> dùng lại nguyên loss / decode /
    bộ chấm của 2B. Ô ngoài khung ảnh thật nhận 0 ở đầu vào; Conv1x1 = F.linear trên trục kênh; Conv3x3 = tổng 9 F.linear trên lưới đệm 0
    (= F.conv2d padding=1; bộ kiểm so float64) -> mọi phép tính là matmul float32 precision highest như head 2B (không TF32 / cuDNN).
  - train_module_run: vòng học = probe.train_run (AdamW lr 1e-3, wd 1e-4 trên mọi tham số, lô 32, thứ tự lô epoch_order(seed, e), đủ 10 epoch,
    TB trọng số epoch 6–10, val mỗi epoch CHỈ theo dõi). Bộ kiểm: train_module_run với đầu tuyến tính = probe.train_run từng bit trên CPU."""
import contextlib
import hashlib
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vindr_bench.r6 import config as C2
from vindr_bench.r6 import detection as DET
from vindr_bench.r6 import probe as PR

from . import config as C


# ---------------------------------------------------------------- mô-đun

def conv1x1(h, conv):
    '''h [B, G, G, Cin] (kênh cuối) -> [B, G, G, Cout] = Conv1x1 có bias.'''
    return F.linear(h, conv.weight.flatten(1), conv.bias)


def conv3x3(h, conv):
    '''h [B, G, G, Cin] (trục 1 = hàng i / y, trục 2 = cột j / x) -> [B, G, G, Cout] = F.conv2d(padding=1) (tương quan chéo, đệm 0 viền lưới).'''
    g = int(h.shape[1])
    assert h.shape[2] == g and tuple(conv.weight.shape[2:]) == (3, 3), (tuple(h.shape), tuple(conv.weight.shape))
    hp = F.pad(h, (0, 0, 1, 1, 1, 1))
    out = None
    for di in range(3):
        for dj in range(3):
            t = F.linear(hp[:, di:di + g, dj:dj + g, :], conv.weight[:, :, di, dj])
            out = t if out is None else out + t
    return out + conv.bias


class LinearHead(nn.Module):
    '''H0 dạng mô-đun (chỉ để nạp trạng thái / kiểm vòng học); bản chạy thật của H0 là probe.train_run.'''
    kind = 'h0'

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(C.HEAD_OUT, C.FEATURE_DIM))
        self.bias = nn.Parameter(torch.zeros(C.HEAD_OUT))

    def forward(self, x, valid=None):
        return F.linear(x, self.weight, self.bias)


class GridHead(nn.Module):
    '''H1 (kind='h1') / H2 (kind='h2'): LayerNorm từng patch -> tầng đầu (1x1 768->536 | 3x3 768->64) -> GELU -> 1x1 ->64 -> GELU -> 1x1 (64,1) + (64,4).'''
    def __init__(self, kind):
        super().__init__()
        assert kind in ('h1', 'h2'), kind
        self.kind = kind
        self.norm = nn.LayerNorm(C.FEATURE_DIM)
        self.conv_a = nn.Conv2d(C.FEATURE_DIM, C.H1_HIDDEN, 1) if kind == 'h1' else nn.Conv2d(C.FEATURE_DIM, C.MID, 3, padding=1)
        self.conv_b = nn.Conv2d(self.conv_a.out_channels, C.MID, 1)
        self.out_cls = nn.Conv2d(C.MID, 1, 1)
        self.out_reg = nn.Conv2d(C.MID, 4, 1)

    def grid_outputs(self, x, valid):
        '''x [B, 1369, 768] float32; valid [B, 1369] bool (ô ứng viên) -> [B, 37, 37, 5].'''
        b = int(x.shape[0])
        x = torch.where(valid.unsqueeze(-1), x, torch.zeros((), dtype=x.dtype, device=x.device))
        h = self.norm(x).reshape(b, C.GRID, C.GRID, C.FEATURE_DIM)
        h = F.gelu(conv1x1(h, self.conv_a) if self.kind == 'h1' else conv3x3(h, self.conv_a))
        h = F.gelu(conv1x1(h, self.conv_b))
        return torch.cat([conv1x1(h, self.out_cls), conv1x1(h, self.out_reg)], dim=-1)

    def forward(self, x, valid):
        return self.grid_outputs(x, valid).reshape(int(x.shape[0]), C.N_CELLS, C.HEAD_OUT)


def build_head(kind, seed):
    '''Đầu `kind` khởi tạo theo seed — CHỈ phụ thuộc (kind, seed), sinh trên CPU -> trùng giữa encoder.'''
    if kind == 'h0':
        m = LinearHead()
        W, b = PR.init_head(seed)
        with torch.no_grad():
            m.weight.copy_(W)
            m.bias.copy_(b)
        return m
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return GridHead(kind)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def state_numpy(m):
    return {k: v.detach().cpu().numpy().copy() for k, v in m.state_dict().items()}


def state_sha256(state):
    '''state = {tên: mảng / tensor} -> sha256 (tên + kiểu + hình + byte, theo tên tăng dần).'''
    h = hashlib.sha256()
    for k in sorted(state):
        v = state[k]
        a = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
        h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def head_from_state(kind, state):
    m = LinearHead() if kind == 'h0' else GridHead(kind)
    m.load_state_dict({k: torch.as_tensor(np.asarray(v)) for k, v in state.items()}, strict=True)
    return m


def valid_masks(ids, size_map):
    '''-> bool [len(ids), 1369]: ô ứng viên của 2B (diện tích giao dương với khung ảnh thật) theo kích thước từng phim.'''
    cache, out = {}, np.zeros((len(ids), C.N_CELLS), dtype=bool)
    for k, iid in enumerate(ids):
        wh = tuple(int(v) for v in size_map[iid])
        if wh not in cache:
            cache[wh] = DET.candidate_mask(*wh).reshape(-1)
        out[k] = cache[wh]
    return out


@contextlib.contextmanager
def exact_fp32():
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision('highest')
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(old)


@torch.no_grad()
def module_outputs(m, feats, valid_all, rows, chunk=C.PREDICT_CHUNK, losses=()):
    '''Đầu ra [len(rows), 1369, 5] float32 (numpy) của mô-đun trên các hàng `rows` của kho; `losses` như probe.head_outputs.'''
    dev = feats.device
    rows_t = torch.as_tensor(np.asarray(rows, dtype='int64'), device=dev)
    out = np.empty((int(rows_t.numel()), C.N_CELLS, C.HEAD_OUT), dtype='float32')
    was = m.training
    m.eval()
    with exact_fp32():
        for s in range(0, int(rows_t.numel()), int(chunk)):
            r = rows_t[s:s + int(chunk)]
            z = m(feats.index_select(0, r).float(), valid_all.index_select(0, r))
            for acc, y, rt, pw in losses:
                acc.add(z, y[s:s + int(chunk)], rt[s:s + int(chunk)], pw)
            out[s:s + int(r.numel())] = z.float().cpu().numpy()
    m.train(was)
    return out


def average_states(states, window=C.AVERAGE_EPOCHS):
    '''TB (float64 -> kiểu gốc) trạng thái các epoch trong `window` (đếm từ 1) — cùng luật probe.average_heads.'''
    use = [e for e in window if 1 <= e <= len(states)] or [len(states)]
    sel = [states[e - 1] for e in use]
    return {k: np.mean(np.stack([np.asarray(s[k], dtype='float64') for s in sel]), axis=0).astype(np.asarray(sel[0][k]).dtype) for k in sel[0]}, list(use)


# ---------------------------------------------------------------- học

def train_module_run(kind, feats, valid_all, fit_rows, val_rows, fit_t, val_t, pos_weight, seed, val_ids, val_gt, val_sing, size_map,
                     epochs=C.EPOCHS, log=None, chunk=C.PREDICT_CHUNK):
    '''Một lượt đầu mô-đun (H1 / H2; 'h0' chỉ dùng trong bộ kiểm). fit_t / val_t = (y [n, 1369] int8, rt [n, 1369, 4]) cùng thiết bị với feats;
       valid_all [N_all, 1369] bool cùng thiết bị. -> dict(head, seed, run_key, init / order sha, n_params, finite, epochs, epoch_states, avg_state).'''
    rc = C2.PROBE_RECIPE_2B
    n_fit = len(fit_rows)
    m = build_head(kind, seed)
    init_sha = state_sha256(m.state_dict())
    npar = n_params(m)
    dev = feats.device
    m = m.to(dev)
    opt = torch.optim.AdamW(list(m.parameters()), lr=rc['lr'], betas=tuple(rc['betas']), eps=rc['eps'], weight_decay=rc['weight_decay'])
    fit_rows_t = torch.as_tensor(np.asarray(fit_rows, dtype='int64'), device=dev)
    y_fit, rt_fit = fit_t
    cache = PR.CandCache()
    epochs_log, states, finite = [], [], True
    with exact_fp32():
        for e in range(1, int(epochs) + 1):
            t0 = time.time()
            m.train()
            order = torch.as_tensor(PR.epoch_order(seed, e, n_fit), device=dev)
            tl = torch.zeros((), dtype=torch.float64, device=dev)
            tc = torch.zeros((), dtype=torch.float64, device=dev)
            tr = torch.zeros((), dtype=torch.float64, device=dev)
            nb = 0
            for s in range(0, n_fit, int(rc['batch_size'])):
                bi = order[s:s + int(rc['batch_size'])]
                r = fit_rows_t.index_select(0, bi)
                z = m(feats.index_select(0, r).float(), valid_all.index_select(0, r))
                loss, cls, reg = PR.probe_losses(z, y_fit.index_select(0, bi), rt_fit.index_select(0, bi), pos_weight)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tl += loss.detach().double(); tc += cls.detach().double(); tr += reg.detach().double()
                nb += 1
            tl_v, tc_v, tr_v = float(tl.item()) / nb, float(tc.item()) / nb, float(tr.item()) / nb
            st = state_numpy(m)
            states.append(st)
            ok = math.isfinite(tl_v) and all(bool(np.isfinite(v).all()) for v in st.values())
            row = dict(epoch=e, train_loss=tl_v, train_cls=tc_v, train_reg=tr_v)
            if ok:
                acc = PR._SetLoss(1)
                outs = module_outputs(m, feats, valid_all, val_rows, chunk, losses=[(acc, val_t[0], val_t[1], pos_weight)])
                vm = PR.val_metrics(PR.decode(outs, val_ids, size_map, cache), val_ids, val_gt, val_sing)
                row.update(val_loss=acc.value(), val_ap50_ignore_on=vm['ap50_ignore_on'], val_ap50_ignore_off=vm['ap50_ignore_off'],
                           val_recall_at_1fp=vm['recall_at_1fp'], val_n_ignored_detections=vm['n_ignored_detections'])
            row['seconds'] = round(time.time() - t0, 2)
            epochs_log.append(row)
            if log:
                log(f"    [{kind} s{seed}] epoch {e:2d}/{epochs}: loss train {tl_v:.4f} (cls {tc_v:.4f} + reg {tr_v:.4f})"
                    + (f" | val loss {row['val_loss']:.4f} | AP50 val {row['val_ap50_ignore_on']:.3f} (ignore tat {row['val_ap50_ignore_off']:.3f}) | "
                       f"R@1FP {row['val_recall_at_1fp']:.3f} | {row['seconds']:.0f} s" if ok else ' | KHONG HUU HAN -> dung luot'))
            if not ok:
                finite = False
                break
    out = dict(head=kind, seed=int(seed), run_key=C.run_key(kind, seed), init_sha256=init_sha, order_sha256=PR.order_sha256(seed, n_fit, epochs),
               n_params=npar, finite=finite, epochs=epochs_log, epoch_states=states, avg_state=None, avg_epochs=None, final=None)
    if finite and len(states) == int(epochs):
        out['avg_state'], out['avg_epochs'] = average_states(states)
    return out


def train_reader(kind, feats, valid_all, fit_rows, val_rows, fit_t, val_t, pos_weight, seed, val_ids, val_gt, val_sing, size_map, device,
                 epochs=C.EPOCHS, log=None):
    '''H0 -> probe.train_run của 2B (nhánh đồng thuận, val_t làm cả đích val lẫn đích đồng thuận); H1 / H2 -> train_module_run. Cùng khuôn kết quả.'''
    if kind != 'h0':
        return train_module_run(kind, feats, valid_all, fit_rows, val_rows, fit_t, val_t, pos_weight, seed, val_ids, val_gt, val_sing, size_map,
                                epochs=epochs, log=log)
    r = PR.train_run(feats, fit_rows, val_rows, fit_t, val_t, val_t, pos_weight, pos_weight, seed, C.RECIPE, val_ids, val_gt, val_sing, size_map,
                     device, epochs=epochs, log=log)
    st = [dict(weight=np.asarray(W), bias=np.asarray(b)) for W, b in r['epoch_heads']]
    avg = None if r['avg_head'] is None else dict(weight=np.asarray(r['avg_head'][0]), bias=np.asarray(r['avg_head'][1]))
    return dict(head='h0', seed=int(seed), run_key=C.run_key('h0', seed), init_sha256=state_sha256(build_head('h0', seed).state_dict()),
                init_sha256_2b=r['init_sha256'], order_sha256=r['order_sha256'], n_params=C.EXPECTED_PARAMS['h0'], finite=r['finite'],
                epochs=r['epochs'], epoch_states=st, avg_state=avg, avg_epochs=r['avg_epochs'], final=None, probe_run=r)


def final_val(run, feats, valid_all, val_rows, val_t, pos_weight, val_ids, val_gt, val_sing, size_map):
    '''Đầu TB epoch 6–10 trên val -> run['final'] (AP50 ignore bật / tắt, AP75, recall theo cỡ, loss, loss đầu khởi tạo) + dự đoán val.
       H0: probe.final_val của 2B (cùng hàm đã cho val_final.csv của 89r6b).'''
    if run['head'] == 'h0':
        preds = PR.final_val(run['probe_run'], feats, val_rows, val_t, val_t, pos_weight, pos_weight, val_ids, val_gt, val_sing, size_map)
        run['final'] = {k: v for k, v in run['probe_run']['final'].items() if k != 'val_loss_consensus'}
        return preds
    dev = feats.device
    m = head_from_state(run['head'], run['avg_state']).to(dev)
    acc = PR._SetLoss(1)
    outs = module_outputs(m, feats, valid_all, val_rows, losses=[(acc, val_t[0], val_t[1], pos_weight)])
    preds = PR.decode(outs, val_ids, size_map)
    vm = PR.val_metrics(preds, val_ids, val_gt, val_sing, full=True)
    acc0 = PR._SetLoss(1)
    module_outputs(build_head(run['head'], run['seed']).to(dev), feats, valid_all, val_rows, losses=[(acc0, val_t[0], val_t[1], pos_weight)])
    run['final'] = dict(vm, val_loss=acc.value(), val_loss_init_head=acc0.value(), learned=bool(acc.value() < acc0.value()))
    return preds
