# -*- coding: utf-8 -*-
"""Bước 3B / 3C — phép đo encoder sau thích nghi, chẩn đoán gate / ghi ngược và so ghép cặp (§4.4, §5.3, §9.3).

  G4 (notebook 95b_thich_nghi_<hàng>_s<seed>):
  - probe_frozen(S, enc, stage): đặc trưng patch fit + val qua get_intermediate_layers của encoder (eval, đông cứng, u = 1; = mã trích của 2B), học
    H0 (= probe.train_run của 2B) + H2 (3A) x seed đầu 42 / 43 / 44 trên fit, đầu TB epoch 6–10 trên val. Đầu đo khởi tạo ĐỘC LẬP với P0 (cổng vân tay
    ở head_independence). Dùng cho A0 (encoder nguồn, tắt ghi ngược, trước thích nghi) và phép đo sau epoch 6.
  - p0_final(T, v): P0 cuối epoch 6 trên val (bộ chấm 2B, full).
  - region_masks: ô ứng viên / tâm / nền / trong hộp GT (tâm ô 7 + 14 j nằm trong hộp kể cả cạnh — luật vùng singleton của encode_image_targets —
    hợp ô chứa tâm GT) / phim dương / phim âm sạch.
  - gate_stats / write_stats: §5.3 mục 3–4 từ một lượt val (Trainer.val_pass). fit_prior: TB sigmoid(gate) trên fit (hàng C, u = 1).
  - gate_modes: §5.3 mục 5 trên val của CÙNG encoder C: 5 chế độ gate, chấm lại các đầu đo đã học + P0, kèm norm ghi. Hoán đổi đọc cache gate
    float32 của đường C gốc u = 1 qua hoán vị toàn val khoá theo ID, cùng donor mọi tầng và không phụ thuộc batch.
  CPU (notebook 95b_danh_gia):
  - compare_arms: AP50 val (ignore singleton bật như 2B) mỗi lượt; hiệu ghép cặp C − B (chính, §5.3), B − A, B − D (bổ sung) dưới H0 / H2; P0 C − B (phụ);
    điểm xuất phát A0 / B0 và thay đổi do thích nghi (mô tả), Δadapt = (B − B0) − (A − A0) (bổ sung). Điểm = TB hiệu trên các cặp (seed thích nghi, seed đầu) khớp nhau; CI95 = bootstrap ghép
    cặp theo phim, cùng bộ phim rút cho mọi lượt (§9.3).
  - diagnose_runs: bảng §3.1 (AP 0,10 / 0,30 / 0,50, recall theo cỡ, tâm, sai số) cho mọi lượt.
Mọi tệp / dòng in theo chỉ số ảnh; không mã ảnh."""
import hashlib
import time

import numpy as np
import torch

from vindr_bench.data import loaders as L
from vindr_bench.r6 import evaluate as EV
from vindr_bench.r6 import probe as PR

from . import config as C
from . import diagnostic as DG
from . import readers as RD
from . import train as TR

STAGE_AFTER = 'sau'                                     # phép đo sau thích nghi (đầu đo mới trên encoder export epoch 6)
STAGE_A0 = 'A0'                                         # vt_b4v2 tắt ghi ngược, TRƯỚC thích nghi (đo trong notebook hàng A)
STAGE_B0 = 'B0'                                         # vt_b4v2 ghi thường, trước thích nghi = H0 / H2 của 95a_doc_vt_b4v2 (= 89r6b)
P0_KEY = 'P0'


def measure_key(stage, head, seed):
    '''Khoá lượt đo trong tệp dự đoán: '<giai đoạn>-<đầu>_s<seed>' (không chứa '__' của pack_predictions).'''
    assert stage in (STAGE_AFTER, STAGE_A0, STAGE_B0) and head in C.MEASURE_HEADS, (stage, head)
    return f'{stage}-{C.run_key(head, seed)}'


def parse_measure_key(k):
    stage, rk = k.split('-', 1)
    h, s = C.parse_run_key(rk)
    return stage, h, s


# ---------------------------------------------------------------- đo trên encoder đông cứng (G4)

def _targets(S, device):
    t = S['inp']['consensus']
    return dict(fit=(torch.from_numpy(t['fit_cls']).to(device), torch.from_numpy(t['fit_reg']).to(device)),
                val=(torch.from_numpy(t['val_cls']).to(device), torch.from_numpy(t['val_reg']).to(device)), pos_weight=t['pos_weight'])


def probe_frozen(S, enc, stage, keep_val_feats=False, heads=C.MEASURE_HEADS, seeds=C.HEAD_SEEDS, epochs=C.EPOCHS):
    '''Trích đặc trưng fit + val của `enc` (get_intermediate_layers, autocast của phiên), học `heads` x `seeds` (recipe 2B / 3A), val cuối.
       -> dict(runs {khoá đo: lượt}, preds {khoá đo: dự đoán val}, feature_stats, timing, val_feats (fp16 GPU, khi keep_val_feats)).'''
    inp, dev, log = S['inp'], S['device'], S['log']
    t0 = time.time()
    was = [(p, p.requires_grad) for p in enc.parameters()]
    enc.requires_grad_(False)
    enc.eval()
    try:
        feats, st = PR.extract_patch_features(enc, S['ds'], S['ds_fitval'], dev, S['amp'], num_workers=S['nw'], log=log)
    finally:
        for p, f in was:
            p.requires_grad_(f)
    nfi, nv = len(inp['fit_ids']), len(inp['val_ids'])
    rows_f, rows_v = list(range(nfi)), list(range(nfi, nfi + nv))
    valid = torch.from_numpy(RD.valid_masks(inp['fit_ids'] + inp['val_ids'], inp['size_map'])).to(feats.device)
    tg = _targets(S, feats.device)
    if not (torch.equal(valid[:nfi], tg['fit'][0] != -2) and torch.equal(valid[nfi:], tg['val'][0] != -2)):
        raise TR.AdaptError('mat na o ung vien KHAC (dich != -2) -> sai thu tu hang / kich thuoc anh. DUNG')
    t_ext = time.time() - t0
    runs, preds, t_train = {}, {}, {}
    for kind in heads:
        for seed in seeds:
            k = measure_key(stage, kind, seed)
            t1 = time.time()
            r = RD.train_reader(kind, feats, valid, rows_f, rows_v, tg['fit'], tg['val'], tg['pos_weight'], seed, inp['val_ids'], inp['val_gt'],
                                inp['val_sing'], inp['size_map'], dev, epochs=epochs, log=log)
            if r['finite'] and r['avg_state'] is not None:
                preds[k] = RD.final_val(r, feats, valid, rows_v, tg['val'], tg['pos_weight'], inp['val_ids'], inp['val_gt'], inp['val_sing'], inp['size_map'])
            runs[k] = r
            t_train[k] = round(time.time() - t1, 2)
    val_feats = feats[nfi:].clone() if keep_val_feats else None
    del feats, valid, tg
    if dev == 'cuda':
        torch.cuda.empty_cache()
    out = dict(stage=stage, runs=runs, preds=preds, feature_stats=st, val_feats=val_feats,
               timing=dict(extract_s=round(t_ext, 2), train_s=t_train, total_s=round(time.time() - t0, 2)))
    for k, r in runs.items():
        f = r.get('final') or {}
        log(f"  {k:>10}: AP50 val {f.get('ap50_ignore_on', float('nan')):.3f} (ignore tat {f.get('ap50_ignore_off', float('nan')):.3f}) | R@1FP "
            f"{f.get('recall_at_1fp', float('nan')):.3f} (theo co " + ' / '.join(f"{(f.get('size_recall_at_1fp') or {}).get(b, float('nan')):.3f}"
                                                                         for b in C.SIZE_BUCKETS)
            + f") | loss val {f.get('val_loss', float('nan')):.4f} (dau khoi tao {f.get('val_loss_init_head', float('nan')):.4f})" if r['finite']
            else f"  {k:>10}: KHONG HUU HAN")
    return out


def run_record(r):
    '''Lượt đầu đo -> bản ghi manifest (không trọng số theo epoch).'''
    out = dict(head=r['head'], seed=r['seed'], init_sha256=r['init_sha256'], order_sha256=r['order_sha256'], n_params=r['n_params'], finite=r['finite'],
               avg_epochs=r.get('avg_epochs'), epochs=r['epochs'], final=r.get('final'))
    if 'init_sha256_2b' in r:
        out['init_sha256_2b'] = r['init_sha256_2b']
    if r.get('avg_state') is not None:
        out['avg_sha256'] = RD.state_sha256(r['avg_state'])
    return out


def head_independence(measure, p0_init, p0_final):
    '''§4.4 / §9.2: đầu đo (H0 mới) KHÔNG nhận tham số P0. p0_* = {'weight', 'bias'} (numpy). Vân tay cùng hàm băm state_sha256.
       -> dict(dat, ...): khởi tạo H0 != khởi tạo P0 và != P0 cuối; đầu TB của H0 != P0 cuối.'''
    p0i, p0f = RD.state_sha256(p0_init), RD.state_sha256(p0_final)
    rows = {}
    for k, r in measure['runs'].items():
        if r['head'] != 'h0':
            continue
        avg = RD.state_sha256(r['avg_state']) if r.get('avg_state') is not None else None
        rows[k] = dict(init_sha256=r['init_sha256'], avg_sha256=avg, init_khac_p0_khoi_tao=r['init_sha256'] != p0i, init_khac_p0_cuoi=r['init_sha256'] != p0f,
                       avg_khac_p0_cuoi=avg != p0f)
    dat = bool(rows) and all(v['init_khac_p0_khoi_tao'] and v['init_khac_p0_cuoi'] and v['avg_khac_p0_cuoi'] for v in rows.values())
    return dict(dat=dat, p0_init_sha256=p0i, p0_final_sha256=p0f, h0=rows)


def p0_final(T, v):
    '''P0 cuối epoch 6 trên val: dự đoán + bộ chấm 2B (full: AP75, recall theo cỡ). -> (dự đoán, số đo).'''
    inp = T.S['inp']
    ids = [inp['val_ids'][i] for i in v['rows']]
    preds = PR.decode(v['p0'], ids, inp['size_map'])
    vm = PR.val_metrics(preds, ids, inp['val_gt'], inp['val_sing'], full=True)
    return preds, dict(vm, val_loss=v['loss_patch'])


# ---------------------------------------------------------------- vùng đo (numpy)

def region_masks(val_ids, val_gt, y_val, lab_val):
    '''y_val int8 [Nv, 1369] (đích 2B), lab_val int8 [Nv] -> dict bool [Nv, 1369]: cand, tam, nen, bo_qua, trong_hop, ngoai_hop (phim dương), phim_am
       (ô ứng viên của phim âm sạch). Trong hộp = ô ứng viên có tâm (7 + 14 j, 7 + 14 i) nằm trong một hộp đồng thuận (kể cả cạnh) HOẶC chứa tâm GT.'''
    y = np.asarray(y_val)
    lab = np.asarray(lab_val)
    cand = y >= -1
    g = int(round(C.N_CELLS ** 0.5))
    assert g * g == C.N_CELLS and y.shape[1] == C.N_CELLS, (g, y.shape)
    c1 = 7.0 + 14.0 * np.arange(g, dtype='float64')          # = centers_1d của encode_image_targets (patch 14)
    inbox = (y == 1).copy()
    for k, iid in enumerate(val_ids):
        gb = DG._boxes(val_gt.get(iid))
        for x1, y1, x2, y2 in gb:
            mx = (c1 >= x1) & (c1 <= x2)
            my = (c1 >= y1) & (c1 <= y2)
            inbox[k] |= (my[:, None] & mx[None, :]).reshape(-1)
    inbox &= cand
    pos = (lab == 1)[:, None]
    return dict(cand=cand, tam=y == 1, nen=y == 0, bo_qua=y == -1, trong_hop=inbox & pos, ngoai_hop=cand & ~inbox & pos,
                phim_am=cand & (lab == 0)[:, None])


def _m(a, m):
    a = np.asarray(a, dtype='float64')[m]
    return float(a.mean()) if a.size else float('nan')


def _corr(a, b):
    '''Tương quan Pearson; một bên hằng (vd gate bão hoà 1,0 ở fp32) -> nan, không cảnh báo numpy.'''
    a, b = np.asarray(a, dtype='float64').ravel(), np.asarray(b, dtype='float64').ravel()
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def gate_stats(gate, R, prior=None, thresholds=C.GATE_THRESHOLDS):
    '''§5.3 mục 3 (MÔ TẢ, không quyết định suy luận). gate = sigmoid [4, Nv, 1369]; R = region_masks; prior [4, 1369] | None. -> list hàng theo tầng.'''
    cand, tam, nen = R['cand'], R['tam'], R['nen']
    nc = np.maximum(cand.sum(1), 1)
    pos_img = np.flatnonzero(tam.any(1))
    sel = tam | nen
    rows = []
    for k, l in enumerate(C.UNFROZEN_BLOCKS):
        g = np.asarray(gate[k], dtype='float32')
        mass = (g * cand).sum(1)
        row = dict(tang=l, n_phim=int(g.shape[0]), n_o_tam=int(tam.sum()), khoi_luong_tb_moi_o=float((mass / nc).mean()), khoi_luong_tong_tb=float(mass.mean()))
        for t in thresholds:
            row[f'dien_tich_ge_{t:g}'] = float((((g >= t) & cand).sum(1) / nc).mean())
            row[f'trung_tam_ge_{t:g}'] = _m(g >= t, tam)
        row.update(g_tam_tb=_m(g, tam), g_nen_tb=_m(g, nen), g_bo_qua_tb=_m(g, R['bo_qua']), g_trong_hop_tb=_m(g, R['trong_hop']),
                   g_ngoai_hop_phim_duong_tb=_m(g, R['ngoai_hop']), g_phim_am_tb=_m(g, R['phim_am']),
                   auroc_tam_vs_nen=TR.auroc(g[sel], tam[sel].astype('int64')))
        ranks, top1 = [], []
        for i in pos_img:
            gc = g[i][cand[i]]
            for p in np.flatnonzero(tam[i]):
                ranks.append(((gc < g[i, p]).sum() + 0.5 * ((gc == g[i, p]).sum() - 1)) / max(1, gc.size - 1))
            ci = np.flatnonzero(cand[i])
            top1.append(bool((R['trong_hop'][i] | tam[i])[ci[int(np.argmax(gc))]]))
        row['hang_phan_vi_tam_tb'] = float(np.mean(ranks)) if ranks else float('nan')
        row['top1_trong_hop'] = float(np.mean(top1)) if top1 else float('nan')
        if prior is not None:
            pk = np.broadcast_to(np.asarray(prior[k], dtype='float32')[None], g.shape)
            row.update(prior_tb=float(np.asarray(prior[k]).mean()), auroc_tam_vs_nen_prior=TR.auroc(pk[sel], tam[sel].astype('int64')),
                       tuong_quan_gate_prior=_corr(g[cand], pk[cand]))
        rows.append(row)
    return rows


def write_stats(per_img, per_tok, R, gated):
    '''§5.3 mục 4: norm cập nhật từng token trước gate (đầu ra ca_h đã x hệ số g, trước trần) / sau gate (C) / sau trần (thay đổi thật của token),
       trong hộp / ngoài hộp (phim dương) / phim âm sạch; CLS trước / sau trần; tỉ lệ ghi / chạm trần. Số MÔ TẢ (bf16 trên GPU). -> list hàng theo tầng.'''
    rows = []
    groups = (('trong_hop', R['trong_hop']), ('ngoai_hop', R['ngoai_hop']), ('phim_am', R['phim_am']))
    for k, l in enumerate(C.UNFROZEN_BLOCKS):
        pre = np.asarray(per_tok['pre_tok'][k], dtype='float32')
        aft = np.asarray(per_tok['gate_tok'][k], dtype='float32') if gated else pre
        post = np.asarray(per_tok['post_tok'][k], dtype='float32')
        row = dict(tang=l)
        for name, m in groups:
            row[f'truoc_gate_{name}'] = _m(pre, m)
            row[f'sau_gate_truoc_tran_{name}'] = _m(aft, m)
            row[f'sau_tran_{name}'] = _m(post, m)
        row['ti_so_trong_ngoai_sau_tran'] = row['sau_tran_trong_hop'] / row['sau_tran_ngoai_hop'] if row['sau_tran_ngoai_hop'] else float('nan')
        h = np.clip(np.asarray(per_img['h_norm'][k], dtype='float64'), 1e-12, None)
        row.update(cls_truoc_tran_tb=float(np.mean(per_img['pre_cls'][k])), cls_sau_tran_tb=float(np.mean(per_img['post_cls'][k])),
                   ti_le_ghi_truoc_tran_tb=float(np.mean(per_img['ratio'][k])), cham_tran=float(np.mean(per_img['cap_hit'][k])),
                   ghi_sau_tran_tren_h_tb=float(np.mean(np.asarray(per_img['post_all'][k], dtype='float64') / h)))
        rows.append(row)
    return rows


# ---------------------------------------------------------------- prior + chế độ gate (hàng C, G4)

@torch.no_grad()
def fit_prior(T):
    '''TB sigmoid(gate) từng tầng, từng ô trên MỌI ảnh fit của encoder hiện tại (u = 1, không đọc nhãn). -> tensor [4, 1369] float32 (CPU).'''
    e, dev = T.enc, T.dev
    loader = L.eval_loader(T.S['ds'], T.ds_fit, C.VAL_BATCH, T.nw, pin_memory=(dev == 'cuda'))
    acc = torch.zeros((len(C.UNFROZEN_BLOCKS), C.N_CELLS), dtype=torch.float64, device=dev)
    n, pos = 0, 0
    for x, j in loader:
        if [int(v) for v in j] != T.ds_fit[pos:pos + len(j)]:
            raise TR.AdaptError('thu tu anh fit tu bo nap KHAC -> DUNG')
        with TR._autocast(dev, T.amp):
            r = e.forward_core(e.to_native(x.to(dev, non_blocking=True)), C.U_INFER, False)
        for k, z in enumerate(r['gate']):
            acc[k] += torch.sigmoid(z.float()).sum(0, dtype=torch.float64)
        n += int(x.shape[0])
        pos += len(j)
    if n != T.n_fit:
        raise TR.AdaptError(f'prior fit: {n} / {T.n_fit} anh -> DUNG')
    return (acc / n).float().cpu()


def _score_feats(feats, runs, inp, valid_v, chunk=C.PREDICT_CHUNK):
    '''Chấm lại các đầu đo đã học (đầu TB) trên kho đặc trưng val `feats` -> {khoá: AP50 ignore bật}.'''
    out = {}
    ids = inp['val_ids']
    rows = list(range(len(ids)))
    for k, r in runs.items():
        if r.get('avg_state') is None:
            out[k] = float('nan')
            continue
        m = RD.head_from_state(r['head'], r['avg_state']).to(feats.device)
        o = RD.module_outputs(m, feats, valid_v, rows, chunk=chunk)
        out[k] = PR.val_metrics(PR.decode(o, ids, inp['size_map']), ids, inp['val_gt'], inp['val_sing'])['ap50_ignore_on']
    return out


def global_gate_donors(val_ids, seed=C.GATE_SWAP_SEED):
    '''Ảnh cho của mỗi ảnh nhận, dưới dạng chỉ số hàng int64. Sắp ID theo SHA256(seed, ID), nối thành một chu trình: không tự cho, không trùng donor.
       Ánh xạ ID -> ID không đổi khi đổi thứ tự hàng hoặc kích thước batch. Chỉ dùng ID để khoá phép hoán vị; không đọc nhãn, không xuất ID.'''
    ids = [str(iid) for iid in val_ids]
    if len(ids) < 2 or len(set(ids)) != len(ids):
        raise TR.AdaptError('hoan_doi can it nhat 2 ID val khac nhau -> DUNG')
    order = np.asarray(sorted(range(len(ids)), key=lambda i: (hashlib.sha256(f'{int(seed)}\0{ids[i]}'.encode('utf-8')).digest(), ids[i])), dtype='int64')
    donors = np.empty(len(ids), dtype='int64')
    donors[order] = np.roll(order, -1)
    return donors


def gate_modes(T, measure, prior, R, log=print):
    '''§5.3 mục 5 (CHẨN ĐOÁN — đổi gate có thể đưa đặc trưng ra ngoài phân bố lúc học): trên val của CÙNG encoder C, mỗi chế độ một lượt val_pass (u = 1),
       chấm lại các đầu đo đã học trên encoder C (chế độ dự đoán) + P0, kèm norm ghi. Hàng du_doan được so với phép đo chính (cùng encoder, đường trích khác
       lô) — báo cáo, không cổng. Cache gate gốc float32 từ lượt này được giữ trên CPU để hoán đổi bằng một ánh xạ donor toàn val cố định. -> list hàng.'''
    inp, dev = T.S['inp'], T.dev
    valid_v = torch.from_numpy(RD.valid_masks(inp['val_ids'], inp['size_map'])).to(dev)
    ref_ap = {k: (r.get('final') or {}).get('ap50_ignore_on', float('nan')) for k, r in measure['runs'].items()}
    donors = global_gate_donors(inp['val_ids'])
    donor_sha = hashlib.sha256(donors.astype('<i8', copy=False).tobytes()).hexdigest()
    gate_cache = None
    rows = []
    # Đường dự đoán gốc chạy trước để cache gate float32 ở mọi tầng; các đường can thiệp không được ghi đè cache này.
    for mode in ('du_doan',) + tuple(m for m in C.GATE_MODES if m != 'du_doan'):
        t0 = time.time()
        kw = dict(gate_dtype='float32') if mode == 'du_doan' else {}
        if mode == 'hoan_doi':
            kw.update(gate_cache=gate_cache, gate_donors=donors)
        v = T.val_pass(u=C.U_INFER, collect=True, keep_feats=True, diag_mode=mode, prior=prior, **kw)
        if mode == 'du_doan':
            if v['gate'].dtype != np.float32:
                raise TR.AdaptError('cache gate goc hoan_doi phai la float32 -> DUNG')
            gate_cache = torch.from_numpy(v['gate'])
        ap = _score_feats(v['feats'], measure['runs'], inp, valid_v)
        _, p0m = p0_final(T, v)
        ws = write_stats(v['per_img'], v['per_tok'], R, gated=(mode != 'gamma1'))
        row = dict(che_do=mode, mo_ta=C.GATE_MODE_TEXT[mode], p0_ap50=p0m['ap50_ignore_on'],
                   **{f'ap50_{k}': a for k, a in ap.items()},
                   **{f'ap50_tb_{h}': float(np.nanmean([a for k, a in ap.items() if parse_measure_key(k)[1] == h])) for h in C.MEASURE_HEADS})
        if mode == 'hoan_doi':
            row.update(hoan_doi_seed=C.GATE_SWAP_SEED, hoan_doi_sha256=donor_sha, hoan_doi_tu_cho=int((donors == np.arange(len(donors))).sum()),
                       hoan_doi_cache_dtype='float32', hoan_doi_cache_nguon='C goc u=1, du_doan; cung donor moi tang')
        for w in ws:
            l = w['tang']
            row[f'ghi_sau_tran_tren_h_tang{l}'] = w['ghi_sau_tran_tren_h_tb']
            row[f'cham_tran_tang{l}'] = w['cham_tran']
            row[f'sau_tran_trong_hop_tang{l}'] = w['sau_tran_trong_hop']
            row[f'sau_tran_ngoai_hop_tang{l}'] = w['sau_tran_ngoai_hop']
        if mode == 'du_doan':
            row['lech_ap50_so_voi_do_chinh_max'] = float(np.nanmax([abs(ap[k] - ref_ap[k]) for k in ap])) if ap else float('nan')
            if measure.get('val_feats') is not None:
                d = (v['feats'].float() - measure['val_feats'].float()).abs()
                row['lech_dac_trung_so_voi_do_chinh_max'] = float(d.max())
                row['lech_dac_trung_so_voi_do_chinh_tb'] = float(d.mean())
                del d
        row['giay'] = round(time.time() - t0, 2)
        rows.append(row)
        log(f"  che do gate {mode:>9}: AP50 TB H0 {row['ap50_tb_h0']:.3f} | H2 {row['ap50_tb_h2']:.3f} | P0 {row['p0_ap50']:.3f} | ghi sau tran / h tang 11 "
            f"{row['ghi_sau_tran_tren_h_tang11']:.4f}, cham tran {row['cham_tran_tang11']:.0%}"
            + (f" | so voi do chinh: AP lech max {row['lech_ap50_so_voi_do_chinh_max']:.4f}, dac trung lech max "
               f"{row.get('lech_dac_trung_so_voi_do_chinh_max', float('nan')):.2e}" if mode == 'du_doan' else '') + f" | {row['giay']:.0f} s")
        del v
        if dev == 'cuda':
            torch.cuda.empty_cache()
    return rows


# ---------------------------------------------------------------- so ghép cặp (CPU)

PAIRS_MAIN = (('C', 'B'),)                              # §5.3: phép so chính 3C = H0(C) - H0(B)
PAIRS_SUPP = (('B', 'A'), ('B', 'D'))                   # §9.3: báo bổ sung
START_OF = dict(D=STAGE_B0, A=STAGE_A0, B=STAGE_B0, C=STAGE_B0)   # điểm xuất phát (C: u = 0 lúc đầu = ghi thường = B0)
ADAPT_DELTA_FORMULA = '(B-B0)-(A-A0)'


def adapt_delta_key(head):
    return f'delta_adapt|B-B0_minus_A-A0|{head}'


def _pkey(label, aseed, head, hseed):
    return f'{label}|{aseed}|{head}|s{hseed}'


def collect_preds(arm_runs, b0_preds):
    '''arm_runs = {(hàng, seed thích nghi): {khoá đo / P0: {iid: dự đoán}}}; b0_preds = {khoá 3A 'h0_s42'...: {iid: dự đoán}} của 95a_doc_vt_b4v2.
       -> {khoá ghép: dự đoán} với khoá '<nhãn>|<seed thích nghi | ->|<đầu>|s<seed đầu>' (nhãn = hàng | A0 | B0; đầu P0 có seed đầu '-').'''
    out = {}
    for (arm, a), preds in arm_runs.items():
        for k, p in preds.items():
            if k == P0_KEY:
                if arm != 'D':                          # D: lambda_patch = 0 -> P0 không nhận gradient (= khởi tạo) -> không so
                    out[f'{arm}|{a}|p0|s-'] = p
                continue
            stage, h, s = parse_measure_key(k)
            if stage == STAGE_AFTER:
                out[_pkey(arm, a, h, s)] = p
            elif stage == STAGE_A0:
                if arm != 'A':
                    raise ValueError(f'A0 trong tep cua hang {arm} -> DUNG')
                out[_pkey(STAGE_A0, '-', h, s)] = p
    for k, p in b0_preds.items():
        h, s = C.parse_run_key(k)
        if h in C.MEASURE_HEADS:
            out[_pkey(STAGE_B0, '-', h, s)] = p
    return out


def compare_arms(val_ids, val_gt, val_sing, preds, n_boot=C.N_BOOT, seed=C.BOOT_SEED, log=None):
    '''preds = collect_preds(...). Hiệu (X, Y): TB trên (seed thích nghi chung của X và Y) x seed đầu của AP50(X) - AP50(Y); với điểm xuất phát
       (A0 / B0, không có seed thích nghi) lấy mọi seed thích nghi của X. Δadapt = (B-B0)-(A-A0) dùng seed thích nghi chung A/B, tính cả bốn AP trên
       cùng bộ ảnh rút. CI95 = phân vị 2,5 / 97,5 của bootstrap theo phim (cùng bộ rút cho mọi lượt).'''
    arms = sorted({k.split('|')[0] for k in preds} & set(C.ARMS))
    aseeds = {arm: sorted({int(k.split('|')[1]) for k in preds if k.split('|')[0] == arm}) for arm in arms}
    hs = list(C.HEAD_SEEDS)
    have = set(preds)

    def ap_of(ap, label, a, h, s):
        return ap[_pkey(label, a, h, s)]

    def pair_stat(x, y, h):
        if x in (STAGE_A0, STAGE_B0):                    # A0 - B0: hai điểm xuất phát, ghép theo seed đầu (xét x TRƯỚC: y cũng là điểm xuất phát)
            assert y in (STAGE_A0, STAGE_B0), (x, y)
            cells = [('-', s) for s in hs]
            need = [_pkey(x, '-', h, s) for s in hs] + [_pkey(y, '-', h, s) for s in hs]
            f = (lambda ap, x=x, y=y, h=h: float(np.mean([ap_of(ap, x, '-', h, s) - ap_of(ap, y, '-', h, s) for s in hs])))
        elif y in (STAGE_A0, STAGE_B0):                  # hàng - điểm xuất phát: mọi seed thích nghi của hàng x seed đầu
            cells = [(a, s) for a in aseeds.get(x, []) for s in hs]
            need = [_pkey(x, a, h, s) for a, s in cells] + [_pkey(y, '-', h, s) for s in hs]
            f = (lambda ap, x=x, y=y, h=h, cells=cells: float(np.mean([ap_of(ap, x, a, h, s) - ap_of(ap, y, '-', h, s) for a, s in cells])))
        else:
            common = sorted(set(aseeds.get(x, [])) & set(aseeds.get(y, [])))
            cells = [(a, s) for a in common for s in hs]
            need = [_pkey(x, a, h, s) for a, s in cells] + [_pkey(y, a, h, s) for a, s in cells]
            f = (lambda ap, x=x, y=y, h=h, cells=cells: float(np.mean([ap_of(ap, x, a, h, s) - ap_of(ap, y, a, h, s) for a, s in cells])))
        ok = bool(cells) and set(need) <= have
        return (f if ok else None), cells

    def adaptation_stat(h):
        common = sorted(set(aseeds.get('A', [])) & set(aseeds.get('B', [])))
        cells = [(a, s) for a in common for s in hs]
        need = [_pkey(x, a, h, s) for x in ('A', 'B') for a, s in cells] + [_pkey(x, '-', h, s) for x in (STAGE_A0, STAGE_B0) for s in hs]
        f = (lambda ap, h=h, cells=cells: float(np.mean([
            (ap_of(ap, 'B', a, h, s) - ap_of(ap, STAGE_B0, '-', h, s)) -
            (ap_of(ap, 'A', a, h, s) - ap_of(ap, STAGE_A0, '-', h, s)) for a, s in cells])))
        return (f if cells and set(need) <= have else None), cells

    stats, meta = {}, {}
    for h in C.MEASURE_HEADS:
        for label in list(arms) + [STAGE_A0, STAGE_B0]:
            ks = [k for k in have if k.split('|')[0] == label and k.split('|')[2] == h]
            if ks:
                stats[f'ap50|{label}|{h}'] = (lambda ap, ks=tuple(sorted(ks)): float(np.mean([ap[k] for k in ks])))
                meta[f'ap50|{label}|{h}'] = dict(kind='ap', n_luot=len(ks))
        for role, pairs in (('chinh', PAIRS_MAIN), ('bo_sung', PAIRS_SUPP)):
            for x, y in pairs:
                f, cells = pair_stat(x, y, h)
                if f is not None:
                    stats[f'hieu|{x}-{y}|{h}'] = f
                    meta[f'hieu|{x}-{y}|{h}'] = dict(kind='hieu', role=role if h == 'h0' else f'{role}_h2_bo_sung', cells=cells)
        for x in arms:
            f, cells = pair_stat(x, START_OF[x], h)
            if f is not None:
                stats[f'thich_nghi|{x}-{START_OF[x]}|{h}'] = f
                meta[f'thich_nghi|{x}-{START_OF[x]}|{h}'] = dict(kind='hieu', role='mo_ta', cells=cells)
        f, cells = pair_stat(STAGE_A0, STAGE_B0, h)
        if f is not None:
            stats[f'xuat_phat|A0-B0|{h}'] = f
            meta[f'xuat_phat|A0-B0|{h}'] = dict(kind='hieu', role='mo_ta', cells=cells)
        f, cells = adaptation_stat(h)
        if f is not None:
            stats[adapt_delta_key(h)] = f
            meta[adapt_delta_key(h)] = dict(kind='delta_adapt', role='bo_sung', formula=ADAPT_DELTA_FORMULA, cells=cells)
    for arm in arms:
        ks = [k for k in have if k.split('|')[0] == arm and k.split('|')[2] == 'p0']
        if ks:
            stats[f'p0|{arm}'] = (lambda ap, ks=tuple(sorted(ks)): float(np.mean([ap[k] for k in ks])))
            meta[f'p0|{arm}'] = dict(kind='ap', n_luot=len(ks))
    if 'C' in arms and 'B' in arms:
        common = sorted(set(aseeds['C']) & set(aseeds['B']))
        need = [f'{x}|{a}|p0|s-' for x in ('C', 'B') for a in common]
        if common and set(need) <= have:
            stats['hieu_p0|C-B'] = (lambda ap, common=tuple(common): float(np.mean([ap[f'C|{a}|p0|s-'] - ap[f'B|{a}|p0|s-'] for a in common])))
            meta['hieu_p0|C-B'] = dict(kind='hieu', role='phu', cells=[(a, '-') for a in common])
    preps = {k: DG.prepare(val_ids, val_gt, p, val_sing, ignore=True, iou_thr=C.PRIMARY_IOU) for k, p in preds.items()}
    gt_counts = next(iter(preps.values()))['gt_counts']
    full = {k: EV.ap_weighted(p)['ap'] for k, p in preps.items()}
    bs = EV.paired_bootstrap(len(val_ids), gt_counts, preps, stats, n_boot=n_boot, seed=seed)
    out = {}
    for k, f in stats.items():
        o = dict(meta[k], point=f(full), ci95=bs['ci95'][k])
        if o['kind'] == 'delta_adapt':
            h = k.split('|')[2]
            per = {f'a{a}_h{s}': (full[_pkey('B', a, h, s)] - full[_pkey(STAGE_B0, '-', h, s)]) -
                   (full[_pkey('A', a, h, s)] - full[_pkey(STAGE_A0, '-', h, s)]) for a, s in o['cells']}
        elif o['kind'] == 'hieu':
            x, y = k.split('|')[1].split('-') if not k.startswith('hieu_p0') else ('C', 'B')
            h = k.split('|')[2] if k.count('|') == 2 else 'p0'
            per = {}
            for a, s in o['cells']:
                if h == 'p0':
                    per[f'a{a}'] = full[f'{x}|{a}|p0|s-'] - full[f'{y}|{a}|p0|s-']
                else:
                    ax = a
                    ay = '-' if y in (STAGE_A0, STAGE_B0) else a
                    per[f'a{a}_h{s}'] = full[_pkey(x, ax, h, s)] - full[_pkey(y, ay, h, s)]
        if o['kind'] in ('hieu', 'delta_adapt'):
            o['per_pair'] = per
            o['sd_over_pairs'] = float(np.std(list(per.values()), ddof=1)) if len(per) > 1 else None
            o['n_pairs'] = len(per)
            o['cells'] = [list(map(str, c)) for c in o['cells']]
        out[k] = o
    if log:
        log(f"  bootstrap val: {bs['n_boot_used']} / {bs['n_boot']} lan rut dung (bo {bs['n_boot_dropped_no_pos']} lan khong co o duong), seed {seed}, "
            f"{len(preps)} luot cung bo phim rut")
    return dict(stats=out, ap50_by_run=full, arms=arms, adapt_seeds={a: list(v) for a, v in aseeds.items()}, n_val_images=len(val_ids),
                n_val_gt=int(gt_counts.sum()), n_boot=bs['n_boot'], n_boot_used=bs['n_boot_used'], n_boot_dropped_no_pos=bs['n_boot_dropped_no_pos'],
                boot_seed=int(seed), ignore='singleton ignore BAT (nhu val 2B)', iou=C.PRIMARY_IOU,
                directions=dict(chinh='AP50(C) - AP50(B), dau H0 moi (§5.3 / §9.3)',
                                bo_sung='AP50(B) - AP50(A); AP50(B) - AP50(D); Delta_adapt=(B-B0)-(A-A0); cung cac hieu duoi H2',
                                phu='P0(C) - P0(B)', mo_ta='hang - diem xuat phat (A: A0; D / B / C: B0); A0 - B0'))


def cond_text(label, a, head, hseed, n_img):
    '''Điều kiện của một hàng bảng, bằng chữ.'''
    s = f"VinDr val noi bo {n_img:,} phim, Nodule/Mass o >= 2 bac si, ignore singleton nhu 2B (PHAT TRIEN)"
    if label in C.ARMS:
        enc = (f"encoder {C.SOURCE_ENCODER} ({C.SOURCE_RUN} ep{C.SOURCE_EPOCH} EMA) thich nghi {C.ADAPT_EPOCHS} epoch, hang {C.ARM_NAME[label]}: "
               f"{C.ARM_TEXT[label]}, seed thich nghi {a}, export epoch {C.EXPORT_EPOCH}, suy luan u = {C.U_INFER:g}")
    elif label == STAGE_A0:
        enc = f"encoder {C.SOURCE_ENCODER} dong cung TRUOC thich nghi, TAT ghi nguoc (A0)"
    else:
        enc = f"encoder {C.SOURCE_ENCODER} dong cung TRUOC thich nghi, ghi thuong (B0 = 95a_doc_vt_b4v2 = 89r6b)"
    if head == 'p0':
        h = 'dau phu P0 Linear(768,5) hoc CUNG encoder trong luc thich nghi (khong phai dau do doc lap)'
    else:
        h = f"dau do {head} = {C.HEAD_TEXT[head]}, hoc moi tren dac trung dong cung (recipe 2B, TB trong so epoch 6-10), seed dau {hseed}"
    return f"{s}; {enc}; {h}"


def diagnose_runs(val_ids, val_gt, val_sing, preds, step_of=lambda label: C.ARM_STEP.get(label, 'xuat_phat')):
    '''Bảng §3.1 cho mọi lượt -> (hàng chẩn đoán, hàng sai số). Mỗi hàng ghi điều kiện bằng chữ.'''
    rd, re_ = [], []
    for k in sorted(preds):
        label, a, head, hs = k.split('|')
        hseed = hs[1:]
        recs = DG.per_image(val_ids, val_gt, preds[k], val_sing, ignore=True)
        d, er, _ = DG.summarize_run(recs)
        meta = dict(buoc=step_of(label), hang=label, seed_thich_nghi=a, dau=head, head_seed=hseed, tap='val',
                    dieu_kien=cond_text(label, a, head, hseed, len(val_ids)))
        rd += [dict(meta, **r) for r in d]
        re_ += [dict(meta, **r) for r in er]
    return rd, re_
