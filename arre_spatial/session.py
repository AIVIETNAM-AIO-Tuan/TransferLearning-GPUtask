# -*- coding: utf-8 -*-
"""Điều phối MỘT lượt G4 của Bước 3A cho một encoder của cặp (không gọi Drive — notebook truyền đường dẫn / dict đã tải):
    open_session -> (notebook_probe.backbone gắn lớp bọc) -> smoke -> extract_fitval -> train_all -> val_report -> write_outputs
  - open_session: khoá 2A hợp lệ -> dựng lại khoá 2B bằng mã 2B ở commit ghim và ĐỐI CHIẾU với khoá của lượt 89r6b cùng encoder (lệch -> dừng: khác
    mã / đích / recipe) -> khoá 3A -> đích đồng thuận fit / val (không đọc hộp test, không trích test).
  - smoke: trích + học 1 epoch mỗi đầu trên tập con, đo tốc độ, ĐỈNH bộ nhớ, dự toán cả lượt -> cổng <= 70 % bộ nhớ GPU + số tham số = đặc tả.
  - extract_fitval: đặc trưng patch fit + val (mã 2B), mặt nạ ô ứng viên; cổng: mặt nạ = (đích != -2) trên fit / val.
  - train_all: H0 / H1 / H2 x seed 42 / 43 / 44 (9 lượt), đủ 10 epoch, đầu TB epoch 6–10.
  - val_report: đầu TB trên val (AP50 ignore bật / tắt, AP75, recall theo cỡ) + đối chiếu H0 tính lại với đầu đã lưu của 89r6b (báo cáo, không cổng).
Mọi tệp ghi theo chỉ số ảnh; cổng PhysioNet chặn mã ảnh trong JSON / CSV."""
import json
import os
import time

import numpy as np
import pandas as pd
import torch

import vindr_bench
from vindr_bench.r6 import audit as AUD
from vindr_bench.r6 import config as C2
from vindr_bench.r6 import detection as DET
from vindr_bench.r6 import probe as PR
from vindr_bench.r6 import protocol2b as P2
from vindr_bench.r6 import targets as T

from . import __version__
from . import config as C
from . import protocol as PROT
from . import readers as RD


def open_session(cfg, parent_lock, probe_lock_89, encoder, log=print):
    assert encoder in C.READER_ENCODERS, f'{encoder!r} khong thuoc cap 3A {C.READER_ENCODERS} -> DUNG'
    t0 = time.time()
    P2.verify_parent_lock(parent_lock)
    probe_lock = P2.make_probe_lock(parent_lock, AUD.r6_code_sha256())
    if probe_lock['lock_sha256'] != probe_lock_89.get('lock_sha256'):
        raise PROT.LockError(f"khoa 2B dung lai {probe_lock['lock_sha256'][:12]} != khoa cua luot {C2.run_tag_probe(encoder)} "
                             f"{str(probe_lock_89.get('lock_sha256'))[:12]} (goi vindr_bench khac commit 89r6b?) -> DUNG")
    P2.verify_probe_lock(probe_lock_89, parent_lock)
    lock = PROT.make_reader_lock(probe_lock)
    inp = T.build_probe_inputs(cfg, parent_lock, with_per_reader=False, log=log)
    log(f"khoa 2A {probe_lock['parent_lock']['sha256'][:12]} -> khoa 2B {probe_lock['lock_sha256'][:12]} (= luot {C2.run_tag_probe(encoder)}) -> "
        f"khoa 3A {lock['lock_sha256'][:12]} | dau {list(C.HEADS)} x seed {list(C.HEAD_SEEDS)}, recipe 2B ({C2.SELECTION_RULE_2B}), chi val (khong test)")
    return dict(encoder=encoder, cfg=cfg, parent_lock=parent_lock, probe_lock=probe_lock, lock=lock, inp=inp, log=log, runs={},
                timing=dict(open_s=time.time() - t0, train_s={}), memory={}, feats=None, valid=None, val_preds={}, feature_stats={}, smoke=None,
                ref89=None, h0_parity=None)


def _targets(S, device):
    t = S['inp']['consensus']
    return dict(fit=(torch.from_numpy(t['fit_cls']).to(device), torch.from_numpy(t['fit_reg']).to(device)),
                val=(torch.from_numpy(t['val_cls']).to(device), torch.from_numpy(t['val_reg']).to(device)), pos_weight=t['pos_weight'])


def _gpu_mem():
    if not torch.cuda.is_available():
        return 0, 0
    return torch.cuda.max_memory_allocated(), torch.cuda.get_device_properties(0).total_memory


def chunk_bytes():
    '''Khúc suy luận val lớn nhất: H0 (khúc 2B 256 ảnh: float16 gom + float32) hoặc H1 / H2 (khúc 128 ảnh: float16 gom + 3 bản float32 768 kênh
       + 2 bản 536 kênh + 4 bản 64 kênh + đầu ra).'''
    h0 = C2.PREDICT_CHUNK * C.N_CELLS * C.FEATURE_DIM * (2 + 4)
    hg = C.PREDICT_CHUNK * C.N_CELLS * (C.FEATURE_DIM * 2 + 3 * C.FEATURE_DIM * 4 + 2 * C.H1_HIDDEN * 4 + 4 * C.MID * 4 + 2 * C.HEAD_OUT * 4)
    return max(h0, hg)


def smoke(S, mem_limit=C.MEM_LIMIT, n_fit=C.SMOKE_FIT_IMAGES, n_val=C.SMOKE_VAL_IMAGES):
    '''Tập con: trích đặc trưng, học 1 epoch mỗi đầu (seed 42), val cuối + đóng gói dự đoán. Đo tốc độ + đỉnh bộ nhớ, dự toán cả lượt, cổng.'''
    log, inp, dev = S['log'], S['inp'], S['device']
    t0 = time.time()
    if dev == 'cuda':
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    nfi = len(inp['fit_ids'])
    nf, nv = min(n_fit, nfi), min(n_val, len(inp['val_ids']))
    sub = S['ds_fitval'][:nf] + S['ds_fitval'][nfi:nfi + nv]
    feats, st = PR.extract_patch_features(S['enc'], S['ds'], sub, dev, S['amp'], num_workers=S['nw'])
    peak_extract, total = _gpu_mem()
    ids_sub = inp['fit_ids'][:nf] + inp['val_ids'][:nv]
    valid = torch.from_numpy(RD.valid_masks(ids_sub, inp['size_map'])).to(feats.device)
    cons = inp['consensus']
    fit_t = (torch.from_numpy(cons['fit_cls'][:nf]).to(feats.device), torch.from_numpy(cons['fit_reg'][:nf]).to(feats.device))
    val_t = (torch.from_numpy(cons['val_cls'][:nv]).to(feats.device), torch.from_numpy(cons['val_reg'][:nv]).to(feats.device))
    vids = inp['val_ids'][:nv]
    vgt, vsg = {k: inp['val_gt'][k] for k in vids}, {k: inp['val_sing'][k] for k in vids}
    rows_f, rows_v = list(range(nf)), list(range(nf, nf + nv))
    per = {}
    for kind in C.HEADS:
        t1 = time.time()
        run = RD.train_reader(kind, feats, valid, rows_f, rows_v, fit_t, val_t, cons['pos_weight'], C.HEAD_SEEDS[0], vids, vgt, vsg, inp['size_map'],
                              dev, epochs=1)
        t_train = time.time() - t1
        down = False
        if run['finite']:
            vp = RD.final_val(run, feats, valid, rows_v, val_t, cons['pos_weight'], vids, vgt, vsg, inp['size_map'])
            back = DET.unpack_predictions(DET.pack_predictions({run['run_key']: vp}, vids), vids)[run['run_key']]
            same = all(np.array_equal(back[k][f], vp[k][f]) for k in vids for f in ('boxes', 'scores', 'cell_ids'))
            m = RD.head_from_state(kind, run['avg_state'])
            json.dumps(AUD._jsonable(dict(final=run['final'], epochs=run['epochs'])))
            down = bool(same and 'learned' in run['final'] and RD.n_params(m) == C.EXPECTED_PARAMS[kind] == run['n_params'])
        per[kind] = dict(finite=bool(run['finite']), downstream_ok=down, seconds=round(t_train, 2), n_params=int(run['n_params']))
    peak, total = _gpu_mem()
    n_all = nfi + len(inp['val_ids'])
    store_b = n_all * C.N_CELLS * C.FEATURE_DIM * 2
    tgt_b = sum(cons[k].nbytes for k in ('fit_cls', 'fit_reg', 'val_cls', 'val_reg'))
    valid_b = n_all * C.N_CELLS
    sub_store_b = len(sub) * C.N_CELLS * C.FEATURE_DIM * 2
    ch_b = chunk_bytes()
    need = store_b + tgt_b + valid_b + max(0, peak - sub_store_b) + ch_b
    frac = need / total if total else 0.0
    ips = st['images_per_second']
    est_extract_min = n_all / ips / 60 if ips == ips and ips > 0 else float('nan')
    est_train_min = {k: v['seconds'] / max(1, nf + nv) * n_all * C.EPOCHS * len(C.HEAD_SEEDS) / 60 for k, v in per.items()}
    ok_finite = all(v['finite'] for v in per.values())
    ok_down = all(v['downstream_ok'] for v in per.values())
    ok_mem = (dev != 'cuda') or (frac <= mem_limit)
    S['smoke'] = dict(dat=ok_finite and ok_down and ok_mem, finite=ok_finite, downstream_ok=ok_down, mem_ok=ok_mem, per_head=per,
                      peak_gib=peak / 2 ** 30, peak_extract_gib=peak_extract / 2 ** 30, total_gib=total / 2 ** 30, projected_need_gib=need / 2 ** 30,
                      projected_fraction=frac, store_gib=store_b / 2 ** 30, targets_gib=tgt_b / 2 ** 30, chunk_gib=ch_b / 2 ** 30,
                      images_per_second=ips, est_extract_min=est_extract_min, est_train_min=est_train_min, minutes=(time.time() - t0) / 60,
                      subset=dict(fit=nf, val=nv))
    sm = S['smoke']
    log(f"chay thu {'DAT' if sm['dat'] else 'TRUOT'} ({sm['minutes']:.1f} phut; tap con fit {nf} / val {nv}, 1 epoch moi dau, so do VO NGHIA): "
        + ' | '.join(f"{k} {'huu han' if v['finite'] else 'KHONG HUU HAN'}, khau sau hoc {'DAT' if v['downstream_ok'] else 'TRUOT'}, {v['n_params']:,} tham so, "
                     f"{v['seconds']:.1f} s" for k, v in per.items())
        + f" | trich {ips:.0f} anh/s | GPU dinh tap con {sm['peak_gib']:.1f} GiB | du toan ca luot: kho dac trung {sm['store_gib']:.1f} GiB + dich "
        f"{sm['targets_gib']:.2f} GiB + mo hinh / kich hoat {max(0, peak - sub_store_b) / 2 ** 30:.1f} GiB + khuc suy luan {sm['chunk_gib']:.1f} GiB = "
        f"{sm['projected_need_gib']:.1f} / {sm['total_gib']:.1f} GiB ({frac:.0%}, nguong {mem_limit:.0%}: {'DAT' if ok_mem else 'TRUOT'}) | uoc (chua do o co "
        f"that): trich fit + val {est_extract_min:.0f} phut, hoc + val " + ', '.join(f'{k} {v:.0f}' for k, v in est_train_min.items())
        + f" phut ({len(C.HEAD_SEEDS)} seed x {C.EPOCHS} epoch moi dau)")
    del feats, fit_t, val_t, valid
    if dev == 'cuda':
        torch.cuda.empty_cache()
    why = 'khong huu han' if not ok_finite else ('khau sau hoc / so tham so loi' if not ok_down else 'vuot nguong bo nho')
    assert sm['dat'], f'chay thu TRUOT ({why}) -> DUNG truoc luot day du, gui Claude dong tren'
    return sm


def extract_fitval(S):
    inp, dev = S['inp'], S['device']
    t0 = time.time()
    if dev == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    S['feats'], st = PR.extract_patch_features(S['enc'], S['ds'], S['ds_fitval'], dev, S['amp'], num_workers=S['nw'], log=S['log'])
    S['feature_stats']['fit_val'] = st
    nfi = len(inp['fit_ids'])
    S['rows_fit'] = list(range(nfi))
    S['rows_val'] = list(range(nfi, nfi + len(inp['val_ids'])))
    S['valid'] = torch.from_numpy(RD.valid_masks(inp['fit_ids'] + inp['val_ids'], inp['size_map'])).to(S['feats'].device)
    S['tg'] = _targets(S, S['feats'].device)
    ok = (torch.equal(S['valid'][:nfi], S['tg']['fit'][0] != -2) and torch.equal(S['valid'][nfi:], S['tg']['val'][0] != -2))
    assert ok, 'mat na o ung vien KHAC (dich != -2) -> sai thu tu hang / kich thuoc anh. DUNG'
    S['timing']['extract_s'] = time.time() - t0
    S['log'](f"  mat na o ung vien {int(S['valid'].sum()):,} / {S['valid'].numel():,} o = (dich != -2) tren fit + val: DAT")
    return st


def train_all(S):
    inp, log, tg = S['inp'], S['log'], S['tg']
    t0 = time.time()
    for kind in C.HEADS:
        for seed in C.HEAD_SEEDS:
            log(f"  luot {C.run_key(kind, seed)} ({C.HEAD_TEXT[kind]}): {C.EPOCHS} epoch, lo {C2.PROBE_RECIPE_2B['batch_size']}, dau cuoi = TB trong so "
                f"epoch {C.AVERAGE_EPOCHS[0]}-{C.AVERAGE_EPOCHS[-1]}")
            t1 = time.time()
            r = RD.train_reader(kind, S['feats'], S['valid'], S['rows_fit'], S['rows_val'], tg['fit'], tg['val'], tg['pos_weight'], seed, inp['val_ids'],
                                inp['val_gt'], inp['val_sing'], inp['size_map'], S['device'], log=log)
            S['runs'][r['run_key']] = r
            S['timing']['train_s'][r['run_key']] = round(time.time() - t1, 2)
    S['timing']['train_total_s'] = time.time() - t0
    S['memory']['peak_after_train_gib'] = _gpu_mem()[0] / 2 ** 30
    return {k: v['finite'] for k, v in S['runs'].items()}


def h0_parity(S):
    '''H0 tính lại trong phiên so với đầu đã lưu của 89r6b cùng encoder (probe_heads.npz, val_final.csv, đặc trưng thống kê). BÁO CÁO, không cổng:
       trích đặc trưng lại có thể không trùng từng bit; khác -> mốc H0 của 3A là H0 tính lại (đặc tả §3.2).'''
    ref = S.get('ref89')
    if not ref:
        return None
    out = {}
    vf = ref['val_final'].set_index('run_key') if 'run_key' in ref['val_final'] else None
    for s in C.HEAD_SEEDS:
        r = S['runs'].get(C.run_key('h0', s))
        old = ref['heads'].get(C2.run_key(C2.RECIPE_CONSENSUS, s))
        if r is None or r['avg_state'] is None or old is None:
            out[str(s)] = None
            continue
        Wn, bn = r['avg_state']['weight'], r['avg_state']['bias']
        Wo, bo = np.asarray(old[0]), np.asarray(old[1])
        ap_old = float(vf.loc[C2.run_key(C2.RECIPE_CONSENSUS, s), 'val_ap50_ignore_on']) if vf is not None else float('nan')
        ap_new = float(r['final']['ap50_ignore_on']) if r.get('final') else float('nan')
        out[str(s)] = dict(head_bitwise_equal=bool(np.array_equal(Wn, Wo) and np.array_equal(bn, bo)),
                           max_abs_head_diff=float(max(np.abs(Wn - Wo).max(), np.abs(bn - bo).max())), val_ap50_new=ap_new, val_ap50_89r6b=ap_old,
                           val_ap50_delta=ap_new - ap_old)
    fs_new = S['feature_stats'].get('fit_val') or {}
    fs_old = ((ref.get('manifest') or {}).get('feature_stats') or {}).get('fit_val') or {}
    out['feature_stats'] = dict(new={k: fs_new.get(k) for k in ('mean', 'std', 'max_abs', 'n_images')},
                                old_89r6b={k: fs_old.get(k) for k in ('mean', 'std', 'max_abs', 'n_images')},
                                equal=all(fs_new.get(k) == fs_old.get(k) for k in ('mean', 'std', 'max_abs', 'n_images')))
    return out


def val_report(S):
    '''Đầu TB trên val (so ba đầu = phát triển) + cổng ổn định (hữu hạn, loss val dưới đầu khởi tạo — báo cáo) + đối chiếu H0 với 89r6b. -> DataFrame.'''
    inp, tg, log = S['inp'], S['tg'], S['log']
    t0 = time.time()
    rows = []
    for rk, r in S['runs'].items():
        if r['avg_state'] is None:
            rows.append(dict(encoder=S['encoder'], run_key=rk, head=r['head'], head_seed=r['seed'], finite=False))
            continue
        S['val_preds'][rk] = RD.final_val(r, S['feats'], S['valid'], S['rows_val'], tg['val'], tg['pos_weight'], inp['val_ids'], inp['val_gt'],
                                          inp['val_sing'], inp['size_map'])
        f = r['final']
        rows.append(dict(encoder=S['encoder'], run_key=rk, head=r['head'], head_seed=r['seed'], finite=True, n_params=r['n_params'],
                         dieu_kien=(f"VinDr val noi bo {len(inp['val_ids'])} phim, Nodule/Mass o >= 2 bac si (ignore singleton), kho kcb 518; dac trung "
                                    f"dong cung {S['encoder']} ({C2.BACKBONE_NOTE[S['encoder']]}); dau {r['head']} = {C.HEAD_TEXT[r['head']]}; TB trong so "
                                    f"epoch 6-10; seed {r['seed']}"),
                         val_ap50_ignore_on=f['ap50_ignore_on'], val_ap50_ignore_off=f['ap50_ignore_off'], val_ap75_ignore_on=f['ap75_ignore_on'],
                         val_recall_at_1fp=f['recall_at_1fp'], val_max_recall=f['max_recall'], val_n_detections=f['n_detections'],
                         val_n_ignored_detections=f['n_ignored_detections'], val_n_images_with_ignored_detections=f['n_images_with_ignored_detections'],
                         **{f'val_recall_1fp_{b}': f['size_recall_at_1fp'][b] for b in C.SIZE_BUCKETS},
                         **{f'val_n_gt_{b}': f['size_counts'][b]['n_gt'] for b in C.SIZE_BUCKETS},
                         val_loss=f['val_loss'], val_loss_init_head=f['val_loss_init_head'], learned=bool(f['learned'])))
    df = pd.DataFrame(rows)
    S['val_final'] = df
    S['stable'] = bool(len(df) and df['finite'].all() and df['learned'].fillna(False).astype(bool).all())
    S['timing']['val_s'] = time.time() - t0
    S['memory']['peak_after_val_gib'] = _gpu_mem()[0] / 2 ** 30
    for r in rows:
        if r.get('finite'):
            log(f"  {r['run_key']:>6}: AP50 val {r['val_ap50_ignore_on']:.3f} (ignore tat {r['val_ap50_ignore_off']:.3f}) | AP75 {r['val_ap75_ignore_on']:.3f} | "
                f"R@1FP {r['val_recall_at_1fp']:.3f} (theo co " + ' / '.join(f"{r[f'val_recall_1fp_{b}']:.3f}" for b in C.SIZE_BUCKETS)
                + f") | loss val {r['val_loss']:.4f} (dau khoi tao {r['val_loss_init_head']:.4f})")
    log(f"on dinh: {'DAT' if S['stable'] else 'TRUOT'} (moi luot huu han + loss val cua dau TB < dau khoi tao) — val de so ba dau (phat trien), khong chon")
    S['h0_parity'] = par = h0_parity(S)
    if par:
        seeds = [par[str(s)] for s in C.HEAD_SEEDS if par.get(str(s))]
        log(f"H0 tinh lai so voi dau da luu cua {C2.run_tag_probe(S['encoder'])}: dau trung tung bit {sum(p['head_bitwise_equal'] for p in seeds)} / "
            f"{len(seeds)} seed, lech trong so max {max((p['max_abs_head_diff'] for p in seeds), default=float('nan')):.1e} | AP50 val moi - cu: "
            + ', '.join(f"s{s} {par[str(s)]['val_ap50_delta']:+.4f}" for s in C.HEAD_SEEDS if par.get(str(s)))
            + f" | thong ke dac trung fit + val {'TRUNG' if par['feature_stats']['equal'] else 'KHAC'} 89r6b (bao cao, khong cong)")
    return df


def _no_ids(text, ids):
    sample = set(ids[:300]) | set(ids[-300:])
    assert not any(k in text for k in sample), 'tep ban giao chua ma anh VinDr -> VI PHAM LUAT PHYSIONET, DUNG'


def manifest(S, env=None):
    inp = S['inp']
    ps = inp['primary_summary']
    runs = {}
    for rk, r in S['runs'].items():
        runs[rk] = dict(head=r['head'], seed=r['seed'], init_sha256=r['init_sha256'], order_sha256=r['order_sha256'], n_params=r['n_params'],
                        finite=r['finite'], avg_epochs=r.get('avg_epochs'), epochs=r['epochs'], final=r['final'],
                        **({'init_sha256_2b': r['init_sha256_2b']} if 'init_sha256_2b' in r else {}))
    return dict(schema_version=C.SCHEMA_VERSION, step=C.STEP, package_version=__version__, code_sha256=PROT.code_sha256(),
                vindr_bench_version=vindr_bench.__version__, r6_code_sha256=AUD.r6_code_sha256(), encoder=S['encoder'], run_tag=C.run_tag_reader(S['encoder']),
                lock_sha256=S['lock']['lock_sha256'], probe_lock_sha256=S['probe_lock']['lock_sha256'], parent_lock_sha256=S['probe_lock']['parent_lock']['sha256'],
                split_fingerprints=inp['fingerprints'],
                cases=dict(fit_images=len(inp['fit_ids']), val_images=len(inp['val_ids']), fit_pos_images=ps['fit_pos_images'],
                           fit_instances=ps['fit_fused_instances'], val_pos_images=ps['val_pos_images'], val_instances=ps['val_fused_instances'],
                           fit_pos_cells=ps['fit_pos_cells'], pos_weight=inp['consensus']['pos_weight']),
                n_params={h: C.EXPECTED_PARAMS[h] for h in C.HEADS}, feature_stats=S['feature_stats'], smoke=S.get('smoke'), stable=S.get('stable'),
                h0_parity=S.get('h0_parity'), timing=S['timing'], memory=S['memory'], runs=runs, environment=env or {})


def write_outputs(S, out_dir, env=None):
    '''Tệp bàn giao của lượt vào out_dir -> danh sách tên tệp.'''
    os.makedirs(out_dir, exist_ok=True)
    inp = S['inp']
    all_ids = inp['fit_ids'] + inp['val_ids'] + inp['test_ids']
    files = []
    man = manifest(S, env)
    mon = pd.DataFrame([dict(encoder=S['encoder'], run_key=rk, head=r['head'], head_seed=r['seed'], **e) for rk, r in S['runs'].items() for e in r['epochs']])
    for name, obj in ((C.LOCK_JSON, S['lock']), (C.READER_MANIFEST_JSON, man)):
        _no_ids(json.dumps(AUD._jsonable(obj)), all_ids)
        AUD.write_atomic_json(os.path.join(out_dir, name), obj)
        files.append(name)
    for name, df in ((C.READER_MONITOR_CSV, mon), (C.READER_VAL_FINAL_CSV, S.get('val_final', pd.DataFrame()))):
        _no_ids(df.to_csv(index=False), all_ids)
        AUD.write_atomic_csv(os.path.join(out_dir, name), df)
        files.append(name)
    heads = {f'{rk}__{k}': v for rk, r in S['runs'].items() if r['avg_state'] is not None for k, v in r['avg_state'].items()}
    np.savez(os.path.join(out_dir, C.READER_HEADS_NPZ), **heads)
    files.append(C.READER_HEADS_NPZ)
    if S['val_preds']:
        np.savez(os.path.join(out_dir, C.READER_VAL_PRED_NPZ), **DET.pack_predictions(S['val_preds'], inp['val_ids']))
        files.append(C.READER_VAL_PRED_NPZ)
    return files


def load_heads(path):
    '''reader_heads.npz -> {run_key: {tên tham số: mảng}}.'''
    z = np.load(path)
    out = {}
    for k in z.files:
        rk, name = k.split('__', 1)
        out.setdefault(rk, {})[name] = z[k]
    return out
