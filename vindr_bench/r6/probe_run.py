# -*- coding: utf-8 -*-
"""Điều phối MỘT lượt encoder của Bước 2B (không gọi Drive — notebook / CLI truyền đường dẫn cục bộ):
    open_session -> attach -> smoke -> extract_fitval -> train_all -> val_report -> predict_test -> write_outputs
  - open_session: khoá 2A hợp lệ -> dựng lại + đối chiếu đích -> khoá 2B (trước mọi đặc trưng test).
  - smoke: trích + học thử trên tập con, đo tốc độ, ĐỈNH bộ nhớ GPU và dự toán cả lượt -> cổng <= 70 % bộ nhớ GPU.
  - val_report: head trung bình epoch 6–10 trên val (theo dõi) + cổng ổn định (hữu hạn, loss val dưới loss của head khởi tạo) trước khi trích test.
  - predict_test: trích đặc trưng 3.000 ảnh test SAU khi khoá + học xong, dự đoán bằng head trung bình; KHÔNG đọc hộp test (lượt chấm CPU mới đọc).
Mọi tệp ghi theo chỉ số ảnh; cổng PhysioNet chặn mã ảnh trong JSON / CSV."""
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from .. import __version__
from . import audit as AUD
from . import config as C
from . import probe as PR
from . import protocol2b as P2
from . import targets as T


def open_session(cfg, parent_lock, encoder, log=print):
    assert encoder in C.PROBE_ENCODERS, f'{encoder!r} khong thuoc {C.PROBE_ENCODERS} -> DUNG'
    t0 = time.time()
    parent_sha = P2.verify_parent_lock(parent_lock)
    probe_lock = P2.make_probe_lock(parent_lock, AUD.r6_code_sha256())
    inp = T.build_probe_inputs(cfg, parent_lock, with_per_reader=(encoder in C.PER_READER_ENCODERS), log=log)
    log(f'khoa 2A {parent_sha[:12]} (DỰNG) -> khoa 2B {probe_lock["lock_sha256"][:12]} | recipe: {C.SELECTION_RULE_2B}, seed head {list(C.HEAD_SEEDS)}, '
        f'nhanh {list(C.recipes_for(encoder))}')
    return dict(encoder=encoder, cfg=cfg, parent_lock=parent_lock, probe_lock=probe_lock, inp=inp, log=log, runs={}, timing=dict(open_s=time.time() - t0),
                feats=None, val_preds={}, test_preds={}, feature_stats={}, smoke=None)


def attach(S, enc, dataset, key_index, device, amp=None, num_workers=0):
    '''Gắn lớp bọc (eval, đông cứng) + tập ảnh; key_index = {mã ảnh: chỉ số trong dataset}. Mọi ảnh fit / val / test phải có.'''
    inp = S['inp']
    miss = [k for k in inp['fit_ids'] + inp['val_ids'] + inp['test_ids'] if k not in key_index]
    assert not miss, f'{len(miss)} anh cua chi muc r6 khong co trong kho anh -> DUNG'
    enc.eval()
    S.update(enc=enc, ds=dataset, device=device, amp=amp, nw=int(num_workers),
             ds_fitval=[key_index[k] for k in inp['fit_ids'] + inp['val_ids']], ds_test=[key_index[k] for k in inp['test_ids']])
    S['enc_param_sha'] = PR.tensor_sha256(*[p.detach().float().cpu() for p in list(enc.parameters())[:4]]) if any(True for _ in enc.parameters()) else None
    return S


def _targets_on(S, device):
    inp = S['inp']
    out = {}
    for rc in C.recipes_for(S['encoder']):
        t = inp['consensus'] if rc == C.RECIPE_CONSENSUS else inp['per_reader']
        out[rc] = dict(fit=(torch.from_numpy(t['fit_cls']).to(device), torch.from_numpy(t['fit_reg']).to(device)),
                       val=(torch.from_numpy(t['val_cls']).to(device), torch.from_numpy(t['val_reg']).to(device)), pos_weight=t['pos_weight'])
    return out


def _gpu_mem():
    if not torch.cuda.is_available():
        return 0, 0
    return torch.cuda.max_memory_allocated(), torch.cuda.get_device_properties(0).total_memory


def smoke(S, mem_limit=0.70, n_fit=C.SMOKE_FIT_IMAGES, n_val=C.SMOKE_VAL_IMAGES):
    '''Chạy thử trên tập con: trích đặc trưng, học 1 epoch nhánh chính seed 42, giải mã val. Đo tốc độ + đỉnh bộ nhớ, dự toán cả lượt, cổng bộ nhớ.'''
    log, inp, dev = S['log'], S['inp'], S['device']
    t0 = time.time()
    if dev == 'cuda':
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    nf, nv = min(n_fit, len(inp['fit_ids'])), min(n_val, len(inp['val_ids']))
    sub = S['ds_fitval'][:nf] + S['ds_fitval'][len(inp['fit_ids']):len(inp['fit_ids']) + nv]
    feats, st = PR.extract_patch_features(S['enc'], S['ds'], sub, dev, S['amp'], num_workers=S['nw'])
    peak_extract, total = _gpu_mem()
    cons = inp['consensus']
    fit_t = (torch.from_numpy(cons['fit_cls'][:nf]).to(dev), torch.from_numpy(cons['fit_reg'][:nf]).to(dev))
    val_t = (torch.from_numpy(cons['val_cls'][:nv]).to(dev), torch.from_numpy(cons['val_reg'][:nv]).to(dev))
    vids = inp['val_ids'][:nv]
    t1 = time.time()
    run = PR.train_run(feats, list(range(nf)), list(range(nf, nf + nv)), fit_t, val_t, val_t, cons['pos_weight'], cons['pos_weight'], C.HEAD_SEEDS[0],
                       C.RECIPE_CONSENSUS, vids, {k: inp['val_gt'][k] for k in vids}, {k: inp['val_sing'][k] for k in vids}, inp['size_map'], dev, epochs=1)
    t_train = time.time() - t1
    # khâu sau học trên cùng tập con (val đứng thay test — KHÔNG đụng ảnh test): head TB -> val cuối -> đóng gói / mở dự đoán -> JSON bàn giao
    vgt, vsg = {k: inp['val_gt'][k] for k in vids}, {k: inp['val_sing'][k] for k in vids}
    down_ok = False
    if run['finite']:
        vp = PR.final_val(run, feats, list(range(nf, nf + nv)), val_t, val_t, cons['pos_weight'], cons['pos_weight'], vids, vgt, vsg, inp['size_map'])
        back = PR.unpack_predictions(PR.pack_predictions({run['run_key']: vp}, vids), vids)[run['run_key']]
        same = all(np.array_equal(back[k]['boxes'], vp[k]['boxes']) and np.array_equal(back[k]['scores'], vp[k]['scores'])
                   and np.array_equal(back[k]['cell_ids'], vp[k]['cell_ids']) for k in vids)
        txt = json.dumps(AUD._jsonable(dict(final=run['final'], epochs=run['epochs'], avg_epochs=run['avg_epochs'])))
        down_ok = bool(same and 'learned' in run['final'] and len(txt) > 0)
    peak, total = _gpu_mem()
    n_all = len(inp['fit_ids']) + len(inp['val_ids'])
    store_b = n_all * C.N_CELLS * C.FEATURE_DIM * 2
    tgt_b = sum(a.nbytes for t in ([inp['consensus']] + ([inp['per_reader']] if inp['per_reader'] is not None else []))
                for a in (t['fit_cls'], t['fit_reg'], t['val_cls'], t['val_reg']))
    sub_store_b = len(sub) * C.N_CELLS * C.FEATURE_DIM * 2
    chunk_b = C.PREDICT_CHUNK * C.N_CELLS * C.FEATURE_DIM * (2 + 4)     # khúc suy luận val / test đầy đủ (float16 gom + float32) — tập con nhỏ hơn
    need = store_b + tgt_b + max(0, peak - sub_store_b) + chunk_b
    frac = need / total if total else 0.0
    ips = st['images_per_second']
    n_runs = len(C.recipes_for(S['encoder'])) * len(C.HEAD_SEEDS)
    est_extract_min = (n_all + len(inp['test_ids'])) / ips / 60 if ips == ips and ips > 0 else float('nan')
    per_img_epoch = t_train / max(1, nf + nv)
    est_train_min = per_img_epoch * n_all * C.EPOCHS_2B * n_runs / 60
    ok_finite = bool(run['finite'])
    ok_mem = (dev != 'cuda') or (frac <= mem_limit)
    S['smoke'] = dict(dat=ok_finite and ok_mem and down_ok, finite=ok_finite, mem_ok=ok_mem, downstream_ok=down_ok, peak_gib=peak / 2 ** 30,
                      total_gib=total / 2 ** 30,
                      projected_need_gib=need / 2 ** 30, projected_fraction=frac, store_gib=store_b / 2 ** 30, targets_gib=tgt_b / 2 ** 30,
                      images_per_second=ips, est_extract_min=est_extract_min, est_train_min=est_train_min, n_runs=n_runs, minutes=(time.time() - t0) / 60,
                      subset=dict(fit=nf, val=nv), peak_extract_gib=peak_extract / 2 ** 30)
    sm = S['smoke']
    log(f"chay thu {'DAT' if sm['dat'] else 'TRUOT'} ({sm['minutes']:.1f} phut; tap con fit {nf} / val {nv}, 1 epoch, so do VO NGHIA): huu han "
        f"{'DAT' if ok_finite else 'TRUOT'} | khau sau hoc (val cuoi, dong goi du doan, JSON) {'DAT' if down_ok else 'TRUOT'} | trich {ips:.0f} anh/s | "
        f"GPU dinh tap con {sm['peak_gib']:.1f} GiB | du toan ca luot: kho dac trung "
        f"{sm['store_gib']:.1f} GiB + dich {sm['targets_gib']:.2f} GiB + mo hinh / kich hoat {max(0, peak - sub_store_b) / 2 ** 30:.1f} GiB + khuc suy "
        f"luan {chunk_b / 2 ** 30:.1f} GiB = "
        f"{sm['projected_need_gib']:.1f} / {sm['total_gib']:.1f} GiB ({frac:.0%}, nguong {mem_limit:.0%}: {'DAT' if ok_mem else 'TRUOT'}) | "
        f"uoc thoi gian: trich {est_extract_min:.0f} phut (fit + val + test), hoc + val {est_train_min:.0f} phut ({n_runs} luot x {C.EPOCHS_2B} epoch)")
    del feats, fit_t, val_t, run
    if dev == 'cuda':
        torch.cuda.empty_cache()
    why = 'khong huu han' if not ok_finite else ('khau sau hoc loi' if not down_ok else 'vuot nguong bo nho')
    assert sm['dat'], f"chay thu TRUOT ({why}) -> DUNG truoc luot day du, gui Claude dong tren"
    return sm


def extract_fitval(S):
    inp, dev = S['inp'], S['device']
    if dev == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    S['feats'], st = PR.extract_patch_features(S['enc'], S['ds'], S['ds_fitval'], dev, S['amp'], num_workers=S['nw'], log=S['log'])
    S['feature_stats']['fit_val'] = st
    S['rows_fit'] = list(range(len(inp['fit_ids'])))
    S['rows_val'] = list(range(len(inp['fit_ids']), len(inp['fit_ids']) + len(inp['val_ids'])))
    S['tg'] = _targets_on(S, S['feats'].device)
    return st


def train_all(S):
    inp, log = S['inp'], S['log']
    tg = S['tg']
    cons_val = tg[C.RECIPE_CONSENSUS]['val']
    t0 = time.time()
    for rc in C.recipes_for(S['encoder']):
        for seed in C.HEAD_SEEDS:
            log(f"  luot {C.run_key(rc, seed)}: {C.EPOCHS_2B} epoch, lo {C.PROBE_RECIPE_2B['batch_size']}, head cuoi = TB trong so epoch "
                f"{C.AVERAGE_EPOCHS[0]}-{C.AVERAGE_EPOCHS[-1]}")
            r = PR.train_run(S['feats'], S['rows_fit'], S['rows_val'], tg[rc]['fit'], tg[rc]['val'], cons_val, tg[rc]['pos_weight'],
                             tg[C.RECIPE_CONSENSUS]['pos_weight'], seed, rc, inp['val_ids'], inp['val_gt'], inp['val_sing'], inp['size_map'],
                             S['device'], log=log)
            S['runs'][r['run_key']] = r
    S['timing']['train_s'] = time.time() - t0
    return {k: v['finite'] for k, v in S['runs'].items()}


def val_report(S):
    '''Head trung bình trên val (CHỈ theo dõi) + cổng ổn định trước khi trích test. -> DataFrame.'''
    inp, tg, log = S['inp'], S['tg'], S['log']
    rows = []
    for rk, r in S['runs'].items():
        if r['avg_head'] is None:
            rows.append(dict(run_key=rk, recipe=r['recipe'], head_seed=r['seed'], finite=False))
            continue
        S['val_preds'][rk] = PR.final_val(r, S['feats'], S['rows_val'], tg[r['recipe']]['val'], tg[C.RECIPE_CONSENSUS]['val'], tg[r['recipe']]['pos_weight'],
                                          tg[C.RECIPE_CONSENSUS]['pos_weight'], inp['val_ids'], inp['val_gt'], inp['val_sing'], inp['size_map'])
        f = r['final']
        rows.append(dict(encoder=S['encoder'], run_key=rk, recipe=r['recipe'], head_seed=r['seed'], finite=True,
                         dieu_kien=(f"VinDr val noi bo {len(inp['val_ids'])} phim, Nodule/Mass o >= 2 bac si, kho kcb 518; head TB trong so epoch 6-10; "
                                    f"recipe {r['recipe']}; KHONG dung de chon"),
                         val_ap50_ignore_on=f['ap50_ignore_on'], val_ap50_ignore_off=f['ap50_ignore_off'], val_ap75_ignore_on=f['ap75_ignore_on'],
                         val_recall_at_1fp=f['recall_at_1fp'], val_max_recall=f['max_recall'], val_n_detections=f['n_detections'],
                         val_n_ignored_detections=f['n_ignored_detections'], val_n_images_with_ignored_detections=f['n_images_with_ignored_detections'],
                         val_loss=f['val_loss'], val_loss_consensus=f['val_loss_consensus'], val_loss_init_head=f['val_loss_init_head'],
                         learned=f['learned']))
    df = pd.DataFrame(rows)
    S['val_final'] = df
    stable = bool(len(df) and df['finite'].all() and df['learned'].fillna(False).all())
    S['stable'] = stable
    for r in rows:
        if r.get('finite'):
            log(f"  {r['run_key']:>16}: AP50 val {r['val_ap50_ignore_on']:.3f} (ignore tat {r['val_ap50_ignore_off']:.3f}) | AP75 {r['val_ap75_ignore_on']:.3f} | "
                f"R@1FP {r['val_recall_at_1fp']:.3f} | {r['val_n_ignored_detections']} detection bi ignore tren {r['val_n_images_with_ignored_detections']} "
                f"phim | loss val {r['val_loss']:.4f} (head khoi tao {r['val_loss_init_head']:.4f})")
    log(f"cong on dinh truoc test: {'DAT' if stable else 'TRUOT'} (moi luot huu han + loss val cua head TB < head khoi tao) — val chi theo doi, khong chon")
    return df


def predict_test(S, require_stable=True):
    '''Trích 3.000 ảnh test (sau khi khoá + học xong), dự đoán bằng head trung bình của mọi lượt. Không đọc hộp test.'''
    assert not require_stable or S.get('stable'), 'cong on dinh TRUOT -> KHONG trich test; sua recipe tren fit / val truoc (§2C.2). DUNG'
    inp, dev = S['inp'], S['device']
    S['feats'] = None
    S.pop('tg', None)
    if dev == 'cuda':
        torch.cuda.empty_cache()
    feats_te, st = PR.extract_patch_features(S['enc'], S['ds'], S['ds_test'], dev, S['amp'], num_workers=S['nw'], log=S['log'])
    S['feature_stats']['test'] = st
    rows = list(range(len(inp['test_ids'])))
    for rk, r in S['runs'].items():
        Wa, ba = (torch.from_numpy(a) for a in r['avg_head'])
        S['test_preds'][rk] = PR.decode(PR.head_outputs(feats_te, rows, Wa, ba), inp['test_ids'], inp['size_map'])
        r['test_predicted'] = True
        r['n_test_detections'] = int(sum(len(p['scores']) for p in S['test_preds'][rk].values()))
    del feats_te
    if dev == 'cuda':
        torch.cuda.empty_cache()
    S['log'](f"du doan test: {len(S['test_preds'])} luot x {len(inp['test_ids']):,} phim (hop test CHUA mo — luot cham CPU {C.EVAL_NOTEBOOK} doc sau)")
    return {rk: r['n_test_detections'] for rk, r in S['runs'].items()}


def _no_ids(text, ids):
    sample = set(ids[:300]) | set(ids[-300:])
    assert not any(k in text for k in sample), 'tep ban giao chua ma anh VinDr -> VI PHAM LUAT PHYSIONET, DUNG'


def manifest(S, env=None):
    inp = S['inp']
    runs = {}
    for rk, r in S['runs'].items():
        runs[rk] = dict(recipe=r['recipe'], seed=r['seed'], init_sha256=r['init_sha256'], order_sha256=r['order_sha256'], finite=r['finite'],
                        avg_epochs=r.get('avg_epochs'), test_predicted=bool(r.get('test_predicted')), n_test_detections=r.get('n_test_detections'),
                        epochs=r['epochs'], final=r['final'])
    return dict(schema_version=C.SCHEMA_VERSION_2B, package_version=__version__, code_sha256=AUD.r6_code_sha256(), encoder=S['encoder'],
                run_tag=C.run_tag_probe(S['encoder']), probe_lock_sha256=S['probe_lock']['lock_sha256'],
                parent_lock_sha256=S['probe_lock']['parent_lock']['sha256'], split_fingerprints=inp['fingerprints'], test_md5_khoa=inp['test_md5_khoa'],
                n_images=dict(fit=len(inp['fit_ids']), val=len(inp['val_ids']), test=len(inp['test_ids'])), target_pos_weight={
                    rc: (inp['consensus'] if rc == C.RECIPE_CONSENSUS else inp['per_reader'])['pos_weight'] for rc in C.recipes_for(S['encoder'])},
                feature_stats=S['feature_stats'], smoke=S.get('smoke'), stable_before_test=S.get('stable'), timing=S['timing'], runs=runs,
                environment=env or {})


def write_outputs(S, out_dir, env=None):
    '''Ghi các tệp bàn giao của lượt vào out_dir -> danh sách tên tệp.'''
    os.makedirs(out_dir, exist_ok=True)
    inp = S['inp']
    all_ids = inp['fit_ids'] + inp['val_ids'] + inp['test_ids']
    files = []
    man = manifest(S, env)
    mon = pd.DataFrame([dict(encoder=S['encoder'], run_key=rk, recipe=r['recipe'], head_seed=r['seed'], **e) for rk, r in S['runs'].items() for e in r['epochs']])
    for name, obj in ((C.PROBE_LOCK_JSON, S['probe_lock']), (C.PROBE_MANIFEST_JSON, man), (C.TARGET_STATS_JSON, dict(
            primary_summary=inp['primary_summary'], stats=inp['stats'], parent_lock_sha256=S['probe_lock']['parent_lock']['sha256']))):
        _no_ids(json.dumps(AUD._jsonable(obj)), all_ids)
        AUD.write_atomic_json(os.path.join(out_dir, name), obj)
        files.append(name)
    for name, df in ((C.VAL_MONITOR_CSV, mon), (C.VAL_FINAL_CSV, S.get('val_final', pd.DataFrame()))):
        _no_ids(df.to_csv(index=False), all_ids)
        AUD.write_atomic_csv(os.path.join(out_dir, name), df)
        files.append(name)
    heads = {}
    for rk, r in S['runs'].items():
        for e, (W, b) in enumerate(r['epoch_heads'], 1):
            heads[f'{rk}__ep{e:02d}__W'], heads[f'{rk}__ep{e:02d}__b'] = W, b
        if r['avg_head'] is not None:
            heads[f'{rk}__avg__W'], heads[f'{rk}__avg__b'] = r['avg_head']
    np.savez(os.path.join(out_dir, C.HEADS_NPZ), **heads)
    files.append(C.HEADS_NPZ)
    if S['val_preds']:
        np.savez(os.path.join(out_dir, C.VAL_PRED_NPZ), **PR.pack_predictions(S['val_preds'], inp['val_ids']))
        files.append(C.VAL_PRED_NPZ)
    if S['test_preds']:
        np.savez(os.path.join(out_dir, C.TEST_PRED_NPZ), **PR.pack_predictions(S['test_preds'], inp['test_ids']))
        files.append(C.TEST_PRED_NPZ)
    return files


def load_heads(path):
    '''probe_heads.npz -> {run_key: (W, b) trung bình}.'''
    z = np.load(path)
    return {k[:-len('__avg__W')]: (z[k], z[k[:-1] + 'b']) for k in z.files if k.endswith('__avg__W')}


def restore_runs(S, run_dir):
    '''Lệnh CLI `predict`: nạp lại lượt fit + val đã ghi (khoá 2B phải trùng khoá của phiên) để trích test ở tiến trình khác.'''
    with open(os.path.join(run_dir, C.PROBE_LOCK_JSON), encoding='utf-8') as f:
        lk = json.load(f)
    with open(os.path.join(run_dir, C.PROBE_MANIFEST_JSON), encoding='utf-8') as f:
        man = json.load(f)
    if lk.get('lock_sha256') != S['probe_lock']['lock_sha256'] or man.get('probe_lock_sha256') != S['probe_lock']['lock_sha256']:
        raise P2.LockError(f"{run_dir}: khoa 2B {str(lk.get('lock_sha256'))[:12]} != khoa cua phien {S['probe_lock']['lock_sha256'][:12]} -> DUNG")
    if man.get('encoder') != S['encoder']:
        raise P2.LockError(f"{run_dir}: luot cua encoder {man.get('encoder')!r} != {S['encoder']!r} -> DUNG")
    z = np.load(os.path.join(run_dir, C.HEADS_NPZ))
    for rk, m in man['runs'].items():
        eh = [(z[f'{rk}__ep{e:02d}__W'], z[f'{rk}__ep{e:02d}__b']) for e in range(1, len(m['epochs']) + 1)]
        avg = (z[f'{rk}__avg__W'], z[f'{rk}__avg__b']) if f'{rk}__avg__W' in z.files else None
        S['runs'][rk] = dict(recipe=m['recipe'], seed=int(m['seed']), run_key=rk, init_sha256=m['init_sha256'], order_sha256=m['order_sha256'],
                             finite=m['finite'], epochs=m['epochs'], epoch_heads=eh, avg_head=avg, avg_epochs=m.get('avg_epochs'), final=m['final'])
    S['val_final'] = pd.read_csv(os.path.join(run_dir, C.VAL_FINAL_CSV))
    S['stable'] = bool(man.get('stable_before_test'))
    S['feature_stats'] = dict(man.get('feature_stats') or {})
    S['smoke'] = man.get('smoke')
    S['timing'].update({k: v for k, v in (man.get('timing') or {}).items() if k != 'open_s'})
    vp = os.path.join(run_dir, C.VAL_PRED_NPZ)
    if os.path.exists(vp):
        with np.load(vp) as zz:
            S['val_preds'] = PR.unpack_predictions({k: zz[k] for k in zz.files}, S['inp']['val_ids'])
    return S
