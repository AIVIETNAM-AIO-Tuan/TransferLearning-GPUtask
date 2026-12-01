# -*- coding: utf-8 -*-
"""Lượt chấm Bước 2B từ thư mục các lượt encoder (CPU, không torch) — dùng chung cho CLI `evaluate` và notebook `89r6b_danh_gia`:
    khoá 2A hợp lệ -> mọi lượt cùng khoá 2B + cùng vân tay / khoá test / khởi tạo / thứ tự lô -> hộp test hội chẩn (mở lần đầu ở đây) ->
    AP50 / AP75 / recall / recall theo cỡ, bootstrap ghép cặp, đối chứng hoán đổi -> 5 tệp bàn giao + manifest. Không ghi mã ảnh."""
import json
import os

import numpy as np
import pandas as pd

from .. import __version__
from ..data import vindr as V
from . import audit as AUD
from . import config as C
from . import data as D
from . import detection as DET
from . import evaluate as EV
from . import protocol2b as P2
from . import targets as T


def load_run_dir(run_dir):
    '''Thư mục một lượt encoder -> dict(lock, manifest, val_final, preds_arrays). Thiếu tệp -> dừng.'''
    need = (C.PROBE_LOCK_JSON, C.PROBE_MANIFEST_JSON, C.VAL_FINAL_CSV, C.TEST_PRED_NPZ)
    miss = [f for f in need if not os.path.exists(os.path.join(run_dir, f))]
    if miss:
        raise P2.LockError(f'{os.path.basename(run_dir)}: thieu {miss} -> DUNG')
    with open(os.path.join(run_dir, C.PROBE_LOCK_JSON), encoding='utf-8') as f:
        lock = json.load(f)
    with open(os.path.join(run_dir, C.PROBE_MANIFEST_JSON), encoding='utf-8') as f:
        man = json.load(f)
    z = np.load(os.path.join(run_dir, C.TEST_PRED_NPZ))
    return dict(lock=lock, manifest=man, val_final=pd.read_csv(os.path.join(run_dir, C.VAL_FINAL_CSV)), preds_arrays={k: z[k] for k in z.files})


def evaluate_runs(cfg, parent_lock, run_dirs, out_dir, n_boot=C.N_BOOT, n_perm=C.SWAP_N_PERM, check_pinned=True, log=print):
    '''cfg: chỉ mục kcb (train p1..3 + nhãn + test) + `annotations_test_csv` + `image_labels_test_csv`; run_dirs = {encoder: thư mục}.'''
    parent_sha = P2.verify_parent_lock(parent_lock)
    runs = {e: load_run_dir(run_dirs[e]) for e in C.PROBE_ENCODERS if e in run_dirs}
    locks = {e: r['lock'] for e, r in runs.items()}
    if len({l.get('lock_sha256') for l in locks.values()}) != 1:
        raise P2.LockError(f'cac luot dung khoa 2B KHAC nhau: { {e: str(l.get("lock_sha256"))[:12] for e, l in locks.items()} } -> DUNG')
    lock = next(iter(locks.values()))
    P2.verify_probe_lock(lock, parent_lock)
    info = P2.verify_runs({e: r['manifest'] for e, r in runs.items()}, lock)

    cfg_idx = {k: v for k, v in cfg.items() if k not in ('annotations_test_csv', 'image_labels_test_csv')}
    idx = D.load_index_and_splits(cfg_idx)
    if AUD.canonical_sha256(idx['fingerprints']) != AUD.canonical_sha256(lock['split_fingerprints']):
        raise P2.LockError('van tay tach cua chi muc dang doc KHAC khoa -> DUNG')
    test_ids = idx['test_ids']
    if V.md5_keys(test_ids) != info['test_md5_khoa']:
        raise P2.LockError('thu tu / tap khoa test KHAC khoa test cua cac luot du doan -> DUNG')
    test_size = T.load_test_sizes(cfg['test_chi_muc'], test_ids)
    gt, gt_stats = EV.load_test_gt(cfg['annotations_test_csv'], cfg['image_labels_test_csv'], test_ids, test_size, check_pinned=check_pinned)
    log(f"hop test hoi chan Nodule/Mass: {gt_stats['n_boxes']} hop / {gt_stats['n_pos_images']} phim (moc {gt_stats['historical_boxes']} / "
        f"{gt_stats['historical_pos_images']}); theo co {gt_stats['size_buckets']}")
    preds_by_enc = {}
    for e, r in runs.items():
        preds_by_enc[e] = DET.unpack_predictions(r['preds_arrays'], test_ids)
        if set(preds_by_enc[e]) != set(r['manifest']['runs']):
            raise P2.LockError(f'{e}: tep du doan co luot {sorted(preds_by_enc[e])} != manifest {sorted(r["manifest"]["runs"])} -> DUNG')
    fit_sizes = [idx['size_map'][k] for k in idx['fit_ids']]
    res = EV.run_evaluation(test_ids, test_size, gt, gt_stats, fit_sizes, preds_by_enc, {e: r['val_final'] for e, r in runs.items()},
                            n_boot=n_boot, n_perm=n_perm, log=log)
    res['paired'].update(probe_lock_sha256=lock['lock_sha256'], parent_lock_sha256=parent_sha, runs_verified=info)
    os.makedirs(out_dir, exist_ok=True)
    ids_all = idx['train_all_ids'] + test_ids
    sample = set(ids_all[:300]) | set(test_ids)
    man = dict(schema_version=C.SCHEMA_VERSION_2B, package_version=__version__, code_sha256=AUD.r6_code_sha256(), run_tag=C.RUN_TAG_EVAL,
               probe_lock_sha256=lock['lock_sha256'], parent_lock_sha256=parent_sha, runs_verified=info, test_ground_truth=gt_stats,
               run_manifest_code_sha256={e: r['manifest'].get('code_sha256') for e, r in runs.items()}, n_boot=n_boot, n_perm=n_perm,
               seconds=res['meta']['seconds'])
    files = []
    for name, obj in ((C.PAIRED_DELTA_JSON, res['paired']), (C.EVAL_MANIFEST_JSON, man)):
        txt = json.dumps(AUD._jsonable(obj))
        assert not any(k in txt for k in sample), f'{name} chua ma anh VinDr -> VI PHAM LUAT PHYSIONET, DUNG'
        AUD.write_atomic_json(os.path.join(out_dir, name), obj)
        files.append(name)
    for name, df in ((C.DETECTION_CSV, res['detection']), (C.SIZE_RECALL_CSV, res['size_recall']), (C.SWAP_CSV, res['swap'])):
        txt = df.to_csv(index=False)
        assert not any(k in txt for k in sample), f'{name} chua ma anh VinDr -> VI PHAM LUAT PHYSIONET, DUNG'
        AUD.write_atomic_csv(os.path.join(out_dir, name), df)
        files.append(name)
    res['files'] = files
    return res


def summary_lines(res):
    '''Dòng in gọn (3 chữ số thập phân) cho notebook / CLI.'''
    p = res['paired']
    out = []
    for blk, title in ((p['primary'], 'HIEU CHINH (dong thuan)'), (p['sensitivity_per_reader'], 'do nhay (tung bac si)')):
        ps = ', '.join(f"s{s} {v['point']:+.3f} [{v['ci95'][0]:+.3f}; {v['ci95'][1]:+.3f}]" for s, v in blk['per_seed'].items())
        out.append(f"{title}: {blk['direction']} = {blk['point']:+.3f} [{blk['ci95'][0]:+.3f}; {blk['ci95'][1]:+.3f}] (TB 3 seed head; SD theo seed "
                   f"{blk['sd_over_seeds']:.4f}) | tung seed: {ps}")
    det = res['detection']
    for _, r in det[det['head_seed'] == 'TB 3 seed (42/43/44)'].iterrows():
        out.append(f"  {r['encoder']:>15} {r['recipe']:>10}: AP50 {r['ap50']:.3f} [{r['ap50_ci_lo']:.3f}; {r['ap50_ci_hi']:.3f}] | AP75 {r['ap75']:.3f} | "
                   f"R@1FP {r['recall_at_1fp']:.3f} | hoan doi TB {r['ap50_swap_mean']:.3f} (P97,5 {r['ap50_swap_p97_5']:.3f}, p {r['swap_p_value']:.3f}) | "
                   f"val AP50 bat / tat ignore {r['val_ap50_ignore_on']:.3f} / {r['val_ap50_ignore_off']:.3f}")
    return out
