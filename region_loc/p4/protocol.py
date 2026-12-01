# -*- coding: utf-8 -*-
"""Giao thức khoá `protocol.lock.json`, lưu cache nguyên tử theo hash, xuất bảng CSV / JSON / Parquet và hai bước `calibrate` / `evaluate`."""
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from .. import __version__
from .. import config as C0
from .. import images as IM
from .. import model as M90
from .. import tables as T
from . import config as C
from . import data as D
from . import metrics as PMET
from . import model as PM
from . import priors as PR


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    return obj


def canonical_json_bytes(obj):
    return json.dumps(_jsonable(obj), sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('utf-8')


def canonical_sha256(obj):
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def package_code_sha256():
    '''SHA-256 chuẩn hoá LF trên toàn bộ mã nguồn gói `region_loc` (gồm cả `region_loc/p4`). Đổi 1 ký tự mã -> đổi hash.'''
    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    h = hashlib.sha256()
    entries = []
    for root, dirs, files in os.walk(pkg_dir):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__')
        for f in sorted(files):
            if f.endswith('.py'):
                full = os.path.join(root, f)
                rel = os.path.relpath(full, pkg_dir).replace(os.sep, '/')
                data = open(full, 'rb').read().replace(b'\r\n', b'\n')
                entries.append((rel, hashlib.sha256(data).hexdigest()))
    for rel, digest in sorted(entries):
        h.update(f'{rel}:{digest}\n'.encode('utf-8'))
    return h.hexdigest()


def write_atomic_bytes(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'wb') as f:
        f.write(payload)
    os.replace(tmp, path)


def write_atomic_json(path, obj):
    txt = json.dumps(_jsonable(obj), indent=2, sort_keys=True, ensure_ascii=False) + '\n'
    write_atomic_bytes(path, txt.encode('utf-8'))


def write_atomic_csv(path, df):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f'{path}.tmp.{os.getpid()}'
    df.to_csv(tmp, index=False, encoding='utf-8', lineterminator='\n')
    os.replace(tmp, path)


def write_atomic_parquet(path, df):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f'{path}.tmp.{os.getpid()}.parquet'
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def write_atomic_npz(path, **arrays):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f'{path}.tmp.{os.getpid()}.npz'
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def load_or_predict_common_rois(ids, image_dir, loc_fn, mean, std, cache_dir, cache_meta, batch_size=C.BATCH, device='cpu'):
    '''Dự đoán ROI 36 vùng bằng Loc (ArrE s42 ep5) MỘT lần cho mỗi ảnh duy nhất; tái dùng cache khi cùng hash.'''
    import torch
    uniq = sorted({str(d) for d in ids})
    sig = canonical_sha256(dict(kind='common_roi_v1', **cache_meta))
    cpath = os.path.join(cache_dir, f'roi_common_{sig[:16]}.npz') if cache_dir else None
    cached = {}
    if cpath and os.path.exists(cpath):
        with np.load(cpath, allow_pickle=False) as z:
            if str(z['sig'].item()) == sig:
                c_ids = [str(x) for x in z['dicom_ids'].tolist()]
                c_box = np.asarray(z['boxes'], dtype='float32')
                assert c_box.shape == (len(c_ids), C.N_REGIONS, 4) and bool(np.isfinite(c_box).all()), 'cache ROI hong -> DUNG'
                cached = {d: c_box[i] for i, d in enumerate(c_ids)}
    need = [d for d in uniq if d not in cached]
    n_from_cache = len(uniq) - len(need)
    if need:
        loc = loc_fn()
        for i in range(0, len(need), int(batch_size)):
            chunk = need[i:i + int(batch_size)]
            xb = IM.load_batch(image_dir, chunk, mean, std).to(device)
            with torch.no_grad():
                out = loc(xb)
            bx = out['box'].float().cpu().numpy()
            assert bx.shape == (len(chunk), C.N_REGIONS, 4) and bool(np.isfinite(bx).all()), 'Loc ROI tra NaN/sai hinh -> DUNG'
            for j, d in enumerate(chunk):
                cached[d] = bx[j]
        if cpath:
            all_ids = sorted(cached.keys())
            write_atomic_npz(
                cpath,
                sig=np.array(sig),
                dicom_ids=np.array(all_ids, dtype='<U64'),
                boxes=np.stack([cached[d] for d in all_ids], axis=0).astype('float32'),
            )
    return {d: cached[d] for d in uniq}, dict(sig=sig, n_requested=len(uniq), n_cached=n_from_cache, n_computed=len(need))


def load_or_predict_tc_branch(branch, ids, neo_map, image_dir, adapter_fn, mean, std, cache_dir, cache_meta,
                              batch_size=C.BATCH, device='cpu'):
    '''Chạy forward suy luận cho một nhánh (T hoặc C) trên các ảnh duy nhất; kiểm nghiêm ngặt tensor và lưu cache nguyên tử theo hash.'''
    import torch
    assert branch in C.BRANCHES, branch
    uniq = sorted({str(d) for d in ids})
    sig = canonical_sha256(dict(kind='tc_branch_v1', branch=branch, **cache_meta))
    cpath = os.path.join(cache_dir, f'tc_{branch}_{sig[:16]}.npz') if cache_dir else None
    cached = {}
    if cpath and os.path.exists(cpath):
        with np.load(cpath, allow_pickle=False) as z:
            if str(z['sig'].item()) == sig:
                c_ids = [str(x) for x in z['dicom_ids'].tolist()]
                c_neos = np.asarray(z['neos'], dtype='float32')
                c_att = np.asarray(z['att_tt'], dtype='float32')
                c_hop = np.asarray(z['hop_tt'], dtype='float32')
                c_prb = np.asarray(z['probs'], dtype='float32')
                PM.validate_tc_outputs(c_att, c_hop, c_prb, n_tokens=len(C.TOKENS_91), grid=C.GRID, n_labels=C.N_LABELS)
                for i, d in enumerate(c_ids):
                    cached[d] = dict(neo=float(c_neos[i]), att_tt=c_att[i], hop_tt=c_hop[i], probs=c_prb[i])
    need = []
    for d in uniq:
        want_neo = float(neo_map.get(d, 1.0))
        if d not in cached or abs(cached[d]['neo'] - want_neo) > 1e-6:
            need.append(d)
    n_from_cache = len(uniq) - len(need)
    if need:
        adapter = adapter_fn()
        for i in range(0, len(need), int(batch_size)):
            chunk = need[i:i + int(batch_size)]
            neos = np.array([float(neo_map.get(d, 1.0)) for d in chunk], dtype='float32')
            xb = IM.load_batch(image_dir, chunk, mean, std).to(device)
            with torch.no_grad():
                out = adapter(xb, neos)
            att = out['att_tt'].numpy().astype('float32')
            hop = out['hop_tt'].numpy().astype('float32')
            prb = out['probs'].numpy().astype('float32')
            for j, d in enumerate(chunk):
                cached[d] = dict(neo=float(neos[j]), att_tt=att[j], hop_tt=hop[j], probs=prb[j])
        if cpath:
            all_ids = sorted(cached.keys())
            write_atomic_npz(
                cpath,
                sig=np.array(sig),
                dicom_ids=np.array(all_ids, dtype='<U64'),
                neos=np.array([cached[d]['neo'] for d in all_ids], dtype='float32'),
                att_tt=np.stack([cached[d]['att_tt'] for d in all_ids], axis=0).astype('float32'),
                hop_tt=np.stack([cached[d]['hop_tt'] for d in all_ids], axis=0).astype('float32'),
                probs=np.stack([cached[d]['probs'] for d in all_ids], axis=0).astype('float32'),
            )
    return {d: cached[d] for d in uniq}, dict(sig=sig, n_requested=len(uniq), n_cached=n_from_cache, n_computed=len(need))


def make_lock(config_obj, code_sha, checkpoints_meta, cohorts_meta, priors_cal_meta, calibration_summary):
    '''Tạo bản ghi `protocol.lock.json` có mã băm chuẩn hoá trên mọi trường; đổi bất kỳ trường nào làm đổi `lock_sha256`.'''
    payload = dict(
        schema_version=C.SCHEMA_VERSION,
        package_version=__version__,
        code_sha256=str(code_sha),
        config_sha256=canonical_sha256(config_obj),
        findings=list(C.FINDINGS),
        tokens_91=list(C.TOKENS_91),
        roi_map={k: list(v) for k, v in C.ROI_MAP.items()},
        raster=dict(
            image_size=C.SIZE,
            letterbox=C.LETTERBOX,
            grid=C.GRID,
            patch_px=C.PATCH,
            roi_hist_bins=C.ROI_HIST_BINS,
            lesion_box_rule='cell_center_with_per_axis_small_box_fallback_union',
            roi_box_rule='cell_center_intersected_with_valid_letterbox_frame_no_fallback',
            coord_order='row_y_col_x',
        ),
        checkpoints=checkpoints_meta,
        cohorts=cohorts_meta,
        priors_spec=dict(
            whole_image='equal_weight_mean_of_union_lesion_masks_per_finding_on_37x37',
            within_roi='relative_uv_16x16_histogram_in_common_loc_bbox_on_train_rois_with_pos_and_neg_empty_bin_gets_roi_base_rate_missing_group_gets_constant_0.5',
            calibration_prior_fit='mscxr_train_excluding_all_91_held_out_subjects',
            evaluation_prior_fit='all_mscxr_train_units',
            calibration_prior_meta=priors_cal_meta,
        ),
        bootstrap=dict(
            n_boot=C.N_BOOT,
            seed=C.BOOT_SEED,
            cluster='subject_id',
            paired_on='(dicom_id, finding)',
        ),
        metrics_spec=dict(
            whole_image_hit='fraction_of_tied_max_cells_in_union_lesion_mask',
            whole_image_energy='sum_of_map_in_mask_over_total_sum',
            box_iou='continuous_iou_with_enclosing_bbox_split_single_vs_multi_plus_max_single_box_iou',
            within_roi_rank='midrank_auroc_pos_vs_neg_patches_inside_common_roi_equal_mean_over_valid_rois_of_unit',
            coverage='count_L_inter_union_R_over_count_L',
        ),
        reading_rules=dict(
            p4_primary_L1='hit(T) - hit(prior_whole): CI95_lower > 0 on val+test AND val_diff > 0 AND test_diff > 0',
            p4_primary_L2='hit(T) - hit(C): CI95_lower > 0 on val+test',
            within_roi_R1='rank(T) - rank(C): CI95_lower > 0 on val+test eligible units',
            within_roi_R2='rank(T) - rank(prior_roi): CI95_lower > 0 on val+test eligible units',
            within_roi_joint='both R1 and R2 CI95_lower > 0 on the exact same eligible unit set',
        ),
        calibration_summary=calibration_summary,
    )
    payload['lock_sha256'] = canonical_sha256(payload)
    return payload


def verify_lock(lock, expected_code_sha=None, expected_ckpts=None, expected_targets91_sha=None, expected_config_sha=None):
    '''Xác thực toàn vẹn `protocol.lock.json`. Sửa bất kỳ trường nào trong tệp hoặc lệch code/checkpoint/cohort -> AssertionError.'''
    assert isinstance(lock, dict) and 'lock_sha256' in lock, 'protocol.lock.json thieu lock_sha256 -> DUNG'
    got_sha = str(lock['lock_sha256'])
    body = {k: v for k, v in lock.items() if k != 'lock_sha256'}
    recomputed = canonical_sha256(body)
    assert got_sha == recomputed, (
        f'protocol.lock.json bi doi noi dung: lock_sha256 {got_sha[:12]} != tinh lai {recomputed[:12]} -> DUNG')
    assert lock.get('schema_version') == C.SCHEMA_VERSION, f"schema_version {lock.get('schema_version')!r} != {C.SCHEMA_VERSION!r} -> DUNG"
    assert lock.get('findings') == list(C.FINDINGS) and lock.get('tokens_91') == list(C.TOKENS_91), 'findings / tokens_91 trong lock lech -> DUNG'
    assert lock.get('roi_map') == {k: list(v) for k, v in C.ROI_MAP.items()}, 'roi_map trong lock lech -> DUNG'
    if expected_code_sha is not None:
        assert lock.get('code_sha256') == str(expected_code_sha), (
            f"code_sha256 trong lock ({str(lock.get('code_sha256'))[:12]}) KHAC ma hien tai ({str(expected_code_sha)[:12]}) -> DUNG")
    if expected_config_sha is not None:
        assert lock.get('config_sha256') == str(expected_config_sha), 'config_sha256 khac lock -> DUNG'
    if expected_targets91_sha is not None:
        assert (lock.get('cohorts') or {}).get('targets_91_sha256') == str(expected_targets91_sha), 'targets_91_sha256 khac lock -> DUNG'
    if expected_ckpts is not None:
        lck = lock.get('checkpoints') or {}
        for k, meta in expected_ckpts.items():
            assert k in lck and lck[k].get('md5') == meta.get('md5') and lck[k].get('run') == meta.get('run') and lck[k].get('ep') == meta.get('ep'), (
                f'checkpoint {k} hien tai ({meta}) KHAC lock ({lck.get(k)}) -> DUNG')
    return True


def _ci_pair(s, key='ci_pooled'):
    ci = s.get(key)
    if ci is None:
        return (float('nan'), float('nan'))
    return (float(ci[0]), float(ci[1]))


def build_whole_image_df(split_results, ckpt_labels):
    '''Bảng `p4_whole_image.csv`: ghi rõ checkpoint và đầu ra được đo cho từng hàng (cả overall lẫn từng dấu hiệu).'''
    rows = []
    specs = [
        ('model', 'T', ckpt_labels['T'], 'lesion_token_attn_and_box_layer11', 'hit_T', 'energy_T', 'T'),
        ('model', 'C', ckpt_labels['C'], 'lesion_token_attn_and_box_layer11', 'hit_C', 'energy_C', 'C'),
        ('baseline', 'prior_whole', ckpt_labels['prior_whole'], 'train_union_freq_map_37x37', 'hit_prior_whole', 'energy_prior_whole', None),
        ('chance', 'area_L', 'none (mask area)', 'union_lesion_mask_fraction_37x37', 'area', None, None),
        ('paired_diff', 'T - prior_whole', f"{ckpt_labels['T']} minus {ckpt_labels['prior_whole']}", 'paired_unit_diff_hit_and_energy',
         'hit_T_minus_prior_whole', 'energy_T_minus_prior_whole', None),
        ('paired_diff', 'T - C', f"{ckpt_labels['T']} minus {ckpt_labels['C']}", 'paired_unit_diff_hit_energy_iou',
         'hit_T_minus_C', 'energy_T_minus_C', 'T_minus_C'),
        ('paired_diff', 'C - prior_whole', f"{ckpt_labels['C']} minus {ckpt_labels['prior_whole']}", 'paired_unit_diff_hit',
         'hit_C_minus_prior_whole', None, None),
    ]
    for split_name, res in split_results.items():
        w = res['whole_image']
        bi = res['box_iou']
        for rtype, name, ck_lbl, out_lbl, hkey, ekey, ikey in specs:
            sh = w[hkey]
            se = w[ekey] if ekey else None
            h_lo, h_hi = _ci_pair(sh)
            e_lo, e_hi = _ci_pair(se) if se else (float('nan'), float('nan'))
            hm_lo, hm_hi = _ci_pair(sh, 'ci_macro')
            iou_all = iou_lo = iou_hi = iou_s = iou_m = iou_mx = float('nan')
            n_s = n_m = 0
            if ikey in ('T', 'C'):
                sa = bi[f'enclosing_all_{ikey}']
                ss = bi[f'enclosing_single_{ikey}']
                sm = bi[f'enclosing_multi_{ikey}']
                smx = bi[f'max_box_all_{ikey}']
                iou_all = float(sa['pooled'])
                iou_lo, iou_hi = _ci_pair(sa)
                iou_s, n_s = float(ss['pooled']), int(ss['n'])
                iou_m, n_m = float(sm['pooled']), int(sm['n'])
                iou_mx = float(smx['pooled'])
            elif ikey == 'T_minus_C':
                sa = bi['enclosing_all_T_minus_C']
                smx = bi['max_box_all_T_minus_C']
                iou_all = float(sa['pooled'])
                iou_lo, iou_hi = _ci_pair(sa)
                iou_mx = float(smx['pooled'])
            rows.append(dict(
                split=split_name, scope='overall', row_type=rtype, name=name,
                checkpoint=ck_lbl, map_output=out_lbl,
                n_patients=int(sh['n_patients']), n_units=int(sh['n']), n_boot_used=int(sh['n_boot_used']),
                hit_pooled=float(sh['pooled']), hit_ci95_lo=h_lo, hit_ci95_hi=h_hi,
                hit_macro=float(sh['macro']), hit_macro_ci95_lo=hm_lo, hit_macro_ci95_hi=hm_hi,
                energy_pooled=(float(se['pooled']) if se else float('nan')), energy_ci95_lo=e_lo, energy_ci95_hi=e_hi,
                iou_enclosing_all=iou_all, iou_ci95_lo=iou_lo, iou_ci95_hi=iou_hi,
                iou_single_box=iou_s, n_single_box=n_s, iou_multi_box=iou_m, n_multi_box=n_m,
                iou_max_single_box=iou_mx,
            ))
            for f in C.FINDINGS:
                if f in sh['per_key']:
                    hv, hn = sh['per_key'][f]
                    ev = se['per_key'][f][0] if (se and f in se['per_key']) else float('nan')
                    iv = bi[f'enclosing_all_{ikey}']['per_key'][f][0] if (ikey in ('T', 'C') and f in bi[f'enclosing_all_{ikey}']['per_key']) else (
                        bi['enclosing_all_T_minus_C']['per_key'][f][0] if (ikey == 'T_minus_C' and f in bi['enclosing_all_T_minus_C']['per_key']) else float('nan'))
                    imxv = bi[f'max_box_all_{ikey}']['per_key'][f][0] if (ikey in ('T', 'C') and f in bi[f'max_box_all_{ikey}']['per_key']) else float('nan')
                    rows.append(dict(
                        split=split_name, scope=f, row_type=rtype, name=name,
                        checkpoint=ck_lbl, map_output=out_lbl,
                        n_patients=res['coverage']['per_finding'][f]['n_patients'], n_units=int(hn), n_boot_used=int(sh['n_boot_used']),
                        hit_pooled=float(hv), hit_ci95_lo=float('nan'), hit_ci95_hi=float('nan'),
                        hit_macro=float('nan'), hit_macro_ci95_lo=float('nan'), hit_macro_ci95_hi=float('nan'),
                        energy_pooled=float(ev), energy_ci95_lo=float('nan'), energy_ci95_hi=float('nan'),
                        iou_enclosing_all=float(iv), iou_ci95_lo=float('nan'), iou_ci95_hi=float('nan'),
                        iou_single_box=float('nan'), n_single_box=0, iou_multi_box=float('nan'), n_multi_box=0,
                        iou_max_single_box=float(imxv),
                    ))
    return pd.DataFrame(rows)


def build_within_roi_df(split_results, ckpt_labels):
    '''Bảng `p4_within_roi.csv`: AUROC patch trong ROI giải phẫu chung (Loc ArrE ep5) kèm mẫu số và các dấu hiệu NA nếu có.'''
    rows = []
    specs = [
        ('model', 'T', ckpt_labels['T'], 'lesion_token_attn_layer11_in_common_loc_roi', 'rank_T'),
        ('model', 'C', ckpt_labels['C'], 'lesion_token_attn_layer11_in_common_loc_roi', 'rank_C'),
        ('baseline', 'prior_roi', ckpt_labels['prior_roi'], 'train_rel_uv_hist_16x16_in_common_loc_roi', 'rank_prior_roi'),
        ('baseline', 'prior_whole_in_roi', ckpt_labels['prior_whole'], 'train_union_freq_map_37x37_in_common_loc_roi', 'rank_prior_whole'),
        ('paired_diff', 'T - C', f"{ckpt_labels['T']} minus {ckpt_labels['C']}", 'paired_unit_diff_within_roi_auroc', 'rank_T_minus_C'),
        ('paired_diff', 'T - prior_roi', f"{ckpt_labels['T']} minus {ckpt_labels['prior_roi']}", 'paired_unit_diff_within_roi_auroc', 'rank_T_minus_prior_roi'),
        ('paired_diff', 'T - prior_whole_in_roi', f"{ckpt_labels['T']} minus {ckpt_labels['prior_whole']}", 'paired_unit_diff_within_roi_auroc', 'rank_T_minus_prior_whole'),
        ('paired_diff', 'C - prior_roi', f"{ckpt_labels['C']} minus {ckpt_labels['prior_roi']}", 'paired_unit_diff_within_roi_auroc', 'rank_C_minus_prior_roi'),
    ]
    for split_name, res in split_results.items():
        wr = res['within_roi']
        cov = res['coverage']
        for rtype, name, ck_lbl, out_lbl, rkey in specs:
            sr = wr[rkey]
            r_lo, r_hi = _ci_pair(sr)
            rm_lo, rm_hi = _ci_pair(sr, 'ci_macro')
            rows.append(dict(
                split=split_name, scope='overall', row_type=rtype, name=name,
                checkpoint=ck_lbl, roi_source=ckpt_labels['roi'], map_output=out_lbl,
                n_patients=int(sr['n_patients']), n_units_total=int(cov['overall']['n_units']),
                n_units_ranked=int(sr['n']), n_units_na=int(sr['n_nan']), n_boot_used=int(sr['n_boot_used']),
                rank_pooled=float(sr['pooled']), rank_ci95_lo=r_lo, rank_ci95_hi=r_hi,
                rank_macro=float(sr['macro']), rank_macro_ci95_lo=rm_lo, rank_macro_ci95_hi=rm_hi,
                status=('OK' if int(sr['n']) > 0 else 'NA_ALL_UNITS'),
            ))
            for f in C.FINDINGS:
                cf = cov['per_finding'][f]
                if f in sr['per_key']:
                    rv, rn = sr['per_key'][f]
                    st = 'OK'
                else:
                    rv, rn = float('nan'), 0
                    st = 'NA_NO_ELIGIBLE_ROI'
                rows.append(dict(
                    split=split_name, scope=f, row_type=rtype, name=name,
                    checkpoint=ck_lbl, roi_source=ckpt_labels['roi'], map_output=out_lbl,
                    n_patients=int(cf['n_patients']), n_units_total=int(cf['n_units']),
                    n_units_ranked=int(rn), n_units_na=int(cf['n_units'] - rn), n_boot_used=int(sr['n_boot_used']),
                    rank_pooled=float(rv), rank_ci95_lo=float('nan'), rank_ci95_hi=float('nan'),
                    rank_macro=float('nan'), rank_macro_ci95_lo=float('nan'), rank_macro_ci95_hi=float('nan'),
                    status=st,
                ))
    return pd.DataFrame(rows)


def build_coverage_df(split_results, roi_source_label):
    '''Bảng `p4_coverage.csv`: độ phủ và mẫu số ROI theo từng dấu hiệu và toàn bộ.'''
    rows = []
    for split_name, res in split_results.items():
        cov = res['coverage']
        ov = cov['overall']
        rows.append(dict(
            split=split_name, scope='overall', roi_source=roi_source_label, rois=';'.join(ov['rois']),
            n_units_total=ov['n_units'], n_patients=ov['n_patients'],
            n_units_ranked=ov['n_units_ranked'], n_units_na=ov['n_units_na'],
            mean_coverage=ov['mean_coverage'],
            n_cov_zero=ov['n_cov_zero'], n_cov_partial=ov['n_cov_partial'], n_cov_full=ov['n_cov_full'],
            n_rois_total=ov['n_rois_total'], n_rois_valid=ov['n_rois_valid'],
            n_rois_empty=ov['n_rois_empty'], n_rois_no_pos=ov['n_rois_no_pos'], n_rois_no_neg=ov['n_rois_no_neg'],
        ))
        for f in C.FINDINGS:
            cf = cov['per_finding'][f]
            rows.append(dict(
                split=split_name, scope=f, roi_source=roi_source_label, rois=';'.join(cf['rois']),
                n_units_total=cf['n_units'], n_patients=cf['n_patients'],
                n_units_ranked=cf['n_units_ranked'], n_units_na=cf['n_units_na'],
                mean_coverage=cf['mean_coverage'],
                n_cov_zero=cf['n_cov_zero'], n_cov_partial=cf['n_cov_partial'], n_cov_full=cf['n_cov_full'],
                n_rois_total=cf['n_rois_total'], n_rois_valid=cf['n_rois_valid'],
                n_rois_empty=cf['n_rois_empty'], n_rois_no_pos=cf['n_rois_no_pos'], n_rois_no_neg=cf['n_rois_no_neg'],
            ))
    return pd.DataFrame(rows)


def _load_gold_train_and_check_loc(loc, region_names_path, gold_path, meta_path, order_df):
    names = T.region_names(region_names_path)
    gold = T.attach_split(T.read_gold(gold_path), order_df, 'gold')
    gold_tr = T.keep(gold, ('train',))
    sizes = T.read_sizes(meta_path, sorted(set(gold_tr['dicom_id'])))
    gold_tr_framed, g224 = T.gold_frame(gold_tr, sizes, names)
    og = M90.order_gate(loc.enc.luong.hop_tb.float().cpu().numpy(), gold_tr_framed)
    return names, dict(gold_224_gate=g224, order_gate=og, n_gold_train=int(len(gold_tr_framed)))


def _prepare_runtime(cfg, need_ids, log=print):
    '''Chuẩn bị cohort, kiểm cổng thứ tự vùng Loc (gold train), dự đoán ROI chung và forward T / C trên đúng các ảnh cần.'''
    import torch
    t0 = time.time()
    check_pinned = bool(cfg.get('check_pinned', True))
    device = str(cfg.get('device') or ('cuda' if torch.cuda.is_available() else 'cpu'))
    batch_size = int(cfg.get('batch_size', C.BATCH))
    mean = float(cfg.get('input_mean', 0.5307))
    std = float(cfg.get('input_std', 0.2583))
    code_sha = package_code_sha256()

    cohorts = D.prepare_cohorts(
        mscxr_path=cfg['mscxr_csv'],
        order_path=cfg['order_parquet'],
        targets91_path=cfg['targets91_parquet'],
        manifest91_path=cfg.get('targets91_manifest'),
        view_resolved_path=cfg.get('view_resolved_parquet'),
        meta_path=cfg.get('metadata_csv'),
        check_pinned=check_pinned,
    )
    region_names = T.region_names(cfg['region_list_txt'])

    loc_ckpt = cfg['loc_ckpt']
    loc_cfg = cfg['loc_cfg']
    t_ckpt = cfg['t_ckpt']
    t_cfg = cfg.get('t_cfg')
    c_ckpt = cfg['c_ckpt']
    c_cfg = cfg.get('c_cfg')

    ckpts_meta = dict(
        loc=dict(run=cfg.get('loc_run', 'r78x_J_v3b_dp_ema_v2_skip7_s42'), ep=int(cfg.get('loc_ep', 5)),
                 md5=D.md5_file(loc_ckpt), cfg_md5=D.md5_file(loc_cfg)),
        T=dict(run=cfg.get('t_run', C.BRANCH_RUNS['T']), ep=C.TC_EPOCH,
               md5=D.md5_file(t_ckpt), cfg_md5=(D.md5_file(t_cfg) if t_cfg else None)),
        C=dict(run=cfg.get('c_run', C.BRANCH_RUNS['C']), ep=C.TC_EPOCH,
               md5=D.md5_file(c_ckpt), cfg_md5=(D.md5_file(c_cfg) if c_cfg else None)),
    )

    ids_all = sorted({str(d) for d in need_ids})
    cache_dir = cfg.get('cache_dir')

    loc_holder = {}
    loc_gate_info = {}

    def get_loc():
        if 'm' not in loc_holder:
            loc_fn_override = cfg.get('_loc_builder')
            loc = (loc_fn_override(loc_ckpt, loc_cfg) if loc_fn_override is not None
                   else M90.build(path=loc_ckpt, cfg_path=loc_cfg)).to(device)
            if cfg.get('gold_csv') and cfg.get('metadata_csv'):
                _, gi = _load_gold_train_and_check_loc(
                    loc, cfg['region_list_txt'], cfg['gold_csv'], cfg['metadata_csv'], cohorts['order'])
                loc_gate_info.update(gi)
            loc_holder['m'] = loc
        return loc_holder['m']

    # Luôn kiểm cổng thứ tự vùng trên gold train nếu có tệp gold_csv + metadata_csv (ngay cả khi ROI lấy từ cache)
    if cfg.get('gold_csv') and cfg.get('metadata_csv'):
        get_loc()

    roi_boxes, roi_cache_st = load_or_predict_common_rois(
        ids=ids_all,
        image_dir=cfg['image_dir'],
        loc_fn=get_loc,
        mean=mean,
        std=std,
        cache_dir=cache_dir,
        cache_meta=dict(
            code_sha256=code_sha,
            loc_md5=ckpts_meta['loc']['md5'],
            loc_cfg_md5=ckpts_meta['loc']['cfg_md5'],
            region_names=region_names,
            mean=mean,
            std=std,
        ),
        batch_size=batch_size,
        device=device,
    )
    loc_holder.clear()

    tc_preds = {}
    tc_cache_st = {}
    tc_model_info = {}
    parity_info = {}

    for br, ck_p, cf_p, val_np_key in (
        ('T', t_ckpt, t_cfg, 't_val_pred_npy'),
        ('C', c_ckpt, c_cfg, 'c_val_pred_npy'),
    ):
        ad_holder = {}

        def get_ad(b_=br, cp_=ck_p, cfp_=cf_p):
            if 'm' not in ad_holder:
                tc_override = cfg.get('_tc_builder')
                ad = (tc_override(b_, cp_, cfp_) if tc_override is not None else PM.load_tc_checkpoint(
                    b_, cp_, cfg_path=cfp_, expect_run=ckpts_meta[b_]['run'],
                    expect_md5=ckpts_meta[b_]['md5'], cfg_md5=ckpts_meta[b_]['cfg_md5'],
                )).to(device)
                tc_model_info[b_] = ad.info
                # Nếu có hàm forward tham chiếu 78x được truyền vào, kiểm parity trực tiếp trên một lô ảnh đầu
                ref_fn = (cfg.get('_ref_forward') or {}).get(b_)
                if ref_fn is not None and len(ids_all) > 0:
                    b_ids = ids_all[:min(4, len(ids_all))]
                    xb0 = IM.load_batch(cfg['image_dir'], b_ids, mean, std).to(device)
                    neos0 = np.array([float(cohorts['neo_map'].get(d, 1.0)) for d in b_ids], dtype='float32')
                    parity_info[f'{b_}_batch_ref'] = PM.verify_batch_reference_parity(ad, ref_fn, xb0, neos0)
                ad_holder['m'] = ad
            return ad_holder['m']

        preds, cst = load_or_predict_tc_branch(
            branch=br,
            ids=ids_all,
            neo_map=cohorts['neo_map'],
            image_dir=cfg['image_dir'],
            adapter_fn=get_ad,
            mean=mean,
            std=std,
            cache_dir=cache_dir,
            cache_meta=dict(
                code_sha256=code_sha,
                ckpt_md5=ckpts_meta[br]['md5'],
                cfg_md5=ckpts_meta[br]['cfg_md5'],
                mean=mean,
                std=std,
            ),
            batch_size=batch_size,
            device=device,
        )
        tc_preds[br] = preds
        tc_cache_st[br] = cst
        ad_holder.clear()

        # Đối chiếu xác suất val với p_J_bert_dong_s42_ep4.npy của 78x nếu có tệp lưu và trong ids_all có ảnh val
        val_npy = cfg.get(val_np_key)
        if val_npy and os.path.exists(val_npy):
            ord_df = cohorts['order']
            val_order_ids = ord_df.loc[ord_df['split'] == 'val', 'dicom_id'].astype(str).to_numpy()
            val_pos_map = {d: idx for idx, d in enumerate(val_order_ids)}
            eval_val_ids = [d for d in ids_all if d in val_pos_map]
            if eval_val_ids:
                saved_all = np.load(val_npy).astype('float32')
                assert saved_all.shape == (len(val_order_ids), C.N_LABELS), (saved_all.shape, len(val_order_ids))
                p_eval = np.stack([preds[d]['probs'] for d in eval_val_ids], axis=0)
                p_saved = saved_all[[val_pos_map[d] for d in eval_val_ids]]
                parity_info[f'{br}_val_npy'] = PM.verify_val_pred_parity(p_eval, p_saved, what=br)

    log(f"p4 runtime ({device}): {len(ids_all)} anh duy nhat | ROI cache {roi_cache_st['n_cached']}/{roi_cache_st['n_requested']} | "
        f"T cache {tc_cache_st['T']['n_cached']}/{tc_cache_st['T']['n_requested']} | "
        f"C cache {tc_cache_st['C']['n_cached']}/{tc_cache_st['C']['n_requested']} | {time.time() - t0:.1f}s")

    return dict(
        code_sha=code_sha,
        cohorts=cohorts,
        region_names=region_names,
        ckpts_meta=ckpts_meta,
        loc_gate_info=loc_gate_info,
        roi_boxes=roi_boxes,
        tc_preds=tc_preds,
        cache_stats=dict(roi=roi_cache_st, T=tc_cache_st['T'], C=tc_cache_st['C']),
        tc_model_info=tc_model_info,
        parity_info=parity_info,
    )


def _public_cfg_dict(cfg):
    '''Chỉ giữ cấu hình siêu tham số chuẩn hoá để băm config_sha256 (không phụ thuộc đường dẫn tạm hay callback nội bộ).'''
    return dict(
        check_pinned=bool(cfg.get('check_pinned', True)),
        input_mean=float(cfg.get('input_mean', 0.5307)),
        input_std=float(cfg.get('input_std', 0.2583)),
        n_boot=int(cfg.get('n_boot', C.N_BOOT)),
        boot_seed=int(cfg.get('boot_seed', C.BOOT_SEED)),
        loc_run=cfg.get('loc_run', 'r78x_J_v3b_dp_ema_v2_skip7_s42'),
        loc_ep=int(cfg.get('loc_ep', 5)),
        t_run=cfg.get('t_run', C.BRANCH_RUNS['T']),
        c_run=cfg.get('c_run', C.BRANCH_RUNS['C']),
    )


def run_calibrate(cfg, out_dir, log=print):
    '''Bước 1.4.1 — Định cỡ trên MS-CXR thuộc bệnh nhân train giữ riêng của 91, fit prior trên train ngoài các bệnh nhân đó, ghi `protocol.lock.json`.'''
    os.makedirs(out_dir, exist_ok=True)
    # Tải trước chỉ bảng để biết danh sách ảnh train cần chạy ở bước calibrate (KHÔNG chạm ảnh val/test!)
    cohorts0 = D.prepare_cohorts(
        mscxr_path=cfg['mscxr_csv'],
        order_path=cfg['order_parquet'],
        targets91_path=cfg['targets91_parquet'],
        manifest91_path=cfg.get('targets91_manifest'),
        view_resolved_path=cfg.get('view_resolved_parquet'),
        meta_path=cfg.get('metadata_csv'),
        check_pinned=bool(cfg.get('check_pinned', True)),
    )
    cal_eval_units = cohorts0['units']['cal_eval']
    cal_fit_units = cohorts0['units']['cal_fit']
    train_ids = sorted({u['dicom_id'] for u in cohorts0['units']['train']})
    rt = _prepare_runtime(cfg, need_ids=train_ids, log=log)

    prior_whole = PR.fit_whole_image_prior(cal_fit_units, eval_units=cal_eval_units)
    prior_roi = PR.fit_within_roi_prior(cal_fit_units, rt['roi_boxes'], rt['region_names'], eval_units=cal_eval_units)

    arr_cal, pq_cal, cov_cal = PMET.score_units(
        cal_eval_units, rt['tc_preds'], rt['roi_boxes'], rt['region_names'], prior_whole, prior_roi)
    agg_cal = PMET.aggregate_split(
        arr_cal, cov_cal, n_boot=int(cfg.get('n_boot', C.N_BOOT)), seed=int(cfg.get('boot_seed', C.BOOT_SEED)))

    cohorts_meta = dict(
        mscxr_counts=rt['cohorts']['mscxr_counts'],
        mscxr_unit_counts={k: rt['cohorts']['unit_stats'][k] for k in ('train', 'val', 'test', 'val_test', 'cal_eval', 'cal_fit')},
        targets_91_sha256=rt['cohorts']['targets_91']['sha256'],
        targets_91_stats=rt['cohorts']['targets_91'],
        view_audit=rt['cohorts']['view_audit'],
    )
    priors_cal_meta = dict(
        whole_image=prior_whole['meta'],
        within_roi=prior_roi['meta'],
    )
    cal_diag = dict(
        n_cal_units=int(cov_cal['overall']['n_units']),
        n_cal_patients=int(cov_cal['overall']['n_patients']),
        n_cal_ranked=int(cov_cal['overall']['n_units_ranked']),
        mean_coverage=cov_cal['overall']['mean_coverage'],
        hit_T=agg_cal['whole_image']['hit_T']['pooled'],
        hit_C=agg_cal['whole_image']['hit_C']['pooled'],
        hit_prior_whole=agg_cal['whole_image']['hit_prior_whole']['pooled'],
        hit_T_minus_prior_ci95=agg_cal['whole_image']['hit_T_minus_prior_whole']['ci_pooled'],
        hit_T_minus_C_ci95=agg_cal['whole_image']['hit_T_minus_C']['ci_pooled'],
        rank_T=agg_cal['within_roi']['rank_T']['pooled'],
        rank_C=agg_cal['within_roi']['rank_C']['pooled'],
        rank_prior_roi=agg_cal['within_roi']['rank_prior_roi']['pooled'],
        rank_T_minus_C_ci95=agg_cal['within_roi']['rank_T_minus_C']['ci_pooled'],
        rank_T_minus_prior_roi_ci95=agg_cal['within_roi']['rank_T_minus_prior_roi']['ci_pooled'],
        loc_gates=rt['loc_gate_info'],
        parity=rt['parity_info'],
    )
    pub_cfg = _public_cfg_dict(cfg)
    lock = make_lock(pub_cfg, rt['code_sha'], rt['ckpts_meta'], cohorts_meta, priors_cal_meta, cal_diag)
    lock_path = os.path.join(out_dir, C.LOCK_FILE)
    write_atomic_json(lock_path, lock)
    write_atomic_json(os.path.join(out_dir, 'p4_calibration_held_out.json'), dict(
        lock_sha256=lock['lock_sha256'], split='cal_held_out', results=agg_cal,
    ))
    if cfg.get('private_dir'):
        write_atomic_parquet(os.path.join(cfg['private_dir'], 'p4_cal_units.parquet'), pd.DataFrame(pq_cal))
    log(f"calibrate XONG: {cal_diag['n_cal_units']} don vi giu rieng ({cal_diag['n_cal_patients']} benh nhan), "
        f"co hang ROI {cal_diag['n_cal_ranked']}, coverage TB {cal_diag['mean_coverage']:.3f} | "
        f"lock_sha256={lock['lock_sha256'][:12]} -> {lock_path}")
    return dict(lock=lock, lock_path=lock_path, cal_results=agg_cal)


def run_evaluate(cfg, lock_path, out_dir, log=print):
    '''Bước 1.4.2 — Kiểm tra nghiêm ngặt `protocol.lock.json`, fit prior trên toàn bộ MS-CXR train, chấm `val`, `test`, `val+test` và xuất 5 tệp bàn giao + parquet riêng.'''
    os.makedirs(out_dir, exist_ok=True)
    lock = json.load(open(lock_path, encoding='utf-8'))
    pub_cfg = _public_cfg_dict(cfg)
    verify_lock(lock, expected_code_sha=package_code_sha256(), expected_config_sha=canonical_sha256(pub_cfg))

    cohorts0 = D.prepare_cohorts(
        mscxr_path=cfg['mscxr_csv'],
        order_path=cfg['order_parquet'],
        targets91_path=cfg['targets91_parquet'],
        manifest91_path=cfg.get('targets91_manifest'),
        view_resolved_path=cfg.get('view_resolved_parquet'),
        meta_path=cfg.get('metadata_csv'),
        check_pinned=bool(cfg.get('check_pinned', True)),
    )
    # Cần ROI trên train để fit prior_roi, và cần ROI + T/C trên val + test để chấm
    all_ms_ids = sorted({u['dicom_id'] for k in ('train', 'val', 'test') for u in cohorts0['units'][k]})
    rt = _prepare_runtime(cfg, need_ids=all_ms_ids, log=log)
    verify_lock(
        lock,
        expected_code_sha=rt['code_sha'],
        expected_ckpts=rt['ckpts_meta'],
        expected_targets91_sha=rt['cohorts']['targets_91']['sha256'],
        expected_config_sha=canonical_sha256(pub_cfg),
    )

    u_tr = rt['cohorts']['units']['train']
    u_va = rt['cohorts']['units']['val']
    u_te = rt['cohorts']['units']['test']
    u_vt = rt['cohorts']['units']['val_test']

    prior_whole = PR.fit_whole_image_prior(u_tr, eval_units=u_vt)
    prior_roi = PR.fit_within_roi_prior(u_tr, rt['roi_boxes'], rt['region_names'], eval_units=u_vt)

    n_boot = int(lock['bootstrap']['n_boot'])
    seed = int(lock['bootstrap']['seed'])

    split_results = {}
    pq_val_test = None
    for sp_name, sp_units in (('val', u_va), ('test', u_te), ('val+test', u_vt)):
        arr_sp, pq_sp, cov_sp = PMET.score_units(
            sp_units, rt['tc_preds'], rt['roi_boxes'], rt['region_names'], prior_whole, prior_roi)
        split_results[sp_name] = PMET.aggregate_split(arr_sp, cov_sp, n_boot=n_boot, seed=seed)
        if sp_name == 'val+test':
            pq_val_test = pq_sp

    verdicts = PMET.evaluate_verdicts(split_results['val'], split_results['test'], split_results['val+test'])

    ckpt_labels = dict(
        T=f"{rt['ckpts_meta']['T']['run']}/ep{rt['ckpts_meta']['T']['ep']}_EMA",
        C=f"{rt['ckpts_meta']['C']['run']}/ep{rt['ckpts_meta']['C']['ep']}_EMA",
        roi=f"{rt['ckpts_meta']['loc']['run']}/ep{rt['ckpts_meta']['loc']['ep']}_EMA",
        prior_whole=f"mscxr_train_n{len(u_tr)}_union_freq_37x37",
        prior_roi=f"mscxr_train_n{len(u_tr)}_rel_uv_hist_16x16",
    )

    df_whole = build_whole_image_df(split_results, ckpt_labels)
    df_roi = build_within_roi_df(split_results, ckpt_labels)
    df_cov = build_coverage_df(split_results, ckpt_labels['roi'])

    hist_prior_hit = float(split_results['val+test']['whole_image']['hit_prior_whole']['pooled'])
    summary = dict(
        schema_version=C.SCHEMA_VERSION,
        package_version=__version__,
        lock_sha256=lock['lock_sha256'],
        code_sha256=rt['code_sha'],
        note='MS-CXR val/test da tung duoc doc o phep thu 90c cho ArrE; bao rieng val, test va val+test; khong goi la test hoan toan moi.',
        checkpoints=rt['ckpts_meta'],
        checkpoint_labels=ckpt_labels,
        view_audit=rt['cohorts']['view_audit'],
        unit_stats={k: rt['cohorts']['unit_stats'][k] for k in ('train', 'val', 'test', 'val_test')},
        loc_gates=rt['loc_gate_info'],
        parity=rt['parity_info'],
        cache_stats=rt['cache_stats'],
        priors_fit_meta=dict(whole_image=prior_whole['meta'], within_roi=prior_roi['meta']),
        historical_source_check=dict(
            prior_whole_hit_val_test_measured=hist_prior_hit,
            prior_whole_hit_val_test_historical=C.HISTORICAL_REFS['prior_whole_hit_val_test'],
            arre_reader_attn_hit_historical=C.HISTORICAL_REFS['arre_reader_attn_hit_val_test'],
            diff_vs_historical_prior=hist_prior_hit - C.HISTORICAL_REFS['prior_whole_hit_val_test'],
        ),
        verdicts=verdicts,
        splits=split_results,
    )

    # Kiểm không rò mã ảnh vào bất kỳ tệp công bố nào (protocol.lock.json, p4_summary.json, 3 CSV)
    forbid_ids = {u['dicom_id'] for k in ('train', 'val', 'test') for u in rt['cohorts']['units'][k]}
    for tag_chk, txt_chk in (
        (C.LOCK_FILE, json.dumps(_jsonable(lock))),
        (C.SUMMARY_FILE, json.dumps(_jsonable(summary))),
        (C.WHOLE_CSV, df_whole.to_csv(index=False)),
        (C.ROI_CSV, df_roi.to_csv(index=False)),
        (C.COVERAGE_CSV, df_cov.to_csv(index=False)),
    ):
        assert not any(did in txt_chk for did in forbid_ids), f'{tag_chk} chua dicom_id -> VI PHAM LUAT PHYSIONET, DUNG'

    p_sum = os.path.join(out_dir, C.SUMMARY_FILE)
    p_who = os.path.join(out_dir, C.WHOLE_CSV)
    p_roi = os.path.join(out_dir, C.ROI_CSV)
    p_cov = os.path.join(out_dir, C.COVERAGE_CSV)
    p_lck = os.path.join(out_dir, C.LOCK_FILE)
    write_atomic_json(p_sum, summary)
    write_atomic_csv(p_who, df_whole)
    write_atomic_csv(p_roi, df_roi)
    write_atomic_csv(p_cov, df_cov)
    if os.path.abspath(lock_path) != os.path.abspath(p_lck):
        write_atomic_json(p_lck, lock)

    priv_dir = cfg.get('private_dir') or os.path.join(out_dir, 'private')
    p_units = os.path.join(priv_dir, C.UNITS_PARQUET)
    write_atomic_parquet(p_units, pd.DataFrame(pq_val_test))

    vt_l1 = verdicts['p4_hit_T_minus_prior_whole']
    vt_l2 = verdicts['p4_hit_T_minus_C']
    vt_r1 = verdicts['within_roi_rank_T_minus_C']
    vt_r2 = verdicts['within_roi_rank_T_minus_prior_roi']
    log(f"evaluate XONG (val+test {vt_l1['n_units']} don vi / {vt_l1['n_patients']} benh nhan):")
    log(f"  P4 L1 hit(T)-hit(prior_whole): {vt_l1['estimate']:+.3f} [{vt_l1['ci95'][0]:+.3f}; {vt_l1['ci95'][1]:+.3f}] "
        f"(val {vt_l1['val_estimate']:+.3f}, test {vt_l1['test_estimate']:+.3f}) -> {'DAT' if vt_l1['passed'] else 'KHONG DAT'}")
    log(f"  P4 L2 hit(T)-hit(C)          : {vt_l2['estimate']:+.3f} [{vt_l2['ci95'][0]:+.3f}; {vt_l2['ci95'][1]:+.3f}] "
        f"(val {vt_l2['val_estimate']:+.3f}, test {vt_l2['test_estimate']:+.3f}) -> {'DAT' if vt_l2['passed'] else 'KHONG DAT'}")
    log(f"  ROI R1 rank(T)-rank(C)       : {vt_r1['estimate']:+.3f} [{vt_r1['ci95'][0]:+.3f}; {vt_r1['ci95'][1]:+.3f}] "
        f"(n={vt_r1['n_units_eligible']}) -> {'DAT' if vt_r1['passed'] else 'KHONG DAT'}")
    log(f"  ROI R2 rank(T)-rank(prior)   : {vt_r2['estimate']:+.3f} [{vt_r2['ci95'][0]:+.3f}; {vt_r2['ci95'][1]:+.3f}] "
        f"(n={vt_r2['n_units_eligible']}) -> {'DAT' if vt_r2['passed'] else 'KHONG DAT'}")
    log(f"  Ket luan chung trong vung    : {verdicts['within_roi_joint_claim']['interpretation']}")
    return dict(
        summary=summary,
        files=dict(summary=p_sum, whole_csv=p_who, roi_csv=p_roi, coverage_csv=p_cov, lock=p_lck, units_parquet=p_units),
    )
