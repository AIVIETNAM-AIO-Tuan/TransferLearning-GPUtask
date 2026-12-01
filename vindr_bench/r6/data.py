# -*- coding: utf-8 -*-
"""Nạp và kiểm toán dữ liệu VinDr-CXR trên CPU cho Bước 2A (ArrE R6 §2A.1):
  - TUYỆT ĐỐI KHÔNG import hay gọi bộ nạp encoder (`vindr_bench.encoders`).
  - TUYỆT ĐỐI KHÔNG mở `annotations_test.csv` hay `image_labels_test.csv` ở Bước 2A.
  - Dùng `vindr_bench.data.vindr.store_files('kcb', part)` để đối chiếu chỉ mục 13.500 fit / 1.500 val / 3.000 test,
    kích thước (cols, rows, anh_ok), bộ 3 bác sĩ độc lập trên từng phim train, và nhất quán nhãn dương <-> bbox theo (ảnh, bác sĩ, lớp)."""
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

from ..data import vindr as V
from . import config as C

# Khóa chuẩn hoá tên cột / tên lớp (= quy tắc của module 85: chữ thường, chỉ giữ a-z0-9)
_CLASS_ALIASES = {
    'aorticenlargement': 'Aortic enlargement',
    'atelectasis': 'Atelectasis',
    'cardiomegaly': 'Cardiomegaly',
    'calcification': 'Calcification',
    'claviclefracture': 'Clavicle fracture',
    'consolidation': 'Consolidation',
    'edema': 'Edema',
    'oedema': 'Edema',
    'emphysema': 'Emphysema',
    'enlargedpa': 'Enlarged PA',
    'enlargedpulmonaryartery': 'Enlarged PA',
    'ild': 'ILD',
    'interstitiallungdisease': 'ILD',
    'interstitiallungdiseaseild': 'ILD',
    'infiltration': 'Infiltration',
    'lungcavity': 'Lung cavity',
    'lungcyst': 'Lung cyst',
    'lungopacity': 'Lung Opacity',
    'mediastinalshift': 'Mediastinal shift',
    'nodulemass': 'Nodule/Mass',
    'pulmonaryfibrosis': 'Pulmonary fibrosis',
    'pneumothorax': 'Pneumothorax',
    'pleuralthickening': 'Pleural thickening',
    'pleuraleffusion': 'Pleural effusion',
    'ribfracture': 'Rib fracture',
    'otherlesion': 'Other lesion',
    'otherlesions': 'Other lesion',
    'lungtumor': 'Lung tumor',
    'lungtumour': 'Lung tumor',
    'pneumonia': 'Pneumonia',
    'tuberculosis': 'Tuberculosis',
    'otherdiseases': 'Other diseases',
    'otherdisease': 'Other diseases',
    'copd': 'COPD',
    'chronicobstructivepulmonarydisease': 'COPD',
    'nofinding': 'No finding',
}


def _norm_token(s):
    return re.sub(r'[^a-z0-9]+', '', str(s).strip().lower())


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


def md5_file(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


class InputMissingError(RuntimeError):
    """Ném khi thiếu tệp nguồn hoặc không nối được khoá / kích thước ảnh đáng tin (trạng thái THIẾU ĐẦU VÀO của §2A.5)."""


def load_index_and_splits(cfg):
    '''Đọc chỉ mục kcb (`vd_train_chi_muc_p{1,2,3}.parquet`, `vd_train_nhan.parquet`, và `vd_test_chi_muc.parquet` nếu có) ->
       kiểm 13.500 fit / 1.500 val / 3.000 test rời nhau, 1 bộ kích thước hợp lệ mỗi ảnh, và fingerprint khoá ảnh.'''
    req_keys = ('train_chi_muc_p1', 'train_chi_muc_p2', 'train_chi_muc_p3', 'train_nhan',
                'annotations_train_csv', 'image_labels_train_csv')
    missing_files = [k for k in req_keys if not cfg.get(k) or not os.path.exists(str(cfg.get(k)))]
    if missing_files:
        raise InputMissingError(f'thieu tep dau vao VinDr 2A: {missing_files}')

    # Cổng cấm đụng vào annotations_test / image_labels_test ở Bước 2A
    for forbid_k in ('annotations_test_csv', 'image_labels_test_csv'):
        assert not cfg.get(forbid_k), f'Buoc 2A KHONG duoc nap {forbid_k} (danh rieng cho lan cham cuoi da khoa) -> DUNG'

    check_pinned = bool(cfg.get('check_pinned', True))
    part_dfs = []
    part_keys = {}
    for p in (1, 2, 3):
        expected_name = V.store_files(C.STORE, p)['chi_muc']
        cm_path = cfg[f'train_chi_muc_p{p}']
        cm = pd.read_parquet(cm_path)
        need_cols = {'khoa', 'cols', 'rows', 'anh_ok'}
        if not (need_cols <= set(cm.columns)):
            raise InputMissingError(f'{expected_name} thieu cot {need_cols - set(cm.columns)}')
        cm = cm.copy()
        cm['khoa'] = cm['khoa'].astype(str).str.strip()
        if cm['khoa'].duplicated().any():
            raise InputMissingError(f'{expected_name} trung khoa anh')
        part_keys[p] = cm['khoa'].tolist()
        meta_path = cfg.get(f'train_meta_p{p}')
        if meta_path and os.path.exists(meta_path):
            mt = json.load(open(meta_path, encoding='utf-8'))
            assert V.md5_keys(part_keys[p]) == mt['md5_khoa'] and V.store_style(mt) == C.STORE, (
                f'meta phan {p} khong khop md5_khoa hoac khong phai kho {C.STORE} -> DUNG')
        part_dfs.append(cm)

    cm_train = pd.concat(part_dfs, ignore_index=True)
    if cm_train['khoa'].duplicated().any():
        raise InputMissingError('anh train giua 3 phan p1/p2/p3 KHONG roi nhau')
    bad_ok = int((~cm_train['anh_ok'].astype(bool)).sum())
    bad_wh = int(((cm_train['cols'] <= 0) | (cm_train['rows'] <= 0) | cm_train['cols'].isna() | cm_train['rows'].isna()).sum())
    if bad_ok > 0 or bad_wh > 0:
        raise InputMissingError(f'chi muc train co anh hong ({bad_ok}) hoac kich thuoc cols/rows khong hop le ({bad_wh})')

    nh_train = pd.read_parquet(cfg['train_nhan']).copy()
    if not ({'khoa', 'tach'} <= set(nh_train.columns)):
        raise InputMissingError('vd_train_nhan.parquet thieu cot khoa hoac tach')
    nh_train['khoa'] = nh_train['khoa'].astype(str).str.strip()
    if nh_train['khoa'].duplicated().any() or set(nh_train['khoa']) != set(cm_train['khoa']):
        raise InputMissingError('khoa giua vd_train_chi_muc_p1..3 va vd_train_nhan KHONG khop 1:1')
    raw_tach = set(nh_train['tach'].astype(str).unique())
    if not (raw_tach <= {'train', 'val'}):
        raise InputMissingError(f'cot tach chua gia tri la: {sorted(raw_tach)}')

    # Map 'train' -> 'fit', 'val' -> 'val' đúng thuật ngữ R6 §2A.1
    nh_train['split_r6'] = np.where(nh_train['tach'].astype(str) == 'train', 'fit', 'val')
    fit_ids = nh_train.loc[nh_train['split_r6'] == 'fit', 'khoa'].tolist()
    val_ids = nh_train.loc[nh_train['split_r6'] == 'val', 'khoa'].tolist()
    assert not (set(fit_ids) & set(val_ids)), 'fit va val chong lan -> DUNG'

    test_ids = []
    test_checked = False
    if cfg.get('test_chi_muc') and os.path.exists(str(cfg['test_chi_muc'])):
        cm_te = pd.read_parquet(cfg['test_chi_muc']).copy()
        if not ({'khoa', 'cols', 'rows', 'anh_ok'} <= set(cm_te.columns)):
            raise InputMissingError('vd_test_chi_muc.parquet thieu cot khoa/cols/rows/anh_ok')
        cm_te['khoa'] = cm_te['khoa'].astype(str).str.strip()
        if cm_te['khoa'].duplicated().any() or not bool(cm_te['anh_ok'].astype(bool).all()):
            raise InputMissingError('vd_test_chi_muc.parquet trung khoa hoac anh_ok=False')
        if bool(((cm_te['cols'] <= 0) | (cm_te['rows'] <= 0) | cm_te['cols'].isna() | cm_te['rows'].isna()).any()):
            raise InputMissingError('vd_test_chi_muc.parquet co cols/rows khong hop le')
        test_ids = cm_te['khoa'].tolist()
        if set(test_ids) & set(nh_train['khoa']):
            raise InputMissingError('anh test TRUNG anh train/val -> DUNG')
        if cfg.get('test_meta') and os.path.exists(str(cfg['test_meta'])):
            mt_te = json.load(open(cfg['test_meta'], encoding='utf-8'))
            assert V.md5_keys(test_ids) == mt_te['md5_khoa'] and V.store_style(mt_te) == C.STORE, (
                'vd_test_meta.json khong khop md5_khoa hoac khong phai kho kcb -> DUNG')
        test_checked = True
    elif check_pinned:
        raise InputMissingError('check_pinned=True can vd_test_chi_muc.parquet de xac nhan du 3.000 khoa test roi nhau')

    if check_pinned:
        if len(fit_ids) != C.SPLIT_COUNTS['fit'] or len(val_ids) != C.SPLIT_COUNTS['val'] or len(test_ids) != C.SPLIT_COUNTS['test']:
            raise InputMissingError(
                f"so anh fit/val/test ({len(fit_ids)}/{len(val_ids)}/{len(test_ids)}) KHAC ban ghim {C.SPLIT_COUNTS}")
    elif len(fit_ids) == 0 or len(val_ids) == 0:
        raise InputMissingError(f'fit ({len(fit_ids)}) hoac val ({len(val_ids)}) rong')

    size_map = {
        str(r.khoa): (int(r.cols), int(r.rows))
        for r in cm_train[['khoa', 'cols', 'rows']].itertuples(index=False)
    }

    # Kiểm xem chỉ mục có cột mã bệnh nhân đã xác minh nào không (VinDr-CXR PhysioNet v1.0.0 ẩn danh từng DICOM -> không có patient_id)
    patient_cols = [c for c in list(cm_train.columns) + list(nh_train.columns)
                    if any(tok in c.lower() for tok in ('patient', 'subject'))]

    return dict(
        fit_ids=fit_ids,
        val_ids=val_ids,
        train_all_ids=nh_train['khoa'].tolist(),
        test_ids=test_ids,
        test_index_checked=test_checked,
        size_map=size_map,
        nh_train=nh_train,
        patient_columns_found=patient_cols,
        fingerprints=dict(
            store=C.STORE,
            fit=dict(n=len(fit_ids), md5_khoa=V.md5_keys(fit_ids)),
            val=dict(n=len(val_ids), md5_khoa=V.md5_keys(val_ids)),
            train_total=dict(n=len(nh_train), md5_khoa=V.md5_keys(nh_train['khoa'].tolist())),
            test=(dict(n=len(test_ids), md5_khoa=V.md5_keys(test_ids)) if test_checked else None),
        ),
    )


def load_and_audit_train_annotations(annot_csv_path, labels_csv_path, train_ids, check_pinned=True):
    '''Đọc `image_labels_train.csv` + `annotations_train.csv`, kiểm join 1:1 với 15.000 `khoa`, kiểm bộ 3 bác sĩ mỗi phim,
       và đối chiếu hai chiều nhãn dương <-> bbox theo (ảnh, bác sĩ, lớp) (§2A.1).'''
    df_lab = pd.read_csv(labels_csv_path)
    col_map = {_norm_token(c): c for c in df_lab.columns}
    if 'imageid' not in col_map or 'radid' not in col_map:
        raise InputMissingError('image_labels_train.csv thieu cot image_id hoac rad_id')
    c_img = col_map['imageid']
    c_rad = col_map['radid']

    class_col_of = {}
    unknown_label_cols = []
    for raw_c in df_lab.columns:
        nt = _norm_token(raw_c)
        if nt in ('imageid', 'radid'):
            continue
        std_cls = _CLASS_ALIASES.get(nt)
        if std_cls is None:
            unknown_label_cols.append(str(raw_c))
        else:
            assert std_cls not in class_col_of, f'image_labels_train.csv trung cot nhan {std_cls} -> DUNG'
            class_col_of[std_cls] = raw_c
    if unknown_label_cols or set(class_col_of.keys()) != set(C.ALL_CLASSES_28):
        raise InputMissingError(
            f'image_labels_train.csv khong du 28 nhan chuan (thieu={sorted(set(C.ALL_CLASSES_28) - set(class_col_of))}, la={unknown_label_cols})')

    img_s = df_lab[c_img].astype(str).str.strip()
    rad_s = df_lab[c_rad].astype(str).str.strip()
    train_set = set(train_ids)
    lab_imgs = set(img_s.unique())
    if lab_imgs != train_set:
        raise InputMissingError(
            f'khoa <-> image_id lech giua chi muc ({len(train_set)}) va image_labels_train ({len(lab_imgs)}): '
            f'chi_chi_muc={len(train_set - lab_imgs)}, chi_csv={len(lab_imgs - train_set)}')

    # Kiểm không trùng (image_id, rad_id) và mỗi ảnh có đúng 3 bác sĩ độc lập
    pair_df = pd.DataFrame({'image_id': img_s, 'rad_id': rad_s})
    n_dup_img_rad = int(pair_df.duplicated(['image_id', 'rad_id']).sum())
    if n_dup_img_rad > 0:
        raise InputMissingError(f'image_labels_train.csv co {n_dup_img_rad} cap (image_id, rad_id) bi trung')
    readers_per_img = pair_df.groupby('image_id')['rad_id'].nunique()
    reader_count_dist = {str(int(k)): int(v) for k, v in readers_per_img.value_counts().sort_index().items()}
    if check_pinned and set(readers_per_img.unique()) != {C.TRAIN_READERS_PER_IMAGE}:
        raise InputMissingError(f'so bac si doc moi anh train khac 3: {reader_count_dist}')

    readers_by_img = {iid: set() for iid in train_ids}
    for iid, rid in zip(img_s.tolist(), rad_s.tolist()):
        readers_by_img[iid].add(rid)

    # Chuẩn hoá ma trận nhãn 0/1 theo (image_id, rad_id)
    bin_cols = {}
    for cls in C.ALL_CLASSES_28:
        v = pd.to_numeric(df_lab[class_col_of[cls]], errors='coerce')
        if v.isna().any() or not set(v.unique()).issubset({0, 1, 0.0, 1.0}):
            raise InputMissingError(f'cot nhan {cls} chua gia tri ngoai {{0, 1}}')
        bin_cols[cls] = v.astype('int8').to_numpy()
    lab_std = pd.DataFrame({'image_id': img_s.to_numpy(), 'rad_id': rad_s.to_numpy(), **bin_cols})

    other_sum = sum(lab_std[c].to_numpy() for c in C.ALL_CLASSES_28 if c != C.NO_FINDING_CLASS)
    n_nf_and_other = int(((lab_std[C.NO_FINDING_CLASS].to_numpy() == 1) & (other_sum > 0)).sum())
    n_all_zero_row = int(((lab_std[C.NO_FINDING_CLASS].to_numpy() == 0) & (other_sum == 0)).sum())

    # Tính số phiếu bác sĩ dương theo từng ảnh cho mọi lớp cục bộ (để kiểm tra vote >= 2)
    vote_counts_by_class = {}
    vote_ge2_images_by_class = {}
    for cls in C.LOCAL_CLASSES_22:
        vc = lab_std.groupby('image_id')[cls].sum()
        vote_counts_by_class[cls] = vc
        vote_ge2_images_by_class[cls] = set(vc.index[vc >= 2].tolist())

    # ---- Đọc annotations_train.csv ----
    df_ann = pd.read_csv(annot_csv_path)
    acol_map = {_norm_token(c): c for c in df_ann.columns}
    req_ann = ('imageid', 'radid', 'classname', 'xmin', 'ymin', 'xmax', 'ymax')
    if not all(k in acol_map for k in req_ann):
        raise InputMissingError(f'annotations_train.csv thieu cot {[k for k in req_ann if k not in acol_map]}')

    a_img = df_ann[acol_map['imageid']].astype(str).str.strip()
    a_rad = df_ann[acol_map['radid']].astype(str).str.strip()
    a_cls_raw = df_ann[acol_map['classname']].astype(str).str.strip()
    a_cls = a_cls_raw.map(lambda s: _CLASS_ALIASES.get(_norm_token(s)))
    unknown_ann_classes = {str(k): int(v) for k, v in a_cls_raw[a_cls.isna()].value_counts().items()}
    if unknown_ann_classes:
        raise InputMissingError(f'annotations_train.csv chua lop la: {unknown_ann_classes}')

    unknown_ann_imgs = set(a_img.unique()) - train_set
    if unknown_ann_imgs:
        raise InputMissingError(f'annotations_train.csv chua {len(unknown_ann_imgs)} image_id ngoai chi muc train')

    # Kiểm mọi (image_id, rad_id) trong annotations phải thuộc đúng bộ bác sĩ đã đọc phim đó ở image_labels_train
    valid_reader_pairs = set(zip(lab_std['image_id'].tolist(), lab_std['rad_id'].tolist()))
    ann_reader_pairs = set(zip(a_img.tolist(), a_rad.tolist()))
    unlisted_reader_pairs = ann_reader_pairs - valid_reader_pairs
    if unlisted_reader_pairs:
        raise InputMissingError(f'annotations_train.csv co {len(unlisted_reader_pairs)} cap (image_id, rad_id) khong co trong image_labels_train')

    coords = df_ann[[acol_map[k] for k in ('xmin', 'ymin', 'xmax', 'ymax')]].apply(pd.to_numeric, errors='coerce').to_numpy('float64')
    all_nan_coord = np.isnan(coords).all(axis=1)
    any_nan_coord = np.isnan(coords).any(axis=1)
    partial_nan_coord = any_nan_coord & (~all_nan_coord)
    is_no_finding = (a_cls == C.NO_FINDING_CLASS).to_numpy()
    is_global_non_nf = a_cls.isin(set(C.GLOBAL_CLASSES_6) - {C.NO_FINDING_CLASS}).to_numpy()

    n_no_finding_empty = int((is_no_finding & all_nan_coord).sum())
    n_no_finding_with_coords = int((is_no_finding & (~all_nan_coord)).sum())
    n_non_nf_missing_coords = int(((~is_no_finding) & any_nan_coord).sum())
    n_partial_nan = int(partial_nan_coord.sum())
    n_global_in_ann = int(is_global_non_nf.sum())

    # Giữ các dòng hộp cục bộ để đưa qua kiểm toán hình học + đối chiếu (image_id, rad_id, class_name)
    box_mask = (~is_no_finding) & (~is_global_non_nf)
    boxes_raw_df = pd.DataFrame(dict(
        image_id=a_img[box_mask].to_numpy(),
        rad_id=a_rad[box_mask].to_numpy(),
        class_name=a_cls[box_mask].to_numpy(),
        x_min=coords[box_mask, 0],
        y_min=coords[box_mask, 1],
        x_max=coords[box_mask, 2],
        y_max=coords[box_mask, 3],
    ))

    # Đối chiếu hai chiều: nhãn dương ở image_labels_train <-> có ít nhất 1 hộp hữu hạn ở annotations_train cho (image_id, rad_id, class_name)
    valid_coord_mask = ~np.isnan(boxes_raw_df[['x_min', 'y_min', 'x_max', 'y_max']].to_numpy()).any(axis=1)
    ann_triples_by_cls = {cls: set() for cls in C.LOCAL_CLASSES_22}
    for r in boxes_raw_df[valid_coord_mask][['image_id', 'rad_id', 'class_name']].itertuples(index=False):
        ann_triples_by_cls[r.class_name].add((r.image_id, r.rad_id))

    pos_without_box_by_cls = {}
    box_without_pos_by_cls = {}
    inconsistent_images_by_cls = {}
    for cls in C.LOCAL_CLASSES_22:
        pos_mask = lab_std[cls].to_numpy() == 1
        lab_pairs = set(zip(lab_std.loc[pos_mask, 'image_id'].tolist(), lab_std.loc[pos_mask, 'rad_id'].tolist()))
        ann_pairs = ann_triples_by_cls[cls]
        miss_box = lab_pairs - ann_pairs
        miss_lab = ann_pairs - lab_pairs
        if miss_box:
            pos_without_box_by_cls[cls] = len(miss_box)
            inconsistent_images_by_cls.setdefault(cls, set()).update(x[0] for x in miss_box)
        if miss_lab:
            box_without_pos_by_cls[cls] = len(miss_lab)
            inconsistent_images_by_cls.setdefault(cls, set()).update(x[0] for x in miss_lab)

    # Cũng đánh dấu các dòng thiếu toạ độ của lớp != 'No finding' theo lớp để không biến lỗi thành ảnh âm
    if n_non_nf_missing_coords > 0:
        bad_sub = boxes_raw_df[~valid_coord_mask]
        for r in bad_sub[['image_id', 'class_name']].itertuples(index=False):
            inconsistent_images_by_cls.setdefault(r.class_name, set()).add(r.image_id)

    patient_cols_csv = [c for c in list(df_lab.columns) + list(df_ann.columns)
                        if any(tok in c.lower() for tok in ('patient', 'subject'))]

    consistency = dict(
        image_labels_sha256=sha256_file(labels_csv_path),
        annotations_sha256=sha256_file(annot_csv_path),
        n_label_rows=int(len(df_lab)),
        n_label_images=int(len(lab_imgs)),
        n_distinct_radiologists=int(pair_df['rad_id'].nunique()),
        readers_per_image_dist=reader_count_dist,
        n_no_finding_plus_other_label_rows=n_nf_and_other,
        n_all_zero_label_rows=n_all_zero_row,
        n_annot_rows_total=int(len(df_ann)),
        n_annot_local_box_rows=int(len(boxes_raw_df)),
        n_no_finding_empty_coord_rows=n_no_finding_empty,
        n_no_finding_with_coords=n_no_finding_with_coords,
        n_non_no_finding_missing_coords=n_non_nf_missing_coords,
        n_partial_nan_coords=n_partial_nan,
        n_global_class_rows_in_annotations=n_global_in_ann,
        pos_label_without_box_by_class=pos_without_box_by_cls,
        box_without_pos_label_by_class=box_without_pos_by_cls,
        inconsistent_images_by_class={k: len(v) for k, v in sorted(inconsistent_images_by_cls.items())},
        raw_box_counts_audit_classes={
            cls: int((boxes_raw_df['class_name'] == cls).sum()) for cls in C.AUDIT_CLASSES
        },
        patient_columns_found=patient_cols_csv,
    )
    return dict(
        boxes_raw_df=boxes_raw_df,
        readers_by_img=readers_by_img,
        vote_ge2_images_by_class=vote_ge2_images_by_class,
        inconsistent_images_by_class=inconsistent_images_by_cls,
        consistency=consistency,
    )
