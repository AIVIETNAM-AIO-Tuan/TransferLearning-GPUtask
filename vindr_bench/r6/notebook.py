# -*- coding: utf-8 -*-
"""Adapter notebook Colab CPU cho Bước 2A (`89r6a_vindr_audit.ipynb`):
  - C2 `setup(globals())`: kiểm khối Drive chuẩn + thông tin gói (không cần GPU).
  - C3 `fetch_inputs(CTX)`: tải `annotations_train.csv`, `image_labels_train.csv` (+ đối chiếu `SHA256SUMS.txt` của `MIMIC_CXR/VinDr`),
    tải chỉ mục `vd_train_chi_muc_p{1,2,3}.parquet`, `vd_train_nhan.parquet`, `vd_test_chi_muc.parquet` của kho `kcb`,
    và rút tối đa 6 ảnh JPEG mẫu từ `vd518_train_p1.tar` để kiểm overlay nội bộ (không tải hết 3 tar!).
  - C4 `audit(CTX)`: chạy `run_audit` trên CPU, xuất 5 tệp bàn giao và quyết định `DỰNG` / `SỬA TRÊN CPU` / `THIẾU ĐẦU VÀO`.
  - C5 `sync(CTX)`: đồng bộ một lượt lên `cxrlt_2024/stage4_nb89/r89r6a_vindr_audit`.
Tuyệt đối không in mã ảnh hay ảnh bệnh nhân ra output."""
import collections
import hashlib
import io
import os
import re
import shutil
import tarfile
import tempfile
import time

from .. import __version__
from ..data import crop_store as CS
from ..data import vindr as V
from . import audit as AUD
from . import config as C

DRIVE_NAMES = ('kiem_ke', 'tai', 'xung_dot', 'ghi', 'ghi_json', 'dong_bo', 'ten_tren_drive', 'RUN_TAG', 'GHI_LOC', '_duong', '_liet_ke')


def drive_api(ns):
    missing = [k for k in DRIVE_NAMES if k not in ns]
    assert not missing, f'thieu {missing} cua khoi Drive chuan (chay C0 truoc) -> DUNG'
    return {k: ns[k] for k in DRIVE_NAMES}


def setup(ns, log=print):
    import vindr_bench
    drive = drive_api(ns)
    assert drive['RUN_TAG'] == C.RUN_TAG_AUDIT, (
        f"RUN_TAG cua C0 {drive['RUN_TAG']!r} != {C.RUN_TAG_AUDIT!r} -> DUNG")
    try:
        import google.colab  # noqa: F401
        colab = True
    except ImportError:
        colab = False
    work_dir = '/content/r6_vindr_audit' if colab else tempfile.mkdtemp(prefix='r6_vindr_audit_')
    os.makedirs(work_dir, exist_ok=True)
    sha = str(getattr(vindr_bench, 'GOI_SHA', None) or '?')
    log(f"89r6a VinDr 2A CPU audit | vindr_bench {__version__} ({C.SCHEMA_VERSION}) @ {sha[:12]} | "
        f"{os.cpu_count()} CPU | -> cxrlt_2024/{C.FOLDER}/{C.RUN_TAG_AUDIT}")
    return dict(drive=drive, work_dir=work_dir, log=log, t0=time.time())


def _fetch_vindr_train_csvs(drive, work_dir, log=print, download_fn=None, names=(C.TRAIN_ANNOT_CSV, C.TRAIN_LABELS_CSV)):
    '''Tải `SHA256SUMS.txt` + các CSV `names` (mặc định: `annotations_train.csv`, `image_labels_train.csv`) từ `MIMIC_CXR/VinDr` qua Drive API và
       xác thực SHA256. Bước 2A và lượt học 2B dùng mặc định (KHÔNG tải hộp test); chỉ lượt chấm 2B (`89r6b_danh_gia`) truyền hai CSV test.'''
    dl = download_fn or CS.download_bytes
    root = drive['_duong'](C.VD_ROOT_PATH)
    assert root, f"khong thay {'/'.join(C.VD_ROOT_PATH)} qua API -> DUNG"
    top = drive['_liet_ke'](root)
    dirs = collections.Counter(x['name'] for x in top if x['mimeType'] == CS.FOLDER_MIME)
    goc = {x['name']: x for x in top if x['mimeType'] != CS.FOLDER_MIME}
    assert dirs[C.VD_ANNOT_SUBDIR] == 1 and C.SUMS_FILE in goc, (
        f"{'/'.join(C.VD_ROOT_PATH)} thieu thu muc {C.VD_ANNOT_SUBDIR} hoac {C.SUMS_FILE} -> DUNG")

    s_entry = goc[C.SUMS_FILE]
    sums_bytes = dl(dict(id=s_entry['id'], md5=s_entry.get('md5Checksum'), size=s_entry.get('size')))
    sums_map, n_bad = CS.parse_sums(sums_bytes)
    assert n_bad == 0, f'{C.SUMS_FILE} co {n_bad} dong khong doc duoc -> DUNG'

    ann_fid = next(x['id'] for x in top if x['mimeType'] == CS.FOLDER_MIME and x['name'] == C.VD_ANNOT_SUBDIR)
    ann_items = {x['name']: x for x in drive['_liet_ke'](ann_fid) if x['mimeType'] != CS.FOLDER_MIME}

    out_paths = {}
    for fname in names:
        assert fname in ann_items, f'thieu {fname} trong MIMIC_CXR/VinDr/annotations -> DUNG'
        it = ann_items[fname]
        b = dl(dict(id=it['id'], md5=it.get('md5Checksum'), size=it.get('size')))
        got_sha = hashlib.sha256(b).hexdigest()
        exp_shas = sums_map.get((C.VD_ANNOT_SUBDIR, fname), [])
        assert len(exp_shas) == 1 and got_sha == exp_shas[0], (
            f'{fname}: sha256 {got_sha[:12]} KHAC SHA256SUMS.txt {exp_shas} -> DUNG')
        dst = os.path.join(work_dir, fname)
        with open(dst, 'wb') as f:
            f.write(b)
        out_paths[fname] = dst
        log(f'  csv: MIMIC_CXR/VinDr/annotations/{fname} ({len(b) / 1e6:.2f} MB, sha256 khop SUMS)')
    return out_paths


def _extract_sample_jpegs_from_tar(tar_path, candidate_keys, out_dir, max_samples=C.N_SAMPLE_JPEGS):
    '''Rút tối đa `max_samples` ảnh JPEG từ đầu tệp `vd518_train_p1.tar` rồi dừng ngay (không giải nén cả kho 5.000 ảnh!).'''
    os.makedirs(out_dir, exist_ok=True)
    want = set(candidate_keys)
    found = {}
    if not want or max_samples <= 0:
        return found
    with tarfile.open(tar_path, 'r') as tf:
        for m in tf:
            if not m.isfile():
                continue
            base = os.path.basename(m.name)
            if not base.endswith('.jpg'):
                continue
            k = base[:-4]
            if k in want and k not in found:
                fobj = tf.extractfile(m)
                if fobj is not None:
                    dst = os.path.join(out_dir, f'{k}.jpg')
                    with open(dst, 'wb') as out_f:
                        out_f.write(fobj.read())
                    found[k] = dst
                    if len(found) >= int(max_samples):
                        break
    return found


def fetch_inputs(ctx, download_fn=None, fetch_sample_tar=True):
    '''C3: Tải chỉ mục kho `kcb` (p1..p3 + test index) và 2 tệp CSV train của VinDr.'''
    import pandas as pd
    drive, log, work_dir = ctx['drive'], ctx['log'], ctx['work_dir']
    st = V.STORES[C.STORE]

    def _get_store_file(du, kk, ten):
        v = kk.get(ten)
        assert v, f"thieu {ten} trong {'/'.join(du)} -> DUNG"
        if drive['xung_dot'](v):
            log(f"  ! {ten}: {len(v)} ban khac nhau -> dung ban moi nhat")
        return drive['tai'](v[0])

    cfg = dict(check_pinned=True, out_dir=work_dir)
    p1_tar_entry = None
    for k in (1, 2, 3):
        du = st['train'][k]
        fn = V.store_files(C.STORE, k)
        want_names = [fn['chi_muc'], fn['meta']] + ([fn['nhan'], fn['tar']] if k == 1 else [])
        mau = '(' + '|'.join(re.escape(x) for x in want_names) + ')'
        kk = drive['kiem_ke'](du, mau=mau)[1]
        cfg[f'train_chi_muc_p{k}'] = _get_store_file(du, kk, fn['chi_muc'])
        cfg[f'train_meta_p{k}'] = _get_store_file(du, kk, fn['meta'])
        if k == 1:
            cfg['train_nhan'] = _get_store_file(du, kk, fn['nhan'])
            if fetch_sample_tar and kk.get(fn['tar']):
                p1_tar_entry = kk[fn['tar']][0]
        log(f"  kho kcb train p{k}: {fn['chi_muc']} + {fn['meta']}")

    du_te = st['test']
    fn_te = V.store_files(C.STORE, 'test')
    kk_te = drive['kiem_ke'](du_te, mau='(' + re.escape(fn_te['chi_muc']) + '|' + re.escape(fn_te['meta']) + ')')[1]
    cfg['test_chi_muc'] = _get_store_file(du_te, kk_te, fn_te['chi_muc'])
    cfg['test_meta'] = _get_store_file(du_te, kk_te, fn_te['meta'])
    log(f"  kho kcb test index: {fn_te['chi_muc']} + {fn_te['meta']} (chi kiem khoa anh, KHONG doc annotations_test)")

    csvs = _fetch_vindr_train_csvs(drive, work_dir, log=log, download_fn=download_fn)
    cfg['annotations_train_csv'] = csvs[C.TRAIN_ANNOT_CSV]
    cfg['image_labels_train_csv'] = csvs[C.TRAIN_LABELS_CSV]

    # Rút vài ảnh JPEG train có Nodule/Mass từ phần 1 để kiểm overlay nội bộ (§2A.2 mục 4)
    sample_jpegs = {}
    if fetch_sample_tar and p1_tar_entry is not None:
        cm1_keys = set(pd.read_parquet(cfg['train_chi_muc_p1'], columns=['khoa'])['khoa'].astype(str))
        ann_df = pd.read_csv(cfg['annotations_train_csv'], usecols=['image_id', 'class_name'])
        nm_keys = set(ann_df.loc[ann_df['class_name'].astype(str).str.strip() == C.PRIMARY_CLASS, 'image_id'].astype(str).str.strip())
        cand_keys = sorted(cm1_keys & nm_keys)[:max(24, C.N_SAMPLE_JPEGS * 3)]
        if cand_keys:
            tar_local = drive['tai'](p1_tar_entry)
            sample_jpegs = _extract_sample_jpegs_from_tar(
                tar_local, cand_keys, os.path.join(work_dir, 'sample_jpegs_internal'), max_samples=C.N_SAMPLE_JPEGS,
            )
            log(f'  mau JPEG 518 noi bo: da rut {len(sample_jpegs)} phim duong tu phan 1 de kiem khung dem letterbox')
    cfg['_sample_jpeg_paths'] = sample_jpegs
    ctx['cfg'] = cfg
    return dict(n_sample_jpegs=len(sample_jpegs))


def audit(ctx):
    '''C4: Chạy toàn bộ kiểm toán CPU của Bước 2A và ghi 5 tệp vào hàng chờ đồng bộ Drive.'''
    assert 'cfg' in ctx, 'chay fetch_inputs(CTX) truoc -> DUNG'
    res = AUD.run_audit(ctx['cfg'], out_dir=ctx['work_dir'], log=ctx['log'])
    ctx['audit_res'] = res
    drive = ctx['drive']
    for fname in (C.AUDIT_JSON, C.BOX_SIZE_CSV, C.READER_AGREEMENT_CSV, C.SPATIAL_BASELINES_CSV, C.PROTOCOL_LOCK_JSON):
        src = os.path.join(ctx['work_dir'], fname)
        if os.path.exists(src):
            drive['ghi'](fname, lambda q, s=src: shutil.copyfile(s, q))
    return dict(verdict=res['verdict'], reasons=res['audit']['verdict_reasons'],
                lock_sha256=res['lock']['lock_sha256'])


def sync(ctx):
    '''C5: Đồng bộ một lượt lên Drive và in tổng thời gian.'''
    ctx['drive']['dong_bo']()
    ctx['log'](f"89r6a dong_bo XONG sau {(time.time() - ctx['t0']) / 60:.1f} phut")
