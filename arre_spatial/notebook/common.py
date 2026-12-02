# -*- coding: utf-8 -*-
"""Phần dùng chung của notebook 95: tải tệp của một lượt (cxrlt_2024/<thư mục>/<RUN_TAG>) qua khối Drive chuẩn, chép về thư mục cục bộ."""
import os
import re
import shutil


def fetch_file(drive, folder, run_tag, fname):
    '''Tệp `fname` trong cxrlt_2024/<folder>/<run_tag> -> đường dẫn cục bộ; thiếu / nhiều bản nội dung khác -> dừng.'''
    kk = drive['kiem_ke']((folder, run_tag), mau=re.escape(fname))[1]
    v = kk.get(fname)
    assert v, f'thieu {fname} trong cxrlt_2024/{folder}/{run_tag} -> chay luot do truoc. DUNG'
    assert not drive['xung_dot'](v), f'{fname}: {len(v)} ban NOI DUNG KHAC trong {run_tag} -> DUNG (khong biet ban nao dung)'
    return drive['tai'](v[0])


def fetch_run(drive, folder, run_tag, names, dst):
    '''Chép các tệp `names` của một lượt về dst -> dst.'''
    os.makedirs(dst, exist_ok=True)
    for f in names:
        shutil.copyfile(fetch_file(drive, folder, run_tag, f), os.path.join(dst, f))
    return dst
