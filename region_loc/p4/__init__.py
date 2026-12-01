# -*- coding: utf-8 -*-
"""Gói con `region_loc.p4` — Bước 1 của đặc tả ArrE R6 (chấm cặp checkpoint token tổn thương T / C trên MS-CXR với ROI giải phẫu chung).

CLI:
  python -m region_loc.p4 calibrate --config PATH [--out-dir DIR]
  python -m region_loc.p4 evaluate  --lock PATH [--config PATH] [--out-dir DIR]
"""
from .config import LOCK_FILE, ROI_CSV, ROI_HIST_BINS, ROI_MAP, RUN_TAG_P4, SCHEMA_VERSION, SUMMARY_FILE, TOKENS_91, UNITS_PARQUET, WHOLE_CSV, COVERAGE_CSV

__all__ = [
    'COVERAGE_CSV', 'LOCK_FILE', 'ROI_CSV', 'ROI_HIST_BINS', 'ROI_MAP',
    'RUN_TAG_P4', 'SCHEMA_VERSION', 'SUMMARY_FILE', 'TOKENS_91', 'UNITS_PARQUET', 'WHOLE_CSV',
]
