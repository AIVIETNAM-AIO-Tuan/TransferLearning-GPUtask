# -*- coding: utf-8 -*-
"""CLI entry point cho `python -m vindr_bench.r6`:
    python -m vindr_bench.r6 audit --config PATH [--out-dir DIR]
"""
import argparse
import json
import os
import sys

from . import audit as AUD


def _resolve_config(config_path):
    base = os.path.dirname(os.path.abspath(config_path))
    raw = json.load(open(config_path, encoding='utf-8'))
    path_keys = (
        'train_chi_muc_p1', 'train_chi_muc_p2', 'train_chi_muc_p3',
        'train_meta_p1', 'train_meta_p2', 'train_meta_p3',
        'train_nhan', 'test_chi_muc', 'test_meta',
        'annotations_train_csv', 'image_labels_train_csv',
        'out_dir',
    )
    out = dict(raw)
    for k in path_keys:
        v = out.get(k)
        if isinstance(v, str) and v and not os.path.isabs(v):
            out[k] = os.path.normpath(os.path.join(base, v))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m vindr_bench.r6')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_aud = sub.add_parser('audit', help='Kiem toan VinDr tren CPU (Buoc 2A) truoc khi dung dau do patch 2B')
    p_aud.add_argument('--config', required=True, help='Duong dan tep JSON cau hinh cac bang chi muc va CSV train')
    p_aud.add_argument('--out-dir', default=None, help='Thu muc ghi 5 tep ban giao (mac dinh: out_dir trong config hoac thu muc chua config)')
    p_aud.add_argument('--allow-missing-verdict', action='store_true',
                       help='Ghi vindr_audit.json voi trang thai THIEU DAU VAO thay vi thoat ma loi khi thieu tep')

    args = ap.parse_args(argv)
    if args.cmd == 'audit':
        cfg = _resolve_config(args.config)
        out_dir = args.out_dir or cfg.get('out_dir') or os.path.dirname(os.path.abspath(args.config))
        AUD.run_audit(cfg, out_dir=out_dir, allow_missing_verdict=bool(args.allow_missing_verdict))
    return 0


if __name__ == '__main__':
    sys.exit(main())
