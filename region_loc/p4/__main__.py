# -*- coding: utf-8 -*-
"""CLI entry point cho `python -m region_loc.p4`:
  python -m region_loc.p4 calibrate --config PATH [--out-dir DIR]
  python -m region_loc.p4 evaluate  --lock PATH [--config PATH] [--out-dir DIR]
"""
import argparse
import json
import os
import sys

from . import protocol as PR


def _resolve_config(config_path):
    base = os.path.dirname(os.path.abspath(config_path))
    raw = json.load(open(config_path, encoding='utf-8'))
    path_keys = (
        'mscxr_csv', 'order_parquet', 'targets91_parquet', 'targets91_manifest',
        'view_resolved_parquet', 'metadata_csv', 'region_list_txt', 'gold_csv',
        'image_dir', 'cache_dir', 'private_dir',
        'loc_ckpt', 'loc_cfg', 't_ckpt', 't_cfg', 't_val_pred_npy', 'c_ckpt', 'c_cfg', 'c_val_pred_npy',
        'out_dir',
    )
    out = dict(raw)
    for k in path_keys:
        v = out.get(k)
        if isinstance(v, str) and v and not os.path.isabs(v):
            out[k] = os.path.normpath(os.path.join(base, v))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m region_loc.p4')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_cal = sub.add_parser('calibrate', help='Dinh co tren benh nhan train giu rieng cua 91 va ghi protocol.lock.json')
    p_cal.add_argument('--config', required=True, help='Duong dan tep JSON cau hinh duong dan du lieu va checkpoint')
    p_cal.add_argument('--out-dir', default=None, help='Thu muc ghi ket qua (mac dinh: out_dir trong config hoac thu muc chua config)')

    p_ev = sub.add_parser('evaluate', help='Cham val, test va val+test theo protocol.lock.json da khoa')
    p_ev.add_argument('--lock', required=True, help='Duong dan protocol.lock.json')
    p_ev.add_argument('--config', default=None, help='Duong dan tep JSON cau hinh (mac dinh: p4_config.json cung thu muc voi lock)')
    p_ev.add_argument('--out-dir', default=None, help='Thu muc ghi ket qua (mac dinh: thu muc chua lock)')

    args = ap.parse_args(argv)
    if args.cmd == 'calibrate':
        cfg = _resolve_config(args.config)
        out_dir = args.out_dir or cfg.get('out_dir') or os.path.dirname(os.path.abspath(args.config))
        PR.run_calibrate(cfg, out_dir=out_dir)
    elif args.cmd == 'evaluate':
        cfg_path = args.config or os.path.join(os.path.dirname(os.path.abspath(args.lock)), 'p4_config.json')
        assert os.path.exists(cfg_path), f'evaluate can --config PATH (khong thay {cfg_path}) -> DUNG'
        cfg = _resolve_config(cfg_path)
        out_dir = args.out_dir or cfg.get('out_dir') or os.path.dirname(os.path.abspath(args.lock))
        PR.run_evaluate(cfg, lock_path=args.lock, out_dir=out_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())
