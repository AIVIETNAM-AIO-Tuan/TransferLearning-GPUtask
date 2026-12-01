# -*- coding: utf-8 -*-
"""CLI entry point cho `python -m vindr_bench.r6`:
    python -m vindr_bench.r6 audit    --config PATH [--out-dir DIR]                                           (Bước 2A, CPU)
    python -m vindr_bench.r6 fit      --config PATH --lock KHOA_2A --encoder KEY --image-dir DIR --out-dir DIR    (2B: CHỈ fit + val)
    python -m vindr_bench.r6 predict  --config PATH --lock KHOA_2A --encoder KEY --image-dir DIR --run-dir DIR    (2B: trích test + dự đoán)
    python -m vindr_bench.r6 evaluate --config PATH --lock KHOA_2A --runs DIR [--out-dir DIR]                     (2B: chấm CPU, mở hộp test)
`--lock` là khoá 2A (`vindr_protocol.lock.json`); khoá thiếu kết quả kiểm toán / không DỰNG / hash lệch -> từ chối. `fit` không tải gì của test ngoài
khoá ảnh test (để dựng khoá 2B); `evaluate` cần `annotations_test_csv` + `image_labels_test_csv` trong config và `--runs` chứa `r89r6b_<encoder>/`.
Notebook G4 `89r6b_<encoder>` chạy fit + val + test trong MỘT phiên (đặc trưng giữ trên GPU) bằng cùng các hàm của probe_run."""
import argparse
import json
import os
import sys

from . import audit as AUD
from . import config as C


def _resolve_config(config_path):
    base = os.path.dirname(os.path.abspath(config_path))
    raw = json.load(open(config_path, encoding='utf-8'))
    path_keys = (
        'train_chi_muc_p1', 'train_chi_muc_p2', 'train_chi_muc_p3',
        'train_meta_p1', 'train_meta_p2', 'train_meta_p3',
        'train_nhan', 'test_chi_muc', 'test_meta',
        'annotations_train_csv', 'image_labels_train_csv',
        'annotations_test_csv', 'image_labels_test_csv',
        'out_dir',
    )
    out = dict(raw)
    for k in path_keys:
        v = out.get(k)
        if isinstance(v, str) and v and not os.path.isabs(v):
            out[k] = os.path.normpath(os.path.join(base, v))
    return out


def _load_lock(path):
    from . import protocol2b as P2
    with open(path, encoding='utf-8') as f:
        lock = json.load(f)
    P2.verify_parent_lock(lock)
    return lock


def _train_cfg(cfg):
    '''fit / predict không được thấy hộp test: bỏ hai khoá CSV test khỏi cấu hình.'''
    return {k: v for k, v in cfg.items() if k not in ('annotations_test_csv', 'image_labels_test_csv')}


def _session(args, cfg, lock, log=print):
    '''Phiên probe cục bộ: khoá + đích + lớp bọc + tập ảnh kcb 518 ở --image-dir (<mã ảnh>.jpg).'''
    import torch
    from ..data import loaders as L
    from ..protocols.ours import backbone as BB
    from . import probe_run as PRUN
    S = PRUN.open_session(_train_cfg(cfg), lock, args.encoder, log=log)
    inp = S['inp']
    keys = inp['fit_ids'] + inp['val_ids'] + inp['test_ids']
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    amp = torch.bfloat16 if device == 'cuda' else None
    bb = BB.load(args.encoder, device, amp)
    assert bb.enc.nap['dat'], 'nap trong so KHONG dat -> DUNG'
    _, tf_eval = L.build_transforms(bb.spec)
    ds = L.VinDrImages(keys, args.image_dir, tf_eval)
    PRUN.attach(S, bb.enc, ds, {k: i for i, k in enumerate(keys)}, device, amp, num_workers=args.num_workers)
    return S


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m vindr_bench.r6')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_aud = sub.add_parser('audit', help='Kiem toan VinDr tren CPU (Buoc 2A) truoc khi dung dau do patch 2B')
    p_aud.add_argument('--config', required=True, help='Duong dan tep JSON cau hinh cac bang chi muc va CSV train')
    p_aud.add_argument('--out-dir', default=None, help='Thu muc ghi 5 tep ban giao (mac dinh: out_dir trong config hoac thu muc chua config)')
    p_aud.add_argument('--allow-missing-verdict', action='store_true',
                       help='Ghi vindr_audit.json voi trang thai THIEU DAU VAO thay vi thoat ma loi khi thieu tep')

    for name, hlp in (('fit', 'Buoc 2B: hoc dau do patch tren fit + theo doi val (KHONG trich test)'),
                      ('predict', 'Buoc 2B: trich dac trung test + du doan bang head da hoc (KHONG doc hop test)')):
        p = sub.add_parser(name, help=hlp)
        p.add_argument('--config', required=True)
        p.add_argument('--lock', required=True, help='khoa 2A vindr_protocol.lock.json (phai DUNG + co ket qua kiem toan)')
        p.add_argument('--encoder', required=True, choices=list(C.PROBE_ENCODERS))
        p.add_argument('--image-dir', required=True, help='thu muc anh kcb 518 (<ma anh>.jpg)')
        p.add_argument('--device', default=None)
        p.add_argument('--num-workers', type=int, default=0)
        if name == 'fit':
            p.add_argument('--out-dir', required=True)
            p.add_argument('--skip-smoke', action='store_true')
        else:
            p.add_argument('--run-dir', required=True, help='thu muc ket qua cua lenh fit (ghi them du doan test vao day)')

    p_ev = sub.add_parser('evaluate', help='Buoc 2B: cham CPU 5 luot encoder tren 3.000 phim test (mo hop test o day)')
    p_ev.add_argument('--config', required=True, help='config chi muc + annotations_test_csv + image_labels_test_csv')
    p_ev.add_argument('--lock', required=True, help='khoa 2A vindr_protocol.lock.json')
    p_ev.add_argument('--runs', required=True, help='thu muc chua r89r6b_<encoder>/ cua 5 encoder')
    p_ev.add_argument('--out-dir', default=None)
    p_ev.add_argument('--n-boot', type=int, default=C.N_BOOT)
    p_ev.add_argument('--n-perm', type=int, default=C.SWAP_N_PERM)

    args = ap.parse_args(argv)
    if args.cmd == 'audit':
        cfg = _resolve_config(args.config)
        out_dir = args.out_dir or cfg.get('out_dir') or os.path.dirname(os.path.abspath(args.config))
        AUD.run_audit(cfg, out_dir=out_dir, allow_missing_verdict=bool(args.allow_missing_verdict))
    elif args.cmd in ('fit', 'predict'):
        from . import probe_run as PRUN
        lock = _load_lock(args.lock)                    # khoá 2A trước: thiếu kết quả kiểm toán / không DỰNG -> dừng trước khi đọc gì khác
        cfg = _resolve_config(args.config)
        S = _session(args, cfg, lock)
        if args.cmd == 'fit':
            if not args.skip_smoke:
                PRUN.smoke(S)
            PRUN.extract_fitval(S)
            PRUN.train_all(S)
            PRUN.val_report(S)
            PRUN.write_outputs(S, args.out_dir)
        else:
            PRUN.restore_runs(S, args.run_dir)
            PRUN.predict_test(S)
            PRUN.write_outputs(S, args.run_dir)
    elif args.cmd == 'evaluate':
        from . import scoring as SC
        lock = _load_lock(args.lock)
        cfg = _resolve_config(args.config)
        run_dirs = {e: os.path.join(args.runs, C.run_tag_probe(e)) for e in C.PROBE_ENCODERS}
        out_dir = args.out_dir or os.path.join(args.runs, C.RUN_TAG_EVAL)
        res = SC.evaluate_runs(cfg, lock, run_dirs, out_dir, n_boot=args.n_boot, n_perm=args.n_perm,
                               check_pinned=bool(cfg.get('check_pinned', True)))
        for line in SC.summary_lines(res):
            print(line)
    return 0


if __name__ == '__main__':
    sys.exit(main())
