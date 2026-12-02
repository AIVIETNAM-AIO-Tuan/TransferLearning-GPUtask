# -*- coding: utf-8 -*-
"""Khoá Bước 3A (`phase3_protocol.lock.json`, schema r6_phase3_v1, §9.1) và cổng giữa hai lượt encoder của cặp:
  - make_reader_lock: dẫn chiếu hash khoá 2B (đã đối chiếu với khoá của lượt 89r6b) + ba đầu, recipe (= 2B), quy ước hiện thực, phép chẩn đoán,
    mã arre_spatial + mã vindr_bench.r6 lúc dựng. Hàm tất định: hai lượt cùng commit dựng ra cùng khoá.
  - verify_reader_lock: tự khớp hash + phần quy ước = cấu hình của gói hiện tại.
  - verify_reader_runs: trước khi so ba đầu, hai lượt phải cùng khoá 3A, đủ 3 đầu x 3 seed, hữu hạn, đủ 10 epoch, đầu TB epoch 6–10, cùng khởi tạo
    + thứ tự lô theo (đầu, seed) giữa encoder."""
import hashlib
import os

from vindr_bench.r6 import audit as AUD
from vindr_bench.r6 import config as C2
from vindr_bench.r6 import protocol2b as P2

from . import __version__
from . import config as C


class LockError(RuntimeError):
    """Khoá / lượt 3A không khớp -> không so."""


def code_sha256():
    '''sha256 trên mọi tệp .py của gói arre_spatial (tên tương đối + sha256 nội dung, CRLF -> LF) — cùng cách băm với audit.r6_code_sha256.'''
    pkg = os.path.dirname(os.path.abspath(__file__))
    ent = []
    for root, dirs, files in os.walk(pkg):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__')
        for f in sorted(files):
            if f.endswith('.py'):
                p = os.path.join(root, f)
                ent.append((os.path.relpath(p, pkg).replace(os.sep, '/'), hashlib.sha256(open(p, 'rb').read().replace(b'\r\n', b'\n')).hexdigest()))
    h = hashlib.sha256()
    for rel, dg in sorted(ent):
        h.update(f'{rel}:{dg}\n'.encode('utf-8'))
    return h.hexdigest()


def _payload(lock):
    return {k: v for k, v in lock.items() if k != 'lock_sha256'}


def spec_block():
    '''Phần quy ước 3A của khoá (không chứa mã / phiên bản) — so được giữa các phiên bản gói.'''
    return dict(
        schema_version=C.SCHEMA_VERSION, step=C.STEP,
        question='3A: dau doc co ngu canh cuc bo (H2) / phi tuyen cung dung luong (H1) co doc vi tri tot hon Linear(768,5) (H0) tren dac trung dong cung?',
        encoders=list(C.READER_ENCODERS), writeback_direction=f'AP50({C.WRITEBACK_PAIR[0]}) - AP50({C.WRITEBACK_PAIR[1]})',
        heads={h: dict(arch=C.HEAD_TEXT[h], role=C.HEAD_ROLE[h], n_params=C.EXPECTED_PARAMS[h], init=C.INIT_RULE[h]) for h in C.HEADS},
        input_mask_rule=C.INPUT_MASK_RULE, grid_layout=C.GRID_LAYOUT, conv_impl=C.CONV_IMPL,
        recipe=dict(C2.PROBE_RECIPE_2B, annotation_recipe=C.RECIPE, weight_decay_on=C.WEIGHT_DECAY_ON,
                    same_for_encoders='khoi tao + thu tu lo theo (dau, seed) trung giua encoder'),
        feature=dict(api='get_intermediate_layers(x, 1, return_class_token=False)[0] (patch tang cuoi sau LayerNorm cuoi)',
                     shape=[C.N_CELLS, C.FEATURE_DIM], autocast='bf16 tren CUDA (nhu 2B)', storage_dtype='float16', augment=False,
                     cache='trich lai trong phien bang ma 2B o commit ghim; H0 hoc lai tren CUNG kho voi H1 / H2'),
        split=dict(fit=C2.SPLIT_COUNTS['fit'], val=C2.SPLIT_COUNTS['val'], test_used=False,
                   val_role='so ba dau (phat trien) — test KHONG dung o 3A'),
        diagnostic=dict(iou_thresholds=list(C.IOU_THRS), primary_iou=C.PRIMARY_IOU, center_rule=C.CENTER_RULE, top1_rule=C.TOP1_RULE,
                        error_match_iou=C.ERROR_MATCH_IOU, operating_points=list(C.OPERATING_POINTS), size_buckets=list(C.SIZE_BUCKETS),
                        image_groups=list(C.IMAGE_GROUPS), oracle=C.ORACLE_RULE,
                        ignore='val: ignore singleton nhu bo cham 2B; test 89r6b: hop hoi chan, khong ignore',
                        test_role='bang test 89r6b = mo ta sau khi da xem ket qua 2B'),
        comparison=dict(stat='TB 3 seed cua hieu AP50 ghep cap theo seed tren val', pairs=['h1-h0', 'h2-h0', 'h2-h1'],
                        bootstrap=dict(unit='image_id', n_boot=C.N_BOOT, seed=C.BOOT_SEED, ci='phan vi 2,5 / 97,5', same_draws='moi encoder x dau x seed')),
    )


def make_reader_lock(probe_lock):
    '''Khoá 3A: dẫn chiếu khoá 2B (đã xác thực) + quy ước 3A + mã lúc dựng.'''
    lock_2b = P2.verify_probe_lock(probe_lock)
    payload = dict(spec_block(), package_version=__version__, code_sha256=code_sha256(), r6_code_sha256=AUD.r6_code_sha256(),
                   parent_lock=dict(sha256=lock_2b, schema_version=probe_lock['schema_version'], package_version=probe_lock.get('package_version'),
                                    code_sha256=probe_lock.get('code_sha256'), parent_2a_sha256=probe_lock['parent_lock']['sha256']),
                   split_fingerprints=probe_lock['split_fingerprints'])
    payload['lock_sha256'] = AUD.canonical_sha256(payload)
    return payload


def verify_reader_lock(lock, probe_lock=None):
    if AUD.canonical_sha256(_payload(lock)) != lock.get('lock_sha256'):
        raise LockError('khoa 3A: noi dung KHONG khop lock_sha256 -> DUNG')
    want = AUD.canonical_sha256(spec_block())
    got = AUD.canonical_sha256({k: lock.get(k) for k in spec_block()})
    if want != got:
        raise LockError('khoa 3A: quy uoc KHAC cau hinh cua goi hien tai -> DUNG')
    if probe_lock is not None and lock['parent_lock']['sha256'] != P2.verify_probe_lock(probe_lock):
        raise LockError('khoa 3A dan chieu khoa 2B KHAC -> DUNG')
    return lock['lock_sha256']


def verify_reader_runs(manifests, lock):
    '''manifests = {encoder: reader_manifest}. -> tóm tắt; lệch -> LockError.'''
    lock_sha = verify_reader_lock(lock)
    miss = [e for e in C.READER_ENCODERS if e not in manifests]
    if miss:
        raise LockError(f'thieu luot 3A cua {miss} -> chay 95a_doc_<encoder> truoc. DUNG')
    ref_init, ref_order = {}, {}
    for enc in C.READER_ENCODERS:
        m = manifests[enc]
        if m.get('encoder') != enc or m.get('lock_sha256') != lock_sha:
            raise LockError(f'{enc}: luot dung khoa 3A {str(m.get("lock_sha256"))[:12]} != {lock_sha[:12]} -> DUNG')
        want = {C.run_key(h, s) for h in C.HEADS for s in C.HEAD_SEEDS}
        if set(m.get('runs', {})) != want:
            raise LockError(f'{enc}: bo luot {sorted(m.get("runs", {}))} != {sorted(want)} -> DUNG')
        for rk, r in m['runs'].items():
            if not r.get('finite'):
                raise LockError(f'{enc}/{rk}: luot khong huu han -> DUNG')
            if list(r.get('avg_epochs') or []) != list(C.AVERAGE_EPOCHS) or len(r.get('epochs') or []) != C.EPOCHS:
                raise LockError(f'{enc}/{rk}: dau TB epoch {r.get("avg_epochs")} / {len(r.get("epochs") or [])} epoch != {list(C.AVERAGE_EPOCHS)} / {C.EPOCHS} -> DUNG')
            if int(r.get('n_params', -1)) != C.EXPECTED_PARAMS[r['head']]:
                raise LockError(f'{enc}/{rk}: {r.get("n_params")} tham so != {C.EXPECTED_PARAMS[r["head"]]} -> DUNG')
            k = (r['head'], int(r['seed']))
            for ref, key in ((ref_init, 'init_sha256'), (ref_order, 'order_sha256')):
                if ref.setdefault(k, r[key]) != r[key]:
                    raise LockError(f'{enc}/{rk}: {key} khac encoder khac o {k} (khoi tao / thu tu lo phai trung) -> DUNG')
    return dict(lock_sha256=lock_sha, encoders=list(C.READER_ENCODERS),
                init_sha256={f'{h}_s{s}': v for (h, s), v in sorted(ref_init.items())},
                order_sha256={f'{h}_s{s}': v for (h, s), v in sorted(ref_order.items())})
