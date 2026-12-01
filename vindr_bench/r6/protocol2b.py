# -*- coding: utf-8 -*-
"""Khoá giao thức Bước 2B (`probe_protocol.lock.json`, §2C.5) và các cổng xác thực giữa khoá 2A, khoá 2B và các lượt encoder:
  - verify_parent_lock: khoá 2A tự khớp hash, đã kiểm toán xong, phán quyết DỰNG, đúng kho / lưới / lớp / ngưỡng gộp của cấu hình hiện tại.
  - make_probe_lock: dẫn chiếu hash khoá 2A gốc + mọi trường recipe 2B (thay luật chọn epoch theo AP50 val của khoá 2A) + mã r6.
  - verify_runs: trước khi chấm test, mọi lượt phải cùng khoá 2B, cùng vân tay tách / khoá test, cùng khởi tạo + thứ tự lô theo seed, đủ recipe.
Khoá 2B được dựng TRƯỚC khi trích đặc trưng test ở mỗi lượt; lượt chấm CPU mở hộp test sau cùng."""
from .. import __version__
from . import audit as AUD
from . import config as C


class LockError(RuntimeError):
    """Khoá 2A / 2B / lượt không khớp -> không học / không chấm."""


def _payload(lock):
    return {k: v for k, v in lock.items() if k != 'lock_sha256'}


def verify_parent_lock(lock):
    '''Khoá 2A (`vindr_protocol.lock.json`) hợp lệ cho 2B -> hash của nó. Thiếu kết quả kiểm toán / không DỰNG / hash lệch -> LockError.'''
    if not isinstance(lock, dict) or 'lock_sha256' not in lock:
        raise LockError('khoa 2A thieu lock_sha256 -> DUNG')
    if AUD.canonical_sha256(_payload(lock)) != lock['lock_sha256']:
        raise LockError('khoa 2A: noi dung KHONG khop lock_sha256 (bi sua?) -> DUNG')
    if lock.get('schema_version') != C.SCHEMA_VERSION:
        raise LockError(f"khoa 2A schema {lock.get('schema_version')!r} != {C.SCHEMA_VERSION!r} -> DUNG")
    if lock.get('audit_completed') is not True or not lock.get('audit_primary_summary'):
        raise LockError('khoa 2A thieu ket qua kiem toan (audit_completed / audit_primary_summary) -> 2B khong duoc hoc. DUNG')
    if lock.get('audit_verdict') != 'DỰNG':
        raise LockError(f"khoa 2A phan quyet {lock.get('audit_verdict')!r} (can DỰNG) -> DUNG")
    want = dict(store=C.STORE, image_size=C.SIZE, letterbox_mid_size=C.MID_SIZE, patch_size=C.PATCH, grid_size=C.GRID, primary_class=C.PRIMARY_CLASS)
    bad = {k: (lock.get(k), v) for k, v in want.items() if lock.get(k) != v}
    if bad or abs(float(lock['fusion_rule']['iou_threshold_main']) - C.FUSION_IOU_MAIN) > 1e-12:
        raise LockError(f'khoa 2A khac cau hinh hien tai {bad} -> DUNG')
    return lock['lock_sha256']


def recipe_block():
    '''Phần recipe 2B của khoá (không chứa mã / phiên bản) — so được giữa các phiên bản gói.'''
    return dict(
        schema_version=C.SCHEMA_VERSION_2B,
        evaluator_version=C.EVALUATOR_VERSION,
        encoders=list(C.PROBE_ENCODERS),
        primary_comparison=list(C.PRIMARY_PAIR),
        primary_stat=C.PRIMARY_STAT,
        primary_stat_definition=('mean_s [AP50(vt_b4v2, consensus, s) - AP50(vt_mot_chieu, consensus, s)], s = 42 / 43 / 44; '
                                 'bootstrap ghep cap cung bo anh test cho moi seed va ca hai encoder, tinh lai AP moi lan'),
        feature=dict(api='get_intermediate_layers(x, 1, return_class_token=False)[0]', shape=[C.N_CELLS, C.FEATURE_DIM],
                     transform='bien doi danh gia cua ma CheXFound (Resize + CenterCrop 518, min-max, chuan hoa ImageNet) -> lop boc doi sang chuan hoa goc',
                     autocast='bf16 tren CUDA (nhu Ver2)', storage_dtype='float16', augment=False, encoder_state='eval, dong cung, no_grad'),
        recipe=dict(C.PROBE_RECIPE_2B),
        supersedes_parent_field='probe_spec.recipe.selection_rule (max_val_ap50_earliest_epoch_on_tie)',
        annotation_recipes={
            C.RECIPE_CONSENSUS: dict(role='nhanh chinh (moi encoder)', targets=('o >= 2 bac si (complete-linkage IoU 0,30, trung vi toa do); '
                                                                               'ignore cuc bo quanh singleton nhu khoa 2A')),
            C.RECIPE_PER_READER: dict(role='nhanh do nhay (chi cap chinh)', encoders=list(C.PER_READER_ENCODERS),
                                      targets=('moi phim 3 ban dich theo 3 bac si (khe = rad_id tang dan); moi ban = hop Nodule/Mass cua dung bac si '
                                               '(bo dong trung tuyet doi), khong ignore; loss = trung binh deu 3 loss truoc backward; pos_weight dem tren '
                                               'dich tung bac si cua fit')),
        },
        val=dict(role=C.VAL_ROLE, per_epoch=['train_loss', 'val_loss', 'val_ap50_ignore_on', 'val_ap50_ignore_off', 'val_recall_at_1fp'],
                 final_head=['ap50_ignore_on', 'ap50_ignore_off', 'ap75', 'n_ignored_detections', 'n_images_with_ignored_detections']),
        test=dict(images=C.SPLIT_COUNTS['test'], ground_truth='hop hoi chan chinh thuc annotations_test.csv (giu nguyen, khong gop, khong ignore)',
                  recipes_scored=list(C.RECIPES), metric_primary='AP50 (101 moc, score group)',
                  metrics_descriptive=['AP75', 'recall tai 1 FP/phim', 'recall theo 3 nhom canh ngan (< 1, 1-2, >= 2 patch)']),
        bootstrap=dict(cluster_unit='image_id', n_boot=C.N_BOOT, seed=C.BOOT_SEED, paired='cung bo anh rut cho moi seed va moi encoder',
                       duplicate_draw_rule='distinct_temp_image_id_per_draw_recompute_ap', ci='phan vi 2,5 / 97,5'),
        swap_control=dict(n_permutations=C.SWAP_N_PERM, seed=C.SWAP_SEED, aspect_bins=f'{C.SWAP_N_BINS} nhom theo phan vi W/H cua fit, gop bien trung',
                          permutation='trong tung nhom test >= 2 phim: xao theo seed roi dich vong k in [1, n-1] (khong phim nao giu du doan cua chinh no); '
                                      'nhom 1 phim giu co dinh va dem',
                          box_mapping='toa do tuong doi trong khung anh that cua phim cho -> khung anh that cua phim nhan; giu score',
                          uses='chi kich thuoc anh + seed; khong dung GT hay trang thai benh', same_for='moi encoder, recipe, seed head'),
        decode=dict(nms_iou=C.NMS_IOU, max_dets_per_image=C.MAX_DETS_PER_IMAGE, candidate_rule='positive_intersection_area_with_valid_letterbox_frame',
                    tie_break_in_image='row_major_cell_id', implementation='decode_and_nms_fast (= decode_and_nms tung bit, NMS dung khi du 100 hop)'),
    )


def make_probe_lock(parent_lock, code_sha):
    '''Khoá 2B: dẫn chiếu hash khoá 2A gốc + recipe 2B + mã r6 lúc dựng. Hàm tất định: mọi lượt cùng commit dựng ra cùng một khoá.'''
    parent_sha = verify_parent_lock(parent_lock)
    payload = dict(recipe_block(),
                   package_version=__version__, code_sha256=str(code_sha),
                   parent_lock=dict(sha256=parent_sha, schema_version=parent_lock['schema_version'], audit_verdict=parent_lock['audit_verdict'],
                                    package_version=parent_lock.get('package_version'), code_sha256=parent_lock.get('code_sha256')),
                   split_fingerprints=parent_lock['split_fingerprints'],
                   audit_primary_summary=parent_lock['audit_primary_summary'])
    payload['lock_sha256'] = AUD.canonical_sha256(payload)
    return payload


def verify_probe_lock(lock, parent_lock=None):
    '''Khoá 2B tự khớp hash + phần recipe = cấu hình hiện tại (cho phép mã khác: lượt chấm có thể chạy ở commit sau) -> hash.'''
    if AUD.canonical_sha256(_payload(lock)) != lock.get('lock_sha256'):
        raise LockError('khoa 2B: noi dung KHONG khop lock_sha256 -> DUNG')
    want = AUD.canonical_sha256(recipe_block())
    got = AUD.canonical_sha256({k: lock.get(k) for k in recipe_block()})
    if want != got:
        raise LockError('khoa 2B: recipe KHAC cau hinh cua goi hien tai -> DUNG (khong cham lai theo recipe khac)')
    if parent_lock is not None and lock['parent_lock']['sha256'] != verify_parent_lock(parent_lock):
        raise LockError('khoa 2B dan chieu khoa 2A KHAC -> DUNG')
    return lock['lock_sha256']


def verify_runs(manifests, probe_lock):
    '''manifests = {encoder: probe_manifest}. Đủ 5 encoder, cùng khoá 2B, cùng vân tay / khoá test, đủ recipe x seed, khởi tạo + thứ tự lô trùng
       giữa encoder theo từng seed, mọi lượt hữu hạn -> dict tóm tắt; lệch -> LockError.'''
    lock_sha = verify_probe_lock(probe_lock)
    miss = [e for e in C.PROBE_ENCODERS if e not in manifests]
    if miss:
        raise LockError(f'thieu luot encoder {miss} -> chua cham duoc. DUNG')
    ref_init, ref_order = {}, {}
    test_md5 = set()
    for enc in C.PROBE_ENCODERS:
        m = manifests[enc]
        if m.get('encoder') != enc or m.get('probe_lock_sha256') != lock_sha:
            raise LockError(f'{enc}: luot dung khoa 2B {str(m.get("probe_lock_sha256"))[:12]} != {lock_sha[:12]} -> DUNG')
        if AUD.canonical_sha256(m.get('split_fingerprints')) != AUD.canonical_sha256(probe_lock['split_fingerprints']):
            raise LockError(f'{enc}: van tay tach khac khoa -> DUNG')
        test_md5.add(m.get('test_md5_khoa'))
        want = {C.run_key(r, s) for r in C.recipes_for(enc) for s in C.HEAD_SEEDS}
        if set(m.get('runs', {})) != want:
            raise LockError(f'{enc}: bo luot {sorted(m.get("runs", {}))} != {sorted(want)} -> DUNG')
        for rk, r in m['runs'].items():
            if not r.get('finite') or not r.get('test_predicted'):
                raise LockError(f'{enc}/{rk}: luot khong huu han hoac chua du doan test -> DUNG')
            if list(r.get('avg_epochs') or []) != list(C.AVERAGE_EPOCHS) or len(r.get('epochs') or []) != C.EPOCHS_2B:
                raise LockError(f'{enc}/{rk}: head TB epoch {r.get("avg_epochs")} / {len(r.get("epochs") or [])} epoch != '
                                f'{list(C.AVERAGE_EPOCHS)} / {C.EPOCHS_2B} -> DUNG')
            s = int(r['seed'])
            for ref, key in ((ref_init, 'init_sha256'), (ref_order, 'order_sha256')):
                if ref.setdefault(s, r[key]) != r[key]:
                    raise LockError(f'{enc}/{rk}: {key} khac encoder khac o seed {s} (khoi tao / thu tu lo phai trung) -> DUNG')
    if len(test_md5) != 1:
        raise LockError('cac luot du doan tren tap khoa test KHAC nhau -> DUNG')
    return dict(probe_lock_sha256=lock_sha, encoders=list(C.PROBE_ENCODERS), test_md5_khoa=test_md5.pop(),
                init_sha256_by_seed={str(k): v for k, v in sorted(ref_init.items())},
                order_sha256_by_seed={str(k): v for k, v in sorted(ref_order.items())})
