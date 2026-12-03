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


# ================================================================================================================================================
# Bước 3B / 3C — khoá theo hàng x seed thích nghi (§9.1). Phần CHUNG (đặc tả + mã + khoá 2B) băm riêng: mọi hàng / seed của cùng nhóm phải trùng.
# ================================================================================================================================================

def source_block():
    '''Checkpoint nguồn chung của mọi hàng (§4.1): registry 89 (tên tệp + md5 ghim) + run / epoch + hệ số ghi / trần của checkpoint.'''
    from vindr_bench.encoders import SPECS
    from vindr_bench.encoders import vt as VT
    sp = SPECS[C.SOURCE_ENCODER]
    assert VT.ROWS[C.SOURCE_ENCODER]['run'] == C.SOURCE_RUN and VT.EPOCH == C.SOURCE_EPOCH, (VT.ROWS[C.SOURCE_ENCODER], VT.EPOCH)
    return dict(encoder=sp.name, run=C.SOURCE_RUN, epoch=C.SOURCE_EPOCH, weights='EMA', drive_dir=sp.drive_dir,
                files=[[sp.drive_file, sp.file_md5]] + [[f, m] for f, m, _ in sp.extra_files], write_gain=VT.EXPECT_GHI['g'], write_cap_rho=VT.EXPECT_GHI['rho'],
                region_layers=list(C.UNFROZEN_BLOCKS))


def adapt_spec_block():
    '''Quy ước 3B / 3C chung mọi hàng (không chứa mã / phiên bản).'''
    return dict(
        schema_version=C.SCHEMA_VERSION, step=C.STEP_ADAPT,
        question=('3B: supervision vi tri (loss patch + gate) tren patch export co di vao dac trung dong cung khong (B - D); dung ghi nguoc trong pipeline thich '
                  'nghi (B - A). 3C: gate bang chung phan bo cap nhat theo vi tri co loi hon ghi thuong cung supervision (C - B, phep so chinh)'),
        source=source_block(),
        arms={a: dict(step=C.ARM_STEP[a], name=C.ARM_NAME[a], write_mode=C.WRITE_MODE[a], lambda_patch=C.LAMBDAS[a][0], lambda_gate=C.LAMBDAS[a][1],
                      text=C.ARM_TEXT[a]) for a in C.ARMS},
        schedule=dict(epochs=C.ADAPT_EPOCHS, frozen_epochs=list(C.FROZEN_EPOCHS), unfrozen=dict(blocks=list(C.UNFROZEN_BLOCKS), layernorm=True, region_stream=True),
                      lr_encoder=C.LR_ENCODER, lr_heads=C.LR_HEADS, weight_decay=C.ADAPT_WEIGHT_DECAY, betas=list(C.ADAPT_BETAS), eps=C.ADAPT_EPS,
                      batch=C.ADAPT_BATCH, clip_norm=C.CLIP_NORM, ramp_epochs=list(C.RAMP_EPOCHS), u_infer=C.U_INFER, export_epoch=C.EXPORT_EPOCH,
                      augment=False, encoder_mode='eval (dropout / drop-path tat)', expected_trainable=dict(C.EXPECTED_TRAINABLE)),
        gate=dict(formula='logit[p] = dot(W_h LN(h_pre[p]), e) / sqrt(64) + b; g = sigmoid(logit); chung 4 tang 8-11', dim=C.GATE_DIM,
                  gamma='gamma_p(t) = 1 - u(t) + u(t) g_p (chi hang C); patch residual x gamma TRUOC tran; CLS giu truoc tran; tran rho tren toan residual moi',
                  thresholds_descriptive=list(C.GATE_THRESHOLDS), modes=list(C.GATE_MODES)),
        heads=dict(p0='Linear(768,5) tren patch export (dau phu luc thich nghi, luu rieng)', image='Linear(768,1) tren CLS export'),
        measurement=dict(heads=list(C.MEASURE_HEADS), seeds=list(C.HEAD_SEEDS), recipe=dict(C2.PROBE_RECIPE_2B, annotation_recipe=C.RECIPE),
                         epochs=C.EPOCHS, average_epochs=list(C.AVERAGE_EPOCHS), primary='H0 moi (AP50 val, ignore singleton bat)',
                         feature='get_intermediate_layers(x, 1, return_class_token=False)[0] cua encoder export (u = 1), autocast bf16 tren CUDA, luu float16'),
        split=dict(fit=C2.SPLIT_COUNTS['fit'], val=C2.SPLIT_COUNTS['val'], test_used=False, val_role='phat trien (khong chon gi); test chua dung o pilot 3B / 3C'),
        comparison=dict(main='H0(C) - H0(B)', supplementary=['H0(B) - H0(A)', 'H0(B) - H0(D)', 'cung cac hieu duoi H2'], secondary='P0(C) - P0(B)',
                        start_points='A0 (tat ghi nguoc) / B0 (95a_doc_vt_b4v2) truoc thich nghi',
                        bootstrap=dict(unit='image_id', n_boot=C.N_BOOT, seed=C.BOOT_SEED, ci='phan vi 2,5 / 97,5', same_draws='moi hang x seed x dau')),
        seeds=dict(adapt=list(C.ADAPT_SEEDS), pilot=C.PILOT_SEED, init_seed='100 x seed thich nghi + phan (gate 1, P0 2, dau anh 3)'),
        conventions=dict(C.ADAPT_CONVENTIONS),
    )


def make_adapt_lock(probe_lock, arm, seed):
    '''Khoá một lượt thích nghi: phần chung (đặc tả + mã + khoá 2B, common_sha256) + hàng + seed.'''
    assert arm in C.ARMS and int(seed) in C.ADAPT_SEEDS, (arm, seed)
    lock_2b = P2.verify_probe_lock(probe_lock)
    common = dict(adapt_spec_block(), package_version=__version__, code_sha256=code_sha256(), r6_code_sha256=AUD.r6_code_sha256(),
                  parent_lock=dict(sha256=lock_2b, schema_version=probe_lock['schema_version'], package_version=probe_lock.get('package_version'),
                                   code_sha256=probe_lock.get('code_sha256'), parent_2a_sha256=probe_lock['parent_lock']['sha256']),
                  split_fingerprints=probe_lock['split_fingerprints'])
    payload = dict(common, common_sha256=AUD.canonical_sha256(common), arm=arm, seed=int(seed))
    payload['lock_sha256'] = AUD.canonical_sha256(payload)
    return payload


def verify_adapt_lock(lock, probe_lock=None):
    if AUD.canonical_sha256(_payload(lock)) != lock.get('lock_sha256'):
        raise LockError('khoa 3B/3C: noi dung KHONG khop lock_sha256 -> DUNG')
    common = {k: v for k, v in lock.items() if k not in ('lock_sha256', 'common_sha256', 'arm', 'seed')}
    if AUD.canonical_sha256(common) != lock.get('common_sha256'):
        raise LockError('khoa 3B/3C: phan chung KHONG khop common_sha256 -> DUNG')
    if AUD.canonical_sha256({k: lock.get(k) for k in adapt_spec_block()}) != AUD.canonical_sha256(adapt_spec_block()):
        raise LockError('khoa 3B/3C: quy uoc KHAC cau hinh cua goi hien tai -> DUNG')
    if lock.get('arm') not in C.ARMS or int(lock.get('seed', -1)) not in C.ADAPT_SEEDS:
        raise LockError(f"khoa 3B/3C: hang {lock.get('arm')} / seed {lock.get('seed')} ngoai dac ta -> DUNG")
    if probe_lock is not None and lock['parent_lock']['sha256'] != P2.verify_probe_lock(probe_lock):
        raise LockError('khoa 3B/3C dan chieu khoa 2B KHAC -> DUNG')
    return lock['lock_sha256']


def verify_adapt_runs(runs):
    '''runs = {(hàng, seed): dict(lock, manifest)}. Cổng trước khi so: cùng phần chung (common_sha256), khoá từng lượt hợp lệ + khớp manifest,
       đủ 6 epoch + export epoch 6, phép đo đủ H0 / H2 x 3 seed đầu hữu hạn (TB epoch 6–10), vân tay khởi tạo TRÙNG giữa các hàng cùng seed (§9.1),
       khởi tạo / thứ tự lô đầu đo trùng giữa mọi lượt. -> tóm tắt.'''
    if not runs:
        raise LockError('khong co luot thich nghi nao -> DUNG')
    commons = {r['lock'].get('common_sha256') for r in runs.values()}
    if len(commons) != 1:
        raise LockError(f'cac luot thich nghi dung {len(commons)} phan chung KHAC nhau (dac ta / ma / khoa 2B) -> DUNG')
    fp_by_seed, init_ref, order_ref = {}, {}, {}
    for (arm, seed), r in sorted(runs.items()):
        lock, man = r['lock'], r['manifest']
        sha = verify_adapt_lock(lock)
        if (lock['arm'], int(lock['seed'])) != (arm, int(seed)) or man.get('lock_sha256') != sha or (man.get('arm'), man.get('seed')) != (arm, int(seed)):
            raise LockError(f'{arm} s{seed}: khoa / manifest lech hang, seed hoac lock_sha256 -> DUNG')
        if int(man.get('epoch_done', -1)) != C.ADAPT_EPOCHS or int((man.get('export') or {}).get('epoch', -1)) != C.EXPORT_EPOCH:
            raise LockError(f"{arm} s{seed}: {man.get('epoch_done')} epoch / export epoch {(man.get('export') or {}).get('epoch')} != {C.ADAPT_EPOCHS} -> DUNG")
        want = {f'sau-{C.run_key(h, s)}' for h in C.MEASURE_HEADS for s in C.HEAD_SEEDS}
        got = set((man.get('measurement') or {}).get('runs') or {})
        if not want <= got:
            raise LockError(f'{arm} s{seed}: thieu luot do {sorted(want - got)} -> DUNG')
        for k, m in man['measurement']['runs'].items():
            if not m.get('finite') or list(m.get('avg_epochs') or []) != list(C.AVERAGE_EPOCHS):
                raise LockError(f'{arm} s{seed}/{k}: luot do khong huu han / dau TB {m.get("avg_epochs")} -> DUNG')
            hk = (m['head'], int(m['seed']))
            for ref, key in ((init_ref, 'init_sha256'), (order_ref, 'order_sha256')):
                if ref.setdefault(hk, m[key]) != m[key]:
                    raise LockError(f'{arm} s{seed}/{k}: {key} khac luot khac o {hk} -> DUNG')
        fp = man.get('init_fingerprints') or {}
        ref = fp_by_seed.setdefault(int(seed), fp)
        if fp != ref or not fp:
            raise LockError(f'{arm} s{seed}: van tay khoi tao (backbone / luong / gate / P0 / dau anh) KHAC hang khac cung seed -> DUNG (§9.1)')
        pc = man.get('param_counts') or {}
        exp = dict(C.EXPECTED_TRAINABLE)
        if any(int(pc.get(k, -1)) != v for k, v in exp.items()):
            raise LockError(f'{arm} s{seed}: so tham so {pc} != {exp} -> DUNG')
    return dict(common_sha256=next(iter(commons)), runs=sorted(f'{a}_s{s}' for a, s in runs), init_fingerprints={str(k): v for k, v in fp_by_seed.items()},
                head_init_sha256={f'{h}_s{s}': v for (h, s), v in sorted(init_ref.items())},
                head_order_sha256={f'{h}_s{s}': v for (h, s), v in sorted(order_ref.items())})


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
