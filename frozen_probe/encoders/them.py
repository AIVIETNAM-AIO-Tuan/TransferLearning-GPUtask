# -*- coding: utf-8 -*-
"""Hàng THÊM cho phép kiểm ít nhãn VinDr (docs/PLAN_92_TONG_QUAT_LUONG_VUNG.md §16; PLAN_90 §13.10a bước 2; Tuấn 02/12 "cứ cho tôi dựng (VinDr cho (2) s43
và ArrE s43) trước"): hai hàng seed 43 còn thiếu ở cột VinDr của Bảng III.

  vt_mot_chieu_s43  (2) trong encoder, chỉ đọc — lượt 78x `r78x_J_v3b_dp_ema_vt_mot_chieu_s43`, EMA ep4 (`rs_J_bert_dong_ep4.pt`) + `backbone_ft.pt`.
                    md5 = output `78r_dac_trung_vt_mot_chieu_s43` (02/12) = output Phần 2 của lượt huấn luyện. Lớp bọc = vt_s43 (lớp bọc s42 của vindr_bench,
                    đăng ký tạm) với bảng VT_ROWS; cổng seed 43 = cổng C2b của 78r (run của backbone_ft.pt + cfg_d4['ghep_cap'] = J v3b s43).
  b_s43             ArrE s43 = lượt chạy lại B s43 (07–08/11, gói nhanh_c, module 84) `stage4_nb84/r84x_B_s43`, EMA ep5 (`rs_J_bert_dong_ep5.pt`, như
                    ArrE s42) + `backbone_ft.pt`. md5 = output `87c_k3_vindr_B_s43` (đối chiếu "nguồn Phần 2 (ep5)" = backbone của đầu đọc ArrE s43).
                    Lớp bọc = vindr_bench.encoders.b (ArrE s42) NGUYÊN VẸN: trong khối with đặt TẠM spec 'b' = spec s43 (thư mục / md5; kích thước không
                    ghim, như 5 hàng Việc B) và b.RUN = 'r84x_B_s43', ra khỏi khối (kể cả khi lỗi) trả lại. Mọi cổng của lớp bọc giữ nguyên (run, luot B1,
                    ep, cfg_o skip7, R / tầng / g / rho, nạp chặt, lệch RAD-DINO gốc). Cổng thêm: run của backbone_ft.pt = lượt s43 (đọc trước khi dựng).
                    GIẢ ĐỊNH (chưa kiểm trên tệp thật): run = 'r84x_B_s43', luot = 'B1', ep = 4 (tên tệp ep5) — sai thì cổng dừng TRƯỚC khi trích.

md5 ở đây là md5 checkpoint của ta (không phải mã ảnh); tools/publish.py chỉ cho chuỗi 32 hex khi nó thuộc PINS. Không chứa ID Drive."""
import contextlib
import dataclasses

from . import vt_s43 as VS

GHEP_CAP_J43 = ('stage4_nb78x', 'r78x_J_v3b_s43')
VT_ROWS = {
    'vt_mot_chieu_s43': dict(base='vt_mot_chieu', run='r78x_J_v3b_dp_ema_vt_mot_chieu_s43', file_md5='a6eccc4eabdba57a1041a54ba171ae89',
                             cfg_md5='da38ec307fae7de5b9bddb81445b179a', ghep_cap=GHEP_CAP_J43),
}
B_RUN42 = 'r78x_J_v3b_dp_ema_v2_skip7_s42'               # = vindr_bench.encoders.b.RUN @ c81af62 (bộ kiểm đối chiếu)
B_ROWS = {
    'b_s43': dict(base='b', run='r84x_B_s43', drive_dir='cxrlt_2024/stage4_nb84/r84x_B_s43', file_md5='fd066adff1fe799552edeb533db546fa',
                  cfg_md5='b7cbf076219996f4d9fd2b109945f175'),
}
ROWS = tuple(VT_ROWS) + tuple(B_ROWS)
KIND = {**{r: 'vt' for r in VT_ROWS}, **{r: 'b' for r in B_ROWS}}
BASE = {**{r: v['base'] for r, v in VT_ROWS.items()}, **{r: v['base'] for r, v in B_ROWS.items()}}
RUN = {**{r: v['run'] for r, v in VT_ROWS.items()}, **{r: v['run'] for r, v in B_ROWS.items()}}
PINS = frozenset(m for t in (VT_ROWS, B_ROWS) for r in t.values() for m in (r['file_md5'], r['cfg_md5']))
assert len(ROWS) == len(set(ROWS)) == 2 and len(PINS) == 4 and all(v.endswith('_s43') for v in RUN.values())
assert not set(ROWS) & set(VS.S43), 'hang them trung ten hang s43 cu -> DUNG'


def b_spec(name, file_md5=None, cfg_md5=None):
    '''EncoderSpec của hàng ArrE s43 = spec 'b' (ArrE s42) của vindr_bench đổi tên hàng / thư mục / md5; kích thước không ghim (md5 đủ định danh).
       file_md5 / cfg_md5 khác None: CHỈ bộ kiểm (tệp giả).'''
    from vindr_bench.encoders import spec as SP
    r = B_ROWS[name]
    s = SP.SPECS[r['base']]
    assert s.name == 'b' and s.drive_dir.endswith('/' + B_RUN42) and [n for n, _, _ in s.extra_files] == ['backbone_ft.pt'], (
        f"spec 'b' cua vindr_bench KHAC ArrE s42 da trich o 92a ({s.drive_dir}) -> DUNG")
    return dataclasses.replace(
        s, name=name, title='ArrE (s43)', drive_dir=r['drive_dir'], file_md5=file_md5 or r['file_md5'], file_size=None,
        extra_files=(('backbone_ft.pt', cfg_md5 or r['cfg_md5'], None),),
        weights=f"checkpoint của ta: lượt {r['run']} (B s43 chạy lại 07–08/11, gói nhanh_c) ep5 — rs_J_bert_dong_ep5.pt + backbone_ft.pt trên {r['drive_dir']}",
        source_checked=s.source_checked + '; ArrE s43 (02/12): cung lop boc b, tep s43 = tep 87c da doc (md5), cong run cua frozen_probe',
        notes=s.notes + ' | hang ArrE SEED 43 (PLAN_92 16)')


@contextlib.contextmanager
def registered_b(name, file_md5=None, cfg_md5=None):
    '''Đặt TẠM spec 'b' = spec s43 và b.RUN = lượt s43 trong khối with (lớp bọc B đọc SPECS['b'] và b.RUN lúc dựng); ra khỏi khối (kể cả khi lỗi) -> trả
       lại spec / RUN cũ, sổ đăng ký của vindr_bench như trước. -> spec s43.'''
    from vindr_bench.encoders import b as BM
    from vindr_bench.encoders import spec as SP
    assert name in B_ROWS, f'{name}: khong phai hang ArrE them {tuple(B_ROWS)} -> DUNG'
    assert BM.SPECS is SP.SPECS and BM.RUN == B_RUN42 and SP.SPECS['b'].name == 'b', (
        f"vindr_bench.encoders.b dang o trang thai khac goc (RUN {BM.RUN}, spec {SP.SPECS['b'].name}) -> DUNG")
    s0, run0 = SP.SPECS['b'], BM.RUN
    sp = b_spec(name, file_md5, cfg_md5)
    SP.SPECS['b'], BM.RUN = sp, B_ROWS[name]['run']
    try:
        yield sp
    finally:
        SP.SPECS['b'], BM.RUN = s0, run0


def b_gate(name, sp, cfg_path=None):
    '''Cổng thêm của hàng ArrE s43 (đọc backbone_ft.pt TRƯỚC khi dựng): run = lượt s43. Ghi lại (không làm cổng) các trường ghép cặp / seed nếu có.
       -> dict(dat, run, nguon, can, ghi_them) — số đo trong tiến trình, không gán hằng.'''
    from vindr_bench.checks import safe_load
    from vindr_bench.encoders import files
    r = B_ROWS[name]
    cfg_path = cfg_path or files.weights_path(sp, 'backbone_ft.pt')
    extra = {n: (m, z) for n, m, z in sp.extra_files}
    cfj, _ = safe_load.load_checkpoint(cfg_path, expect_md5=extra['backbone_ft.pt'][0], expect_size=extra['backbone_ft.pt'][1], allow=('torch_version',))
    d4 = cfj.get('cfg_d4') if isinstance(cfj.get('cfg_d4'), dict) else {}
    ghi = {k: (list(v) if isinstance(v, tuple) else v) for k, v in d4.items() if k in ('ghep_cap', 'seed', 'ten', 'trong_so')}
    ghi.update({k: cfj.get(k) for k in ('seed', 'luot_79a') if k in cfj})
    run = cfj.get('run')
    del cfj
    return dict(dat=bool(run == r['run']), run=run, nguon="backbone_ft.pt: run", can=dict(run=r['run']), ghi_them=ghi)


def build(name, path=None, cfg_path=None, file_md5=None, cfg_md5=None, **kw):
    '''-> lớp bọc vindr_bench ở eval(), CPU, của hàng thêm; nap['dat'] = cổng của vindr_bench VÀ cổng thêm (nap['cong_them']).
       vt: = vt_s43.build với bảng VT_ROWS. b: = vindr_bench.encoders.b.build(**kw) (tham số mặc định = đường 92a đã trích ArrE s42) trong registered_b.
       Cổng thêm trượt -> dừng TRƯỚC khi dựng mô hình.'''
    assert name in ROWS, f'{name}: khong phai hang them {ROWS} -> DUNG'
    if KIND[name] == 'vt':
        enc = VS.build(name, path=path, cfg_path=cfg_path, file_md5=file_md5, cfg_md5=cfg_md5, table=VT_ROWS, **kw)
        enc.nap['cong_them'] = enc.nap['cong_seed43']
    else:
        from vindr_bench.encoders import b as BM
        with registered_b(name, file_md5, cfg_md5) as sp:
            gate = b_gate(name, sp, cfg_path)
            assert gate['dat'], f"{name}: cong run TRUOT (backbone_ft.pt: run {gate['run']} KHAC {gate['can']['run']}) -> DUNG"
            enc = BM.build(path=path, cfg_path=cfg_path, **kw)
        assert enc.nap is not None and enc.spec.name == name
        enc.nap.update(encoder=name, cong_them=gate, hang_s42=BASE[name], nguon_luot=f"{B_ROWS[name]['drive_dir']} (ep5, trong so EMA)")
        enc.nap['dat'] = bool(enc.nap['dat'] and gate['dat'])
    return enc
