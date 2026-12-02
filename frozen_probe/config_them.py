# -*- coding: utf-8 -*-
"""Hằng số của bước VinDr cho hai hàng THÊM (2) s43 + ArrE s43 (docs/PLAN_92_TONG_QUAT_LUONG_VUNG.md §16; Tuấn 02/12). Giao thức = PLAN_92 §11 NGUYÊN VẸN
(mọi hằng dữ liệu / lần rút / đầu đọc lấy từ config.py, KHÔNG chép lại). Bước này CHỈ lưu dự đoán test float32 (khoá + định dạng tệp = 94c), KHÔNG chấm:
chấm ở đợt đọc test duy nhất (94b / 94e phần 2, cùng các hàng s44). KHÔNG chứa ID Drive."""
from . import config as C
from .encoders.them import BASE, ROWS

FOLDER = C.FOLDER
RUN_TAGS = dict(trich='r92h_trich_dac_trung_vindr_them', du_doan='r92i_du_doan_vindr_them')
NOTEBOOKS = dict(trich='92h_trich_dac_trung_vindr_them', du_doan='92i_du_doan_vindr_them')
SOURCE_S42 = dict(trich=C.RUN_TAGS['trich'], it_nhan=C.RUN_TAGS['it_nhan'])              # 92a (đặc trưng s42) / 92b (md5 lần rút)
SOURCE_94C = ('stage4_nb94', 'r94c_du_doan_s42', 'du_doan_f32_s42')                        # 94c s42: dự đoán float32 của 8 hàng 92a (cổng tái lập)
PRED_FILE = 'du_doan_f32_them'                                                             # du_doan_f32_them_<t>.npz (khoá = 94c: hàng|đặc trưng|cấu hình|f..|lần rút)

CODE = {'vt_mot_chieu_s43': '(2) s43', 'b_s43': 'ArrE s43'}
TEXT = {'vt_mot_chieu_s43': '(2) luong vung trong encoder, chi doc (s43, EMA ep4)',
        'b_s43': 'ArrE (cong thuc B, s43 chay lai 08/11, ep5, co duong o cat)'}
assert set(CODE) == set(TEXT) == set(ROWS) and set(BASE.values()) <= set(C.ROWS)

FEATURES, PRIMARY_FEATURE = C.FEATURES, C.PRIMARY_FEATURE
PROBES, FRACTIONS, N_DRAWS = C.PROBES, C.FRACTIONS, C.N_DRAWS
# Cổng tái lập KHÔNG cần nhãn test: hai hàng s42 cùng vị trí (BASE) tính lại từ đặc trưng 92a ở các cấu hình rẻ, so với dự đoán float32 của 94c s42 cùng khoá
REPRO_ROWS = tuple(BASE[r] for r in ROWS)                                                  # ('vt_mot_chieu', 'b')
REPRO = (('knn', 0.01), ('knn', 0.10), ('knn', 1.0), ('logistic', 0.01))
REPRO_FLAG, REPRO_STOP = 1e-6, 1e-4                                                        # |dự đoán tính lại − 94c| lớn nhất: > FLAG gắn cờ, > STOP dừng
