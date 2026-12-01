# -*- coding: utf-8 -*-
"""Hằng số cố định của phép thử P4 (ArrE R6 §1; PLAN_91 §6.1). KHÔNG chứa ID Drive, email hay mã ảnh."""
from .. import config as C0

SCHEMA_VERSION = 'r6_p4_v1'
FOLDER = C0.FOLDER                                  # stage4_nb90
RUN_TAG_P4 = 'r90p4_dinh_vi_tc_s42'

# Hai nhánh token tổn thương (9 token, s42, nền B.4 v2 không crop, epoch 4 EMA -> ep == 3 zero-based)
BRANCHES = ('T', 'C')
BRANCH_RUNS = {
    'T': 'r78x_J_v3b_dp_ema_tt2_T_s42',
    'C': 'r78x_J_v3b_dp_ema_tt2_C_s42',
}
TC_STAGE_FOLDER = 'stage4_nb78x'
TC_CKPT_FILE = 'rs_J_bert_dong_ep4.pt'
TC_CFG_FILE = 'backbone_ft.pt'
TC_VAL_PRED_FILE = 'p_J_bert_dong_s42_ep4.npy'
TC_EPOCH = 4                                        # khoá 'ep' trong rs_ = TC_EPOCH - 1 = 3
TC_LUOT = 'B1'
TC_LUOT_J = 'J_bert_dong'

# Dung sai tái lập xác suất của 78y / 78x_tt_kiem_ghi
PARITY_TOL = {'mae': 0.001, 'p999': 0.01}

# 9 token tổn thương của module 91 (thứ tự cố định theo LAB40; MS-CXR có 8 dấu hiệu -> khớp THEO TÊN)
TOKENS_91 = (
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Enlarged Cardiomediastinum',
    'Lung Opacity', 'Pleural Effusion', 'Pneumonia', 'Pneumothorax',
)
FINDINGS = C0.FINDINGS                              # 8 dấu hiệu MS-CXR
LAB40 = C0.LAB40
assert all(f in TOKENS_91 for f in FINDINGS) and all(t in LAB40 for t in TOKENS_91)

# Dữ liệu đích train của module 91 (dùng để lấy tập bệnh nhân giữ riêng cho định cỡ và kiểm không chồng lấn với val/test)
TARGETS_91_DIR = ('ton_thuong',)
TARGETS_91_TABLE = (
    'dich_ton_thuong_train_v1.parquet',
    '85cd74586122b69e43bc489dbacd989bd7bbc6c038e99ba37a370f6e2d8ec555',
    'f5d79a08cab618cc878becd6ac794c22',
)
TARGETS_91_MANIFEST = ('token_ton_thuong_v1.json', '4f3319b5c9c712600f4a2f358e20c9bf')
TARGETS_91_COUNTS = {
    'n_rows': 3086,
    'n_images': 1270,
    'n_patients_any': 985,
    'n_patients_held_out': 98,
    'n_images_held_out': 127,
}
VIEW_RESOLVED_FILE = 'cxrlt_view_resolved.parquet'

# Bảng vùng giải phẫu cố định (đặt trước khi thấy đích; xét từng bên phổi riêng)
ROI_MAP = {
    'Cardiomegaly': ('cardiac silhouette',),
    'Atelectasis': ('left lung', 'right lung'),
    'Consolidation': ('left lung', 'right lung'),
    'Edema': ('left lung', 'right lung'),
    'Lung Opacity': ('left lung', 'right lung'),
    'Pleural Effusion': ('left lung', 'right lung'),
    'Pneumonia': ('left lung', 'right lung'),
    'Pneumothorax': ('left lung', 'right lung'),
}
assert set(ROI_MAP) == set(FINDINGS)

# Lưới và histogram sàn trong vùng
SIZE, PATCH, GRID, LETTERBOX = C0.SIZE, C0.PATCH, C0.GRID, C0.LETTERBOX
ROI_HIST_BINS = 16
N_REGIONS, N_LABELS = C0.N_REGIONS, C0.N_LABELS
N_BOOT, BOOT_SEED = C0.N_BOOT, C0.BOOT_SEED
BATCH = C0.BATCH

# Số đếm ghim để đối chiếu nguồn
MSCXR_COUNTS = C0.MSCXR_COUNTS
GOLD_COUNTS = C0.GOLD_COUNTS
MSCXR_UNIT_COUNTS = {'train': 761, 'val': 127, 'test': 245, 'val_test': 372}
HISTORICAL_REFS = {'prior_whole_hit_val_test': 0.570, 'arre_reader_attn_hit_val_test': 0.578}

# Cấu trúc mặc định của luồng J v3b khi nạp từ rs_ (đối chiếu với backbone_ft.pt khi có tệp cấu hình)
DEFAULT_J_ARCH = {
    'R': 36, 'd': 768, 'tang': (8, 9, 10, 11), 'n_head': 12, 'ff': 3072,
    'beta': 4.0, 't_mem': 0.5, 'hai_chieu': True, 'neo': True,
    'ghi_nguoc_g': 5.0, 'tran_ghi_rho': 0.10, 'view_neo': 'frontal',
}

# Tệp bàn giao của Bước 1
LOCK_FILE = 'protocol.lock.json'
SUMMARY_FILE = 'p4_summary.json'
WHOLE_CSV = 'p4_whole_image.csv'
ROI_CSV = 'p4_within_roi.csv'
COVERAGE_CSV = 'p4_coverage.csv'
UNITS_PARQUET = 'p4_units.parquet'
