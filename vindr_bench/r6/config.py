# -*- coding: utf-8 -*-
"""Hằng số khoá của Bước 2A–2B trên VinDr-CXR (ArrE R6 §2A–§2B). KHÔNG chứa ID Drive, email hay mã ảnh."""
from .. import data as _D_PKG  # noqa: F401
from ..data import crop_store as CS
from ..data import vindr as V

SCHEMA_VERSION = 'r6_vindr_2a_v1'
EVALUATOR_VERSION = 'r6_ap101_scoregroup_v1'

FOLDER = 'stage4_nb89'
RUN_TAG_AUDIT = 'r89r6a_vindr_audit'
AUDIT_NOTEBOOK = '89r6a_vindr_audit'

# Kho ảnh bắt buộc dùng chung cho tất cả encoder ở 2A / 2B: đệm vuông toàn trường nhìn, không cân bằng histogram
STORE = 'kcb'
SIZE = V.IMAGE_SIDE                     # 518
MID_SIZE = CS.SIDE_MID                  # 1022
PATCH = 14
GRID = SIZE // PATCH                    # 37 (1.369 ô ứng viên)
assert GRID * PATCH == SIZE

# Lớp mục tiêu chính và hai lớp đối chiếu kích thước (chỉ in tham khảo, không tham gia quyết định 2A.5)
PRIMARY_CLASS = 'Nodule/Mass'
REF_CLASSES = ('Consolidation', 'Lung Opacity')
AUDIT_CLASSES = (PRIMARY_CLASS,) + REF_CLASSES
NO_FINDING_CLASS = 'No finding'

# 28 nhãn chuẩn theo Bảng 2 bài VinDr (= NHAN_85 của module 85: 22 nhãn cục bộ có hộp + 6 nhãn toàn cục)
LOCAL_CLASSES_22 = (
    'Aortic enlargement', 'Atelectasis', 'Cardiomegaly', 'Calcification', 'Clavicle fracture',
    'Consolidation', 'Edema', 'Emphysema', 'Enlarged PA', 'ILD', 'Infiltration',
    'Lung cavity', 'Lung cyst', 'Lung Opacity', 'Mediastinal shift', 'Nodule/Mass',
    'Pulmonary fibrosis', 'Pneumothorax', 'Pleural thickening', 'Pleural effusion',
    'Rib fracture', 'Other lesion',
)
GLOBAL_CLASSES_6 = (
    'Lung tumor', 'Pneumonia', 'Tuberculosis', 'Other diseases', 'COPD', 'No finding',
)
ALL_CLASSES_28 = LOCAL_CLASSES_22 + GLOBAL_CLASSES_6
assert len(LOCAL_CLASSES_22) == 22 and len(GLOBAL_CLASSES_6) == 6 and len(ALL_CLASSES_28) == 28

# Nguồn trên Drive (tên thư mục chuẩn dưới My Drive)
VD_ROOT_PATH = CS.VD_PATH               # ('MIMIC_CXR', 'VinDr')
VD_ANNOT_SUBDIR = 'annotations'
TRAIN_ANNOT_CSV = 'annotations_train.csv'
TRAIN_LABELS_CSV = 'image_labels_train.csv'
SUMS_FILE = CS.SUMS_NAME                # 'SHA256SUMS.txt'

# Số đếm split cố định (13.500 fit / 1.500 val / 3.000 test) và mốc lịch sử của bài gốc + 85a
SPLIT_COUNTS = {'fit': 13500, 'val': 1500, 'test': 3000}
TRAIN_READERS_PER_IMAGE = 3
HISTORICAL_REFS = {
    'train_nodule_mass_raw_boxes': 2611,
    'test_nodule_mass_consensus_boxes': 286,
    'test_nodule_mass_pos_images': 176,
    'train_gt1px_oob_all_classes_85a': 25,
}

# Ngưỡng gộp hộp theo bác sĩ, NMS và bộ chấm
FUSION_IOU_MAIN = 0.30
FUSION_IOU_SENSITIVITY = (0.20, 0.30, 0.50)
OOB_CLIP_TOL_PX = 1.0
SIZE_BUCKETS = ('lt_1_patch', '1_to_2_patch', 'ge_2_patch')

NMS_IOU = 0.50
MAX_DETS_PER_IMAGE = 100
EVAL_IOU_50 = 0.50
EVAL_IOU_75 = 0.75
RECALL_POINTS = 101
ORACLE_B_MAX_LOSS_FRAC = 0.10           # ngân sách mất tối đa 10 % trên val cho quyết định DỰNG ở 2A.5

N_BOOT = 2000
BOOT_SEED = 90117
N_SAMPLE_JPEGS = 6                      # số phim mẫu kiểm nội bộ trên JPEG 518 thật

# Cấu hình khoá trước cho Bước 2B (ghi sẵn vào vindr_protocol.lock.json khi 2A hoàn tất)
PROBE_ENCODERS = ('raddino', 'vt_khong_luong', 'vt_mot_chieu', 'vt_b4v2', 'b')
PRIMARY_PAIR = ('vt_b4v2', 'vt_mot_chieu')
PROBE_RECIPE = {
    'head': 'Linear(768, 5)',
    'seed': 42,
    'optimizer': 'AdamW',
    'lr': 0.001,
    'weight_decay': 0.0001,
    'effective_batch_size': 32,
    'max_epochs': 10,
    'selection_rule': 'max_val_ap50_earliest_epoch_on_tie',
    'augment': False,
}

# 5 tệp bàn giao bắt buộc của Bước 2A
AUDIT_JSON = 'vindr_audit.json'
BOX_SIZE_CSV = 'box_size.csv'
READER_AGREEMENT_CSV = 'reader_agreement.csv'
SPATIAL_BASELINES_CSV = 'spatial_baselines.csv'
PROTOCOL_LOCK_JSON = 'vindr_protocol.lock.json'
