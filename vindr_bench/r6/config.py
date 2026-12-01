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

# ================================================================================================================================================
# Bước 2B (0.14.0) — đầu dò patch theo §2C của đặc tả (Tuấn duyệt 02/12, "dựng đi"). Các trường dưới đây THAY `PROBE_RECIPE['selection_rule']`
# của khoá 2A (chọn epoch theo AP50 val): khoá 2B `probe_protocol.lock.json` dẫn chiếu hash khoá 2A gốc và ghi phiên bản riêng cho recipe 2B.
# ================================================================================================================================================
SCHEMA_VERSION_2B = 'r6_vindr_2b_v1'
RUN_TAG_PROBE_PREFIX = 'r89r6b_'                 # một lượt G4 mỗi encoder: r89r6b_<encoder>
RUN_TAG_EVAL = 'r89r6b_danh_gia'                 # lượt CPU chấm test + bootstrap + hoán đổi
PROBE_NOTEBOOK_PREFIX = '89r6b_'
EVAL_NOTEBOOK = '89r6b_danh_gia'

FEATURE_DIM = 768
N_CELLS = GRID * GRID                            # 1.369 ô = 1.369 token patch ở 518 / 14
HEAD_OUT = 5                                     # logit có tâm + dx, dy, log(w/14), log(h/14)
HEAD_SEEDS = (42, 43, 44)
EPOCHS_2B = 10
AVERAGE_EPOCHS = (6, 7, 8, 9, 10)                # trung bình trọng số head ở cuối các epoch này (đếm từ 1)
SELECTION_RULE_2B = 'fixed_10_epochs_mean_head_ep6_10'
PRIMARY_STAT = 'mean_paired_seed_ap50_delta'
RECIPE_CONSENSUS = 'consensus'                   # nhánh chính: ổ >= 2 bác sĩ (IoU 0,30) + ignore cục bộ quanh singleton
RECIPE_PER_READER = 'per_reader'                 # nhánh độ nhạy: loss riêng theo hộp từng bác sĩ rồi trung bình đều (chỉ cặp chính)
RECIPES = (RECIPE_CONSENSUS, RECIPE_PER_READER)
PROBE_RECIPE_2B = {
    'head': 'Linear(768, 5) chia se giua 1.369 o',
    'head_init': 'W, b ~ U(-1/sqrt(768), 1/sqrt(768)) sinh tren CPU bang torch.Generator(seed) (= khoang init mac dinh cua nn.Linear)',
    'head_compute_dtype': 'float32 (matmul precision highest)',
    'feature_storage_dtype': 'float16',
    'optimizer': 'AdamW',
    'betas': (0.9, 0.999),
    'eps': 1e-8,
    'lr': 0.001,
    'lr_schedule': 'constant',
    'weight_decay': 0.0001,
    'weight_decay_on': 'moi tham so cua head (W va b)',
    'batch_size': 32,
    'drop_last': False,
    'epochs': EPOCHS_2B,
    'batch_order': 'epoch e (1..10): numpy.random.default_rng([seed, e]).permutation(n_fit) tren danh sach fit theo thu tu chi muc kcb',
    'selection_rule': SELECTION_RULE_2B,
    'average_epochs': AVERAGE_EPOCHS,
    'head_seeds': HEAD_SEEDS,
    'augment': False,
    'cls_loss': ('BCE-with-logits; pos_weight = N_neg / max(1, N_pos) dem MOT lan tren dich fit cua recipe; tong tren o huu hieu (0 / 1) chia '
                 'tong trong so o huu hieu cua lo (pos_weight cho o duong, 1 cho o am; ignore / ngoai khung = 0)'),
    'reg_loss': 'SmoothL1(beta=1.0) trung binh 4 tham so tren o duong cua lo; lo khong co o duong -> 0',
    'smooth_l1_beta': 1.0,
    'total_loss': 'cls + reg',
    'per_reader_loss': 'trung binh deu loss (cls + reg) cua 3 ban dich theo 3 bac si (cung logit), lay trung binh TRUOC backward',
}
VAL_ROLE = 'theo doi loss, phan ky, on dinh — KHONG chon epoch / recipe'
PER_READER_ENCODERS = PRIMARY_PAIR               # nhánh độ nhạy chỉ chạy cho đúng cặp chính
SWAP_N_PERM = 100
SWAP_SEED = 90117
SWAP_N_BINS = 5                                  # ngũ phân vị W/H của fit, gộp biên trùng
TEST_ANNOT_CSV = 'annotations_test.csv'
TEST_LABELS_CSV = 'image_labels_test.csv'
SMOKE_FIT_IMAGES = 256
SMOKE_VAL_IMAGES = 64
EXTRACT_BATCH = 64                               # = FORWARD_CHUNK của lớp bọc
PREDICT_CHUNK = 256                              # số ảnh mỗi lần tính logit head khi dự đoán / chấm val

# Tệp bàn giao của mỗi lượt encoder (G4) và của lượt chấm (CPU)
PROBE_LOCK_JSON = 'probe_protocol.lock.json'
PROBE_MANIFEST_JSON = 'probe_manifest.json'
VAL_MONITOR_CSV = 'val_monitor.csv'
VAL_FINAL_CSV = 'val_final.csv'
TARGET_STATS_JSON = 'target_stats.json'
HEADS_NPZ = 'probe_heads.npz'
VAL_PRED_NPZ = 'val_predictions.npz'
TEST_PRED_NPZ = 'test_predictions.npz'
DETECTION_CSV = 'vindr_detection.csv'
SIZE_RECALL_CSV = 'vindr_size_recall.csv'
PAIRED_DELTA_JSON = 'vindr_paired_delta.json'
SWAP_CSV = 'vindr_swap_control.csv'
EVAL_MANIFEST_JSON = 'evaluation_manifest.json'


def run_tag_probe(encoder):
    assert encoder in PROBE_ENCODERS, f'{encoder!r} khong thuoc 5 hang 2B {PROBE_ENCODERS} -> DUNG'
    return RUN_TAG_PROBE_PREFIX + encoder


def recipes_for(encoder):
    '''Nhánh chính cho mọi encoder; nhánh độ nhạy từng bác sĩ CHỈ cho cặp chính (§2C.3).'''
    return RECIPES if encoder in PER_READER_ENCODERS else (RECIPE_CONSENSUS,)


def run_key(recipe, seed):
    assert recipe in RECIPES and int(seed) in HEAD_SEEDS, (recipe, seed)
    return f'{recipe}_s{int(seed)}'

# Mô tả backbone từng hàng (§2B.1) — ghi vào bảng kết quả, không dùng để tính
BACKBONE_NOTE = {
    'raddino': 'RAD-DINO goc (khong tinh chinh)',
    'vt_khong_luong': 'RAD-DINO tinh chinh, khong luong vung, seed 42, ep4, khong cat o',
    'vt_mot_chieu': 'luong vung chi doc (khong ghi nguoc), seed 42, ep4, khong cat o',
    'vt_b4v2': 'luong vung co ghi nguoc (B.4 v2), seed 42, ep4, khong cat o',
    'b': 'ArrE day du cua bai (B), seed 42, cat o skip, ep5',
}
