# -*- coding: utf-8 -*-
"""Hằng số Bước 3A (writing/ArrE_R6_Phase3_Design_Plan.md §3). Recipe, target, decoder, bộ chấm lấy từ `vindr_bench.r6.config` (2B) — không chép số.
KHÔNG chứa ID Drive, email, mã ảnh."""
from vindr_bench.r6 import config as C2

SCHEMA_VERSION = 'r6_phase3_v1'
STEP = '3A'
FOLDER = 'stage4_nb95'                                   # thư mục ghi của module 95 (dưới cxrlt_2024)

# ---- nguồn 2B (đọc, không ghi) ----
SRC_FOLDER = C2.FOLDER                                   # stage4_nb89
DIAG_ENCODERS = C2.PROBE_ENCODERS                        # §3.1: chẩn đoán đầu ra đã có của cả 5 lượt 89r6b
READER_ENCODERS = ('vt_mot_chieu', 'vt_b4v2')            # §3.2: "Chạy trước cặp vt_mot_chieu, vt_b4v2"
WRITEBACK_PAIR = C2.PRIMARY_PAIR                         # (vt_b4v2, vt_mot_chieu): hiệu ghi ngược = AP(vt_b4v2) - AP(vt_mot_chieu)
assert set(WRITEBACK_PAIR) == set(READER_ENCODERS)

# ---- ba đầu đọc (§3.2) ----
HEADS = ('h0', 'h1', 'h2')
FEATURE_DIM, GRID, N_CELLS, HEAD_OUT = C2.FEATURE_DIM, C2.GRID, C2.N_CELLS, C2.HEAD_OUT
H1_HIDDEN = 536                                          # chiều giữa của H1: chọn để số tham số H1 ~ H2 (§3.2)
MID = 64                                                 # chiều 64 trước hai đầu cuối (cả H1 và H2)
EXPECTED_PARAMS = dict(h0=C2.FEATURE_DIM * C2.HEAD_OUT + C2.HEAD_OUT, h1=448413, h2=448453)
HEAD_TEXT = dict(
    h0='Linear(768,5) chia se giua 1.369 o (= dau do 89r6b; ham hoc probe.train_run cua 2B)',
    h1='LayerNorm(768) tung patch -> Conv1x1(768,536) -> GELU -> Conv1x1(536,64) -> GELU -> Conv1x1(64,1) + Conv1x1(64,4)',
    h2='LayerNorm(768) tung patch -> Conv3x3(768,64,padding=1) -> GELU -> Conv1x1(64,64) -> GELU -> Conv1x1(64,1) + Conv1x1(64,4)')
HEAD_ROLE = dict(h0='moc da do (tinh lai tren cung kho dac trung)', h1='doi chung phi tuyen + dung luong tuong duong H2, khong ngu canh',
                 h2='kiem loi ich ngu canh lan can 3x3')
HEAD_SEEDS = C2.HEAD_SEEDS
EPOCHS = C2.EPOCHS_2B
AVERAGE_EPOCHS = C2.AVERAGE_EPOCHS
RECIPE = C2.RECIPE_CONSENSUS                             # 3A chỉ nhánh đồng thuận (nhánh từng bác sĩ của 2B là độ nhạy riêng của 2B)
# Quy ước hiện thực (ghi vào khoá; §10 của đặc tả):
INPUT_MASK_RULE = ('o ngoai khung anh that (khong phai o ung vien 2B: dich = -2) nhan dac trung 0 TRUOC LayerNorm; LayerNorm(0) = beta (vector hoc '
                   'duoc) nen o dem mang beta vao lan can 3x3 cua H2; vien luoi 37x37 dem 0 cua Conv3x3 (padding=1)')
GRID_LAYOUT = 'token patch thu tu hang: o (i, j) = token i*37 + j, i theo truc y (hang), j theo truc x (cot) = cell_id cua encode_image_targets'
CONV_IMPL = ('Conv1x1 = F.linear tren truc kenh; Conv3x3 = tong 9 F.linear tren luoi da dem 0 (dung phep tuong quan cheo cua F.conv2d, kiem tren '
             'CPU float64); moi phep nhan ma tran float32 precision highest (khong TF32, khong cuDNN) nhu head 2B')
INIT_RULE = dict(h0='probe.init_head(seed) cua 2B (U(-1/sqrt(768), 1/sqrt(768)), torch.Generator tren CPU)',
                 h1='khoi tao mac dinh cua torch.nn (Conv2d / LayerNorm) trong torch.random.fork_rng: manual_seed(seed) tren CPU',
                 h2='nhu h1')
WEIGHT_DECAY_ON = 'moi tham so cua dau (ke ca LayerNorm, bias) — nhu 2B (W va b)'
PREDICT_CHUNK = 128                                      # số ảnh mỗi lần tính đầu ra H1 / H2 khi chấm val (H0: C2.PREDICT_CHUNK)

# ---- chẩn đoán (§3.1) ----
IOU_THRS = (0.10, 0.30, 0.50)
PRIMARY_IOU = C2.EVAL_IOU_50
ERROR_MATCH_IOU = 0.10                                   # cặp dự đoán–GT để đo sai số tâm / kích thước: ghép một–một ở IoU >= 0,10
SIZE_BUCKETS = C2.SIZE_BUCKETS
IMAGE_GROUPS = ('mot_o', 'nhieu_o')                      # phim có đúng 1 ổ GT / >= 2 ổ GT (phim âm vẫn ở trong AP / FROC của mỗi nhóm)
OPERATING_POINTS = ('moi_du_doan', 'nguong_1fp')         # mọi dự đoán sau NMS (<= 100 / phim) | score >= ngưỡng 1 FP/phim của FROC IoU 0,50
CENTER_RULE = ('ghep mot-mot theo thu tu (-score, cell_id) nhu bo cham; du doan trung khi TAM nam trong hop GT (ke ca canh) chua dung; nhieu hop chua '
               'tam -> khoang cach tam / duong cheo GT nho nhat, hoa -> chi so GT nho hon; chi du doan score >= nguong 1 FP/phim cua FROC IoU 0,50 '
               '(nguong = cach tinh cua detection.evaluate_detections)')
TOP1_RULE = 'phim duong: du doan dau tien theo (-score, cell_id); trung khi tam nam trong it nhat mot hop GT'
ORACLE_RULE = ('TRAN ung vien (oracle, KHONG phai ket qua detector): moi GT lay IoU lon nhat tren MOI du doan sau NMS (<= 100 / phim) cua phim, khong '
               'mot-mot; mau so = so GT')
N_BOOT = C2.N_BOOT                                       # cùng dãy rút với 2B (seed 90117) — trên val
BOOT_SEED = C2.BOOT_SEED

# ---- lượt / notebook / tệp ----
RUN_TAG_READER_PREFIX = 'r95a_doc_'                      # một lượt G4 mỗi encoder của cặp
RUN_TAG_DIAG = 'r95a_chan_doan'                          # lượt CPU: chẩn đoán 89r6b + so ba đầu trên val
NOTEBOOK_READER_PREFIX = '95a_doc_'
NOTEBOOK_DIAG = '95a_chan_doan'
NOTEBOOK_COPY = '95c_chep_tai_khoan_ben'
LOCK_JSON = 'phase3_protocol.lock.json'
READER_MANIFEST_JSON = 'reader_manifest.json'
READER_MONITOR_CSV = 'reader_val_monitor.csv'
READER_VAL_FINAL_CSV = 'reader_val_final.csv'
READER_HEADS_NPZ = 'reader_heads.npz'
READER_VAL_PRED_NPZ = 'reader_val_predictions.npz'
DIAG_CSV = 'reader_diagnostic.csv'
ERRORS_CSV = 'center_size_errors.csv'
COMPARISON_JSON = 'reader_comparison.json'
DIAG_MANIFEST_JSON = 'diagnostic_manifest.json'
SMOKE_FIT_IMAGES = C2.SMOKE_FIT_IMAGES
SMOKE_VAL_IMAGES = C2.SMOKE_VAL_IMAGES
MEM_LIMIT = 0.70


def run_tag_reader(encoder):
    assert encoder in READER_ENCODERS, f'{encoder!r} khong thuoc cap 3A {READER_ENCODERS} -> DUNG'
    return RUN_TAG_READER_PREFIX + encoder


def run_key(head, seed):
    assert head in HEADS and int(seed) in HEAD_SEEDS, (head, seed)
    return f'{head}_s{int(seed)}'


def parse_run_key(rk):
    h, s = rk.split('_s')
    assert h in HEADS and int(s) in HEAD_SEEDS, rk
    return h, int(s)
