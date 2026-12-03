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


# ================================================================================================================================================
# Bước 3B (§4) + 3C (§5): thích nghi encoder vt_b4v2 với loss vị trí trên patch export; hàng C = gate điều tiết residual patch của ghi ngược.
# Số và luật dưới đây chép từ đặc tả §4.1–§4.4, §5.1–§5.3, §9.1; chỗ đặc tả không cố định = quy ước hiện thực (ADAPT_CONVENTIONS, ghi vào khoá
# và §11 của đặc tả). KHÔNG đổi hằng số nào của 3A ở trên.
# ================================================================================================================================================
STEP_ADAPT = '3B_3C'
SOURCE_ENCODER = 'vt_b4v2'                               # §4.1: mọi hàng bắt đầu từ CÙNG vt_b4v2 (r78x_J_v3b_dp_ema_v2_s42, ep4 EMA, registry 89)
SOURCE_RUN = 'r78x_J_v3b_dp_ema_v2_s42'
SOURCE_EPOCH = 4
ARMS = ('D', 'A', 'B', 'C')
ARM_STEP = dict(D='3B', A='3B', B='3B', C='3C')
WRITE_MODE = dict(D='thuong', A='tat', B='thuong', C='gate')
LAMBDAS = dict(D=(0.0, 0.0), A=(1.0, 1.0), B=(1.0, 1.0), C=(1.0, 1.0))   # (lambda_patch, lambda_gate) — §4.3 mục 3
ARM_TEXT = dict(
    D='ghi nguoc thuong; chi loss anh (lambda_patch = lambda_gate = 0)',
    A='write-disabled trong giai doan thich nghi (tat toan bo ghi nguoc, ca luc hoc lan luc suy luan); loss anh + patch + gate',
    B='ghi nguoc thuong (gamma = 1); loss anh + patch + gate (gate hoc bang loss phu, khong dung de ghi)',
    C='ghi nguoc co gate: residual patch x gamma_p(t) = 1 - u(t) + u(t) g_p truoc tran; loss anh + patch + gate')
ARM_NAME = dict(D='D (chi loss anh)', A='A (write-disabled trong giai doan thich nghi)', B='B (ghi nguoc thuong)', C='C (ghi nguoc co gate)')
ADAPT_SEEDS = (42, 43, 44)
PILOT_SEED = 42                                          # §4.4: seed thích nghi 42 cho D / A / B trước, rồi C cùng seed
ADAPT_EPOCHS = 6
FROZEN_EPOCHS = (1,)                                     # epoch 1: encoder đông cứng, chỉ học đầu ảnh / patch / gate
UNFROZEN_BLOCKS = (8, 9, 10, 11)                         # epoch 2–6: block 8–11 + LayerNorm cuối + region stream
LR_ENCODER = 1e-5
LR_HEADS = 1e-3
ADAPT_WEIGHT_DECAY = 1e-4
ADAPT_BETAS = tuple(C2.PROBE_RECIPE_2B['betas'])
ADAPT_EPS = C2.PROBE_RECIPE_2B['eps']
ADAPT_BATCH = 32
CLIP_NORM = 5.0
RAMP_EPOCHS = (2, 3)                                     # §5.1: u = 0 ở epoch 1, tăng tuyến tính theo bước tối ưu trong epoch 2–3, = 1 từ epoch 4 + suy luận
U_INFER = 1.0
EXPORT_EPOCH = 6
GATE_DIM = 64
GATE_THRESHOLDS = (0.1, 0.5, 0.9)
GATE_SWAP_SEED = 90118                                   # hoán vị donor toàn val: sắp ID theo SHA256(seed, ID), nối thành một chu trình không tự cho
GATE_MODES = ('du_doan', 'gamma1', 'prior_fit', 'hoan_doi', 'vo_huong')
GATE_MODE_TEXT = dict(du_doan='gate du doan (suy luan chuan, u = 1)', gamma1='gamma = 1 (= duong ghi thuong cua B)',
                      prior_fit='g = ban do TB g tren fit cua chinh encoder C (moi tang, moi o; khong doc anh)',
                      hoan_doi='g goc u=1 cua anh cho theo hoan vi toan val khoa bang ID (khong tu cho; cung anh cho moi tang; khong phu thuoc lo)',
                      vo_huong='g = TB g tren o ung vien cua CHINH anh do (doi chung vo huong), cung tran')
MEASURE_HEADS = ('h0', 'h2')                             # §4.4 H0 mới = phép đo chính; §3.2 "Đọc kết quả": H2 = phép đo bổ sung
LOG_BATCHES = 4                                          # lô fit cố định để báo loss / norm gradient từng nguồn (§4.3 mục 3)
LOG_POS_PER_BATCH = 16                                   # mỗi lô: 16 phim dương + 16 phim âm sạch
LOG_SEED = 0
VAL_BATCH = 64
INIT_PARTS = dict(gate=1, p0=2, img=3)
EXPECTED_TRAINABLE = dict(blocks=4 * 7_089_408, layernorm=1_536, luong=41_021_968, gate=50_817, p0=3_845, img=769)


def init_seed(seed, part):
    '''Hạt khởi tạo module mới = 100 x seed thích nghi + số phần (gate 1, P0 2, đầu ảnh 3): chỉ phụ thuộc (seed, phần) -> trùng giữa mọi hàng.'''
    return 100 * int(seed) + INIT_PARTS[part]


ADAPT_CONVENTIONS = dict(
    image_label=('nhan anh tu dich 2B: 1 neu co o = 1 (o dong thuan), -1 = unknown neu khong co o 1 nhung co o -1 (chi singleton), 0 con lai (phim am '
                 'sach); cong: so dem = audit_primary_summary cua khoa 2A (pos / singleton_only / clean_neg) tren fit va val'),
    image_head='Linear(768,1) doc CLS cua dau ra LayerNorm cuoi (= vector toan anh get_intermediate_layers cua lop boc, spec.pool cls)',
    image_loss=('BCE-with-logits, pos_weight = n_am_sach / n_duong tren fit (nhan biet), trung binh tren anh co nhan biet trong lo (reduction mean cua '
                'torch); lo khong co anh nhan biet -> 0 x logit (giu do thi)'),
    patch_loss='= probe.probe_losses cua 2B tren P0 (Linear(768,5)) doc patch LayerNorm cuoi (float32), pos_weight o cua fit',
    gate_loss=('BCE-with-logits tren logit gate tung tang, dich tam + o hop le cua 2B (ignore / ngoai khung trong so 0), pos_weight o cua fit (= loss '
               'cls 2B); TB deu 4 tang'),
    gate_init='LayerNorm + Linear(768,64) mac dinh torch.nn (Linear co bias); e ~ N(0,1) [64]; b = 0; trong fork_rng manual_seed(init_seed(seed, gate))',
    gate_grad='h_pre KHONG detach: L_gate (va o C, loss qua gamma) truyen gradient vao block 8-11 o epoch 2-6 — dac ta khong noi detach',
    gamma_impl=('nhan gamma vao phan PATCH cua dau ra ca_h (sau he so g = 5) truoc phep cong; tran rho cua LopJCANeoTran ap tren TOAN BO residual moi '
                'cua anh; CLS giu nguyen truoc tran; u = 0 hoac hang khac C -> khong nhan (duong ghi thuong nguyen ven)'),
    u_schedule=('u = k / (2 x so buoc moi epoch) voi k = 0, 1, ... la chi so buoc toi uu trong epoch 2-3 (buoc dau epoch 2: u = 0); epoch 1: 0; '
                'epoch 4-6 + suy luan: 1'),
    write_off='hang A: luong.buoc(..., mo_ghi=False) (region stream van chay, cap nhat r / hop, khong ghi vao token anh) — ca luc hoc lan luc suy luan',
    frozen=('epoch 1: moi tham so encoder requires_grad False (= lop boc 89), forward khong grad; epoch 2-6: mo DUNG block 8-11 + layernorm cuoi + '
            'luong (moi tham so); embeddings + block 0-7 chay duoi no_grad; toan bo encoder o eval (dropout / drop-path tat)'),
    optimizer=('AdamW hai nhom (encoder lr 1e-5, dau moi lr 1e-3), betas / eps nhu 2B, wd 1e-4 moi tham so; tham so khong co grad (None) bi AdamW bo '
               'qua -> D khong cap nhat P0 / gate; cat norm gradient 5 tren MOI tham so dang hoc (mot norm chung); lr hang so'),
    nonfinite_policy='kiem loss + norm gradient truoc AdamW, dung ngay va giu checkpoint epoch truoc',
    resume='chi ranh gioi epoch; epoch_done0..6; global_step=epoch_done*steps_per_epoch',
    environment=('C2 GPU ghim transformers==5.22.1 bang --no-deps truoc import arre_spatial.notebook.adapt; neu da nap sai ban/nap do dang hoac '
                 'ban tren dia khac ban da nap thi dung va yeu cau Restart; van giu cong library_gate nghiem ngat sau khi ghim'),
    precision='encoder (ke ca gate) duoi autocast bf16 tren CUDA; P0 / dau anh / loss float32 tren dau ra LayerNorm cuoi doi float32',
    batch_order='epoch e: probe.epoch_order(seed thich nghi, e, n_fit) cua 2B (hoan vi toan fit, khong oversample); lo 32, khong bo lo cuoi',
    log_batches=('4 lo fit co dinh x (16 phim duong + 16 phim am sach) chon theo hoan vi default_rng(0) — chung moi hang / seed; bao loss + norm '
                 'gradient tung nguon (anh / patch / gate) theo nhom tham so luc khoi dau va cuoi moi epoch, u = u cua buoc ke tiep'),
    val_monitor='cuoi moi epoch, u = 1 (suy luan): AP50 val cua P0, AUROC / AP anh, loss val tung nguon, drift hop anatomy, ti le ghi / cham tran — chi theo doi, khong chon',
    drift=('hop anatomy (hop_cac_tang, 4 tang x 36 vung) tren val so voi CUNG hang truoc thich nghi (va so voi checkpoint goc ghi thuong): |delta| TB '
           '(cx, cy, w, h) + IoU TB'),
    gate_prior='prior_fit = TB sigmoid(gate) tung tang, tung o tren 13.500 anh fit cua encoder C cuoi (u = 1)',
    gate_swap=('hoan_doi = cache float32 sigmoid gate cua duong C goc u=1; sap ID theo SHA256(seed 90118, ID), noi vong thanh mot chu trinh '
               'donor toan val khong tu cho; cung donor moi tang, doc cache theo ID anh nhan, doc lap thu tu/kich thuoc lo; ID khong xuat ra tep'),
    adaptation_contrast=('bo sung: Delta_adapt = (B-B0)-(A-A0), ghep seed thich nghi chung cua A/B va seed dau; tinh lai ca bon AP50 trong '
                         'cung bootstrap theo phim; mo ta chenh lech muc cai thien, khong loai bo moi anh huong checkpoint chung'),
    measurement=('sau epoch 6: dong bang, bo P0; H0 moi (probe.train_run 2B) + H2 (§3.2) x seed 42 / 43 / 44 tren dac trung patch fit + val trich '
                 'lai; A0 = cung do tren vt_b4v2 tat ghi nguoc TRUOC thich nghi; B0 = H0 / H2 cua 95a_doc_vt_b4v2 (= 89r6b)'),
    export='encoder = trang thai block 8-11 + layernorm cuoi + luong + gate (phan con lai = tep nguon, md5 ghim); P0 + dau anh luu rieng',
)
RUN_TAG_ADAPT_PREFIX = 'r95b_'
NOTEBOOK_ADAPT_PREFIX = '95b_thich_nghi_'
RUN_TAG_ADAPT_EVAL = 'r95b_danh_gia'
NOTEBOOK_ADAPT_EVAL = '95b_danh_gia'
ADAPT_LOCK_JSON = 'phase3_protocol.lock.json'
DATA_AUDIT_JSON = 'phase3_data_audit.json'
TRAIN_MANIFEST_JSON = 'phase3_training_manifest.json'
TRAIN_MONITOR_CSV = 'phase3_training_monitor.csv'
SOURCE_LOG_CSV = 'phase3_source_grad_log.csv'
PATCH_PROBE_CSV = 'phase3_patch_probe.csv'
PROBE_HEADS_NPZ = 'phase3_probe_heads.npz'
PROBE_PRED_NPZ = 'phase3_val_predictions.npz'
GATE_DIAG_CSV = 'phase3_gate_diagnostic.csv'
WRITE_DIAG_CSV = 'phase3_write_diagnostic.csv'
ENCODER_PT = 'phase3_adapted_encoder.pt'
AUX_HEADS_PT = 'phase3_aux_heads.pt'
PAIRED_DELTA_JSON = 'phase3_paired_delta.json'
SIZE_RECALL_CSV = 'phase3_size_recall.csv'
READER_DIAG_3B_CSV = 'phase3_reader_diagnostic.csv'
CENTER_ERRORS_3B_CSV = 'phase3_center_size_errors.csv'
ADAPT_EVAL_MANIFEST_JSON = 'phase3_eval_manifest.json'


def run_tag_adapt(arm, seed=PILOT_SEED):
    assert arm in ARMS and int(seed) in ADAPT_SEEDS, (arm, seed)
    return f'{RUN_TAG_ADAPT_PREFIX}{arm}_s{int(seed)}'


def notebook_adapt(arm, seed=PILOT_SEED):
    assert arm in ARMS and int(seed) in ADAPT_SEEDS, (arm, seed)
    return f'{NOTEBOOK_ADAPT_PREFIX}{arm}_s{int(seed)}'
