# -*- coding: utf-8 -*-
"""arre_spatial — ArrE R6 giai đoạn 3 (module 95; writing/ArrE_R6_Phase3_Design_Plan.md). Gói này CHỈ thêm phần mới của giai đoạn 3; target, loss,
decoder, bộ chấm và khoá 2A / 2B gọi lại `vindr_bench.r6` ở commit ghim của 89r6b (notebook clone cả hai gói).

0.1.0 — Bước 3A (kiểm đầu đọc trên encoder đông cứng):
    config        hằng số 3A: cặp encoder, ba đầu H0 / H1 / H2, ngưỡng IoU chẩn đoán, tên lượt / tệp
    readers       đầu H1 (LayerNorm -> Conv1x1 768->536 -> GELU -> Conv1x1 536->64 -> GELU -> hai Conv1x1) và H2 (Conv3x3 768->64 ở tầng đầu);
                  vòng học = đúng recipe 2B (AdamW 1e-3, wd 1e-4, lô 32, 10 epoch, TB trọng số epoch 6-10); H0 = probe.train_run của 2B
    diagnostic    §3.1: AP ở IoU 0,10 / 0,30 / 0,50, recall tâm tại ngưỡng 1 FP/phim, tâm top-1, sai số tâm / kích thước trên cặp ghép,
                  nhóm cỡ và phim một / nhiều ổ, trần oracle; AP chuẩn bị sẵn có ignore cho bootstrap ghép cặp trên val
    protocol      khoá 3A (schema r6_phase3_v1) dẫn chiếu hash khoá 2B; cổng giữa hai lượt encoder
    session       điều phối một lượt G4 (khoá -> đặc trưng fit / val -> 9 lượt đầu -> val -> tệp bàn giao)
    notebook      reader (ô của 95a_doc_<encoder>, G4) · diagnostic (ô của 95a_chan_doan, CPU)

0.2.0 — Bước 3B / 3C (thích nghi encoder vt_b4v2, §4 – §5; phần 3A giữ nguyên):
    config        thêm hằng số 3B / 3C: bốn hàng D / A / B / C, λ, lịch 6 epoch, gate, lô báo nguồn, số tham số mở, quy ước hiện thực (ADAPT_CONVENTIONS)
    model         lớp bọc vt_b4v2 mở block 8–11 + LayerNorm cuối + luồng vùng; ghi ngược theo hàng (tắt / thường / có gate); đầu gate, P0, đầu ảnh
    train         vòng thích nghi (epoch 1 đông cứng, 2–6 mở), loss ảnh + P0 + gate, theo dõi val, báo loss / gradient từng nguồn, trạng thái resume
    evaluation    đo encoder export: H0 / H2 mới trên đặc trưng đông cứng; cổng đầu đo độc lập P0; thống kê gate / norm ghi; 5 chế độ gate; so ghép cặp
    adapt_session điều phối một lượt G4 (khoá -> bộ chuyển + cổng -> chạy thử -> xuất phát -> thích nghi -> export -> đo -> chẩn đoán -> tệp)
    adapt_scoring so ghép cặp CPU trên val: C − B (chính), B − A, B − D (bổ sung), bảng §3.1 mọi lượt
    protocol      thêm khoá 3B / 3C (dẫn chiếu hash khoá 2B) + cổng giữa các lượt
    notebook      adapt (ô của 95b_thich_nghi_<hàng>_s<seed>, G4) · adapt_eval (ô của 95b_danh_gia, CPU)

KHÔNG chứa ID Drive, email, mã ảnh."""
__version__ = '0.2.0'         # 0.2.0 (03/12, Tuan 'trien khai thuc hien cac phase 3B va 3C'): Buoc 3B / 3C — thich nghi D / A / B / C + do encoder export
# 0.1.0 (02/12, Tuan 'Theo ke hoach Phase3 tiep tuc thuc hien va do cai tien'): Buoc 3A — chan doan dau ra 89r6b + dau H0 / H1 / H2
