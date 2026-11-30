# -*- coding: utf-8 -*-
"""vindr28 — chấm lại VinDr-CXR trên 28 nhãn (module 94, docs/PLAN_94_VINDR_28_NHAN.md; Tuấn 27/11: "tôi cần số trên 28 nhãn thôi", "làm theo cách B và D").

Chỉ CHẤM LẠI dự đoán test đã lưu của 89 (+ 86f) và 92 — không học lại đầu đọc, không trích đặc trưng. Dùng lại hàm chấm / họ phép so của vindr_bench
(nhánh vindr-bench) và frozen_probe (nhánh frozen-probe) ở commit ghim; gói này chỉ thêm:

    stats28      AP / AUROC từng nhãn theo TỪNG lần rút bootstrap (véc-tơ hoá; = metrics.ap_weighted / auroc_weighted) + gộp theo cách B / D
    remap        ô có khuôn compare.make_cell với panel p21 mang số 28 nhãn -> gọi lại nguyên các họ phép so của 89t / 92
    groups       (0.3.0) 22 nhãn cục bộ / 6 nhãn toàn cục của VinDr-CXR (cách chia của bộ dữ liệu) + AP theo nhóm từng lần rút (docs/PLAN_94D_NHOM_NHAN_VINDR.md)
    pvalue       (0.4.0) p-value bootstrap của hiệu ghép cặp: danh nghĩa (nghịch đảo khoảng phân vị) + hiệu chỉnh max-T trong họ (PLAN_94 §9)
    notebook     bench (94a: 89 + 86f) · it_nhan (94b: 92b / 92e / 92g) · recompute (94c) · nhom (94d: cục bộ / toàn cục) · ci (94e: CI từng ô + p;
                 0.4.1: + phần 2 = cột VinDr của Bảng III, dữ liệu 94b)

KHÔNG chứa ID Drive, email, mã ảnh."""
__version__ = '0.4.1'         # 0.4.1 (30/11, Tuan 'vay sua lai 94e di'): 94e phan 2 — cot VinDr cua Bang III (CI tung o + p, PLAN_94 9b). 0.4.0 (30/11, Tuan duyet): 94e CI tung o + p-value (pvalue.py, notebook/ci.py). 0.3.0 (29/11, Tuan 'duoc dung di'): 94d nhan cuc bo / toan cuc; stats28.many nhan fn. 0.2.0 (27/11): 94c float32; 94b doc ban do
