# -*- coding: utf-8 -*-
"""Gói con `vindr_bench.r6` — Bước 2A + 2B của `writing/ArrE_R6_Gemini_Implementation_Plan.md` trên VinDr-CXR (Nodule/Mass):
    2A (CPU, 0.13.0)  data / geometry / fusion / detection / audit / notebook: kiểm toán hộp, gộp 3 bác sĩ, sàn / oracle, khoá `vindr_protocol.lock.json`.
    2B (0.14.0, §2C)  targets (đích hai nhánh, đối chiếu khoá 2A) · protocol2b (khoá 2B, cổng giữa các lượt) · probe + probe_run (đầu dò patch
                      Linear(768, 5) trên G4) · evaluate + scoring (chấm CPU trên hộp test hội chẩn) · notebook_probe (ô của 89r6b_*).
CLI: `python -m vindr_bench.r6 {audit, fit, predict, evaluate}`."""
from .config import SCHEMA_VERSION, SCHEMA_VERSION_2B

__all__ = ['SCHEMA_VERSION', 'SCHEMA_VERSION_2B']
