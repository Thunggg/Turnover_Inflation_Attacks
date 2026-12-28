# R02 v2 Unified Paper Experiment Suite
**Turnover-Inflation Attacks and Certified Dead Zones**

## Nâng cấp chính ở bản v2
1. **Hopper chuẩn hóa:** Huấn luyện `600 updates` (~614k bước) có LR annealing & khởi tạo trực giao ở `125 Hz`; đánh giá trên lưới tần số `[50, 100, 125, 250] Hz` (ước số chính xác của vật lý MuJoCo 500 Hz, loại bỏ hiện tượng ngã sớm ở 20 Hz).
2. **Sửa lỗi sụp đổ của `impulse_ppo`:** Khởi tạo bias cổng dịch chuyển dương (`+1.8`) + giảm hệ số phạt trong lúc train (`0.12x`) để `impulse_ppo` giữ được return sạch cao công bằng, vẫn đánh giá cùng mức phí với mọi baseline.
3. **Bổ sung Exp 5 (Stealth Anomaly Detection):** Tự động đo tỷ lệ bắt của bộ giám sát theo reward (`reward_det_tpr`) so với bộ giám sát theo turnover (`turnover_det_tpr`) tại ngưỡng `5% FPR` trên mọi môi trường và xuất thêm `fig4_stealth_detection.{png,pdf}`.
4. **Đồng nhất mã nguồn:** Tự động ghi `code_sha256` vào `run_config.json` cho toàn bộ 5 seeds.

## Chạy nhanh trên EC2 g6.4xlarge
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python tests/test_preflight.py
python scripts/run_experiments.py --mode smoke --device cpu --workers 8 --out-dir results_smoke_v2
nice -n 10 python scripts/run_experiments.py --mode paper --device cpu --workers 8 --resume --out-dir results_paper_v2 2>&1 | tee ec2_run_v2.log
```
