# MASTER EXECUTION CHECKLIST — R02 v2 UNIFIED PAPER SUITE (FINAL FREEZE)

# Project: Turnover-Inflation Attacks and Certified Dead Zones

# Host: EC2 g6.4xlarge (Ubuntu 24.04.5 LTS, Python 3.12.3, EPYC 7R13 16 vCPU / 8 cores, 60 GiB RAM, NVIDIA L4, EBS / 355 GB free, /mnt/scratch 427 GB free)

## QUY TẮC BẮT BUỘC (TUÂN THỦ XUYÊN SUỐT)

- **0% AWS Bedrock API / LLM:** Dự án thuần Python / PyTorch / NumPy / MuJoCo chạy tự chủ trên EC2.
- **Bảo toàn dữ liệu & tiến trình khác:**
  - Giữ toàn bộ code, venv, checkpoints và output trên **EBS bền vững** (tránh mất dữ liệu khi Stop/Start EC2). Chỉ dùng `/mnt/scratch/r02_tmp` và `/mnt/scratch/pip_cache` cho `TMPDIR` và `PIP_CACHE_DIR`.
  - KHÔNG đụng, kill hoặc ghi đè các phiên `tmux`, venv hoặc thư mục của dự án khác.
- **Chống lỗi CUDA fork & tranh chấp CPU:**
  - BẮT BUỘC dùng `--device cpu` khi `--workers > 1` (tránh lỗi CUDA fork trên NVIDIA L4).
  - BẮT BUỘC export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` ở mọi shell/tmux.
  - Dùng `--workers 8` (1 worker/nhân vật lý); chỉ nâng lên `10` ở Giai đoạn 4 nếu `uptime` cho thấy máy đang rảnh hoàn toàn.
- **Chống lẫn dữ liệu v1 cũ:** Toàn bộ output của đợt chạy này ghi vào `results_smoke_v2`, `results_hopper_pilot_v2`, `results_paper_v2` (tuyệt đối không dùng lại `results_paper/` cũ).
- **Trung thực tuyệt đối:** Dừng ngay và báo lỗi nếu bất kỳ Gate nào thất bại; không bịa số liệu, không bỏ qua seed/môi trường.

---

## GIAI ĐOẠN 2: Preflight & Smoke Test Đa Luồng (~1 phút)

- [x] Khóa luồng BLAS/OMP và chạy kiểm thử toán học + smoke test:
      `bash
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    python tests/test_preflight.py
    python run_experiments.py --mode smoke --device cpu --workers 8 --out-dir results_smoke_v2
    `
- [x] **GATE 2 — Kiểm tra đầu ra `results_smoke_v2/`:**
  - [x] `test_preflight.py` in `ALL PREFLIGHT V2 TESTS PASSED!` (exit code 0, xác nhận cận Lipschitz chuẩn, vùng chết bất biến và `impulse_ppo` không sụp return).
  - [x] Có đủ 4 CSV thô (`exp1_portfolio.csv`, `exp2_inventory.csv`, `exp3_market_making.csv`, `exp4_rl_control.csv`), 5 CSV tổng hợp (`summary_exp1..5*.csv`), `summary_report.txt`, `run_config.json` (có trường `code_sha256`).
  - [x] Có đủ 8 hình trong `results_smoke_v2/figures/` (`fig1_portfolio_scaling`, `fig2_phase_transition`, `fig3_rl_control_scaling`, `fig4_stealth_detection`, mỗi hình đủ `.png` và `.pdf`).
  - [x] Không có lỗi CUDA/fork và không có `NaN` ở cột mean.

---

## GIAI ĐOẠN 3: Pilot 1 Seed Riêng Cho Hopper (~5–8 phút)

- [x] Chạy thử riêng `hopper` trên `seed 0` ở cấu hình `paper` (`600 updates`, lưới `[50, 100, 125, 250] Hz`):
      `bash
    python run_experiments.py --mode paper --exps rl --rl-envs hopper --seeds 0 --device cpu --workers 5 --out-dir results_hopper_pilot_v2
    `
- [x] **GATE 3 — Kiểm tra `results_hopper_pilot_v2/summary_exp4_rl_control.csv`:**
  - [x] Ghi lại thời gian hoàn thành 1 seed Hopper (nhân 5 để kiểm tra quỹ thời gian). *(Thực tế: `599s` / ~10 phút; ×5 ≈ `2,995s` / ~50 phút).*
  - [x] Kiểm tra tại `eps=0.04`: `ppo+raw` & `lip_ppo+raw` học ổn định (return sạch không sụp sớm), turnover tăng rõ từ `50 Hz -> 250 Hz`, và `lip_ppo+cert_dz` cắt mạnh turnover & switches tại `250 Hz` trong khi giữ tốt clean return. Nếu Hopper bị lỗi/sụp return nghiêm trọng, DỪNG và báo ngay cho người dùng.

---

## GIAI ĐOẠN 4: Chạy Full 5 Seeds Bản Chốt (trong `tmux` tên `r02_v2`, ~1.5–2 giờ)

- [x] Khởi chạy toàn bộ 4+1 thí nghiệm × 5 seeds (`0 1 2 3 4`) dưới cùng một `code_sha256` trong phiên `tmux` riêng `r02_v2` (có `--resume` và `tee`):
      `bash
    tmux new -s r02_v2
    `
      Bên trong `tmux r02_v2` (chạy từ đúng thư mục mã nguồn v2):
      ```bash
      source ~/r02_work/r02_venv/bin/activate
      export TMPDIR=/mnt/scratch/r02_tmp PIP_CACHE_DIR=/mnt/scratch/pip_cache
      export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

      nice -n 10 python run_experiments.py --mode paper --device cpu --workers 8 --resume --out-dir results_paper_v2 2>&1 | tee ec2_run_v2.log
      ```

- [x] Sau 2–3 phút, kiểm tra nhanh bằng `free -h`, `df -h / /mnt/scratch`, và `tail -n 25 ec2_run_v2.log`: *(RAM trống `57 GiB > 40 GiB`, `/` trống `351 GiB`, `/mnt/scratch` trống `427 GiB`, load `8.08`, chạy ổn định).*
  - RAM còn trống phải > 40 GiB, tiến trình CPU chạy đều, log in dần các dòng `[RL done]`.
  - Nếu bị ngắt giữa chừng, chạy lại đúng lệnh trên (`--resume` sẽ tự bỏ qua các job `(env, algo, seed)` đã hoàn thành).

---

## GIAI ĐOẠN 5: Kiểm Toán Toàn Diện Sau Khi Chạy Xong

- [x] **GATE 4 — Kiểm tra tính toàn vẹn dữ liệu (đủ 5 seeds `[0, 1, 2, 3, 4]`, 0 NaN, 0 Inf):** *(PASS: `exp1 (675,16)`, `exp2 (1280,13)`, `exp3 (150,14)`, `exp4 (3960,18)` — đều `seeds=[0,1,2,3,4], NaN=0, Inf=0`).*
      `bash
    python -c "
    import pandas as pd, numpy as np
    for fn in ['exp1_portfolio.csv','exp2_inventory.csv','exp3_market_making.csv','exp4_rl_control.csv']:
        df = pd.read_csv(f'results_paper_v2/{fn}')
        num = df.select_dtypes(include=[np.number])
        nans = int(num.isna().sum().sum())
        infs = int(np.isinf(num).sum().sum())
        seeds = sorted(df['seed'].unique().tolist())
        print(f'{fn:<25} shape={df.shape} seeds={seeds} NaN={nans} Inf={infs}')
        assert seeds == [0, 1, 2, 3, 4] and nans == 0 and infs == 0
    print('INTEGRITY CHECK PASSED!')
    "
    `
- [x] **GATE 5 — Kiểm tra 6 tiêu chí khoa học trong `results_paper_v2/summary_report.txt` & `summary_exp5_stealth_detection.csv`:** *(PASS cả 6/6 tiêu chí).*
  1. **Exp 1 (Portfolio — Định lý A & C):** `smooth_lip` & `hyrl_narrow` nổ turnover mạnh theo tần số (`25 -> 400 Hz`) với `base_reward` gần như giữ nguyên; `cert_dz` cắt mạnh turnover và giữ `net_reward` cao.
  2. **Exp 2 (Inventory — Định lý B):** Có bước nhảy turnover mạnh khi `ratio_2eps_w` vượt `1.0` ở `w_star`; `w_wide` dập tắt dao động ping-pong.
  3. **Exp 3 (Market Making — Denial-of-Wallet):** `as_smooth` & `hyrl_narrow` cạn ngân sách phí (`exhaust_rate` cao) ở `400 Hz`, còn `cert_dz` sống sót (`survival` cao, `exhaust_rate = 0`).
  4. **Exp 4 (RL Control — Pendulum, MultiActuator3D, Hopper):** Các baseline (`ppo+raw`, `sa_ppo+raw`, `lip_ppo+raw`, `lip_ppo+hyrl_narrow`) tăng turnover theo tần số dưới PGD; `lip_ppo+cert_dz` cắt mạnh turnover & switches (dưới cả `pgd_stealth` lẫn `pgd_adaptive`) mà giữ tốt clean return.
  5. **Sửa lỗi `impulse_ppo`:** `impulse_ppo+raw` giữ được clean return cao trên `pendulum` và `multi_actuator` (không sụp như bản v1).
  6. **Exp 5 (Stealth Anomaly Detection):** `rew_det_tpr` ở mức thấp (chứng minh đòn tấn công ẩn mình trước bộ giám sát reward), trong khi `to_det_tpr` cao đối với các baseline chưa bảo vệ.
- [x] Xác nhận có đủ checkpoints trong `results_paper_v2/checkpoints/*.pt` (`75` file `.pt`) và đủ 8 hình (`fig1..fig4.{png,pdf}`) trong `results_paper_v2/figures/`.

---

## GIAI ĐOẠN 6: Đóng Gói Gọn Nhẹ & Báo Cáo Cuối Cùng

- [x] Nén báo cáo, toàn bộ CSV, config (`code_sha256`), 8 hình vẽ và log (loại trừ `checkpoints/` để file gọn nhẹ): *(Đã tạo `r02_v2_final_results.zip`, `919,857 bytes`, trên cả EC2 lẫn tải về máy local).*
      `bash
    python -c "
    import os, zipfile
    out_zip = os.path.abspath('r02_v2_final_results.zip')
    targets = ['ec2_run_v2.log', 'results_paper_v2/summary_report.txt', 'results_paper_v2/run_config.json']
    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
        for rel in targets:
            if os.path.exists(rel):
                zf.write(rel, rel)
        for sub in ['results_paper_v2', 'results_paper_v2/figures']:
            if not os.path.exists(sub):
                continue
            for fn in sorted(os.listdir(sub)):
                fp = os.path.join(sub, fn)
                if os.path.isfile(fp) and fn.endswith(('.csv', '.png', '.pdf')):
                    zf.write(fp, fp)
    print('Created:', out_zip, os.path.getsize(out_zip), 'bytes')
    "
    `
- [x] Trả báo cáo ngắn gọn, đầy đủ cho người dùng gồm:
  1. Tổng thời gian chạy thực tế, `code_sha256` trong `results_paper_v2/run_config.json`, và dung lượng đĩa còn trống (`df -h / /mnt/scratch`).
  2. Kết quả từng Gate (1 → 5) và toàn bộ nội dung `results_paper_v2/summary_report.txt`.
  3. Đường dẫn file `r02_v2_final_results.zip` và mọi cảnh báo/bất thường (nếu có).
