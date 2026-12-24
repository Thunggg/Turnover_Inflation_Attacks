# EXECUTION CHECKLIST — R02: Turnover-Inflation Attacks & Certified Dead Zones

# Target Host: g6.4xlarge (Ubuntu 24.04.5 LTS, Python 3.12.3, EPYC 7R13 16 vCPU / 8 cores, 60 GiB RAM, NVIDIA L4)

## Nguyên tắc vận hành bắt buộc

- **Không dùng AWS Bedrock API** (0% LLM, chạy thuần Python/PyTorch/NumPy/MuJoCo).
- **Bảo toàn dữ liệu (EBS vs Instance Store):**
  - Đặt toàn bộ workspace, venv, checkpoints và kết quả trên **EBS bền vững (`~/r02_work`)** (còn trống 355 GB) để không bị mất dữ liệu nếu Stop/Start instance.
  - Chỉ dùng `/mnt/scratch` (Instance Store, trống 427 GB) cho `TMPDIR` và `PIP_CACHE_DIR`.
- **Không đụng job/môi trường khác:** Kiểm tra `tmux ls` và tạo phiên `tmux` riêng tên `r02`; dùng venv cách ly tại `~/r02_work/r02_venv`.
- **Quy tắc CPU / Threading:**
  - BẮT BUỘC truyền `--device cpu` khi `--workers > 1` (tránh lỗi CUDA fork với NVIDIA L4).
  - BẮT BUỘC export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`.
  - Dùng `--workers 8` (1 worker/nhân vật lý); nếu máy đang hoàn toàn rảnh (`uptime` load < 1.0), có thể tăng lên `--workers 10` hoặc `12` ở Giai đoạn 4.
- Luôn bật `--resume` và ghi log qua `tee`. Dừng ngay nếu Fail ở bất kỳ Gate nào; không bịa số liệu.

---

## Giai đoạn 1: Dựng workspace trên EBS & cài môi trường (3–5 phút)

- [ ] Kiểm tra tải máy hiện tại (`uptime`, `tmux ls`, `free -h`, `df -h / /mnt/scratch`).
- [ ] Tạo thư mục làm việc trên EBS và thư mục cache/temp trên `/mnt/scratch`:
      `bash
    mkdir -p ~/r02_work /mnt/scratch/r02_tmp /mnt/scratch/pip_cache
    export TMPDIR=/mnt/scratch/r02_tmp
    export PIP_CACHE_DIR=/mnt/scratch/pip_cache
    `
- [ ] Giải nén đúng file **`r02_paper_experiments_2.zip`** vào `~/r02_work/`:
      `bash
    python3 -m zipfile -e <PATH_TO>/r02_paper_experiments_2.zip ~/r02_work/
    cd ~/r02_work/r02_paper_experiments
    `
- [ ] Tạo venv cách ly (Python 3.12.3) và cài PyTorch bản CPU (nhẹ ~200 MB) + thư viện + MuJoCo:
      `bash
    python3 -m venv ~/r02_work/r02_venv
    source ~/r02_work/r02_venv/bin/activate
    pip install --upgrade pip
    pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
    pip install numpy pandas matplotlib scipy
    pip install -r requirements_ec2_mujoco.txt
    `
- [ ] Xác minh thư viện & MuJoCo Hopper (headless):
      `bash
    python -c "import torch, numpy, pandas, matplotlib; from envs.control_envs import is_hopper_available; print('torch:', torch.__version__, '| Hopper:', is_hopper_available())"
    `
  - Nếu `Hopper: False`, kiểm tra lỗi thiếu thư viện hệ thống (`libgl1`, `libosmesa6`...) và xử lý; nếu không cài được thì ghi rõ lý do trong báo cáo.

---

## Giai đoạn 2: Preflight & Smoke Test đa luồng (~30–60 giây)

- [ ] Khóa luồng BLAS/OMP:
      `bash
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    `
- [ ] Chạy preflight unit tests:
      `bash
    python tests/test_preflight.py
    `
  - **Gate 1:** Bắt buộc in `ALL PREFLIGHT TESTS PASSED!` (exit code `0`).
- [ ] Chạy smoke test đa luồng (`--workers 8`, `--device cpu`) trên 1 seed:
      `bash
    python run_experiments.py --mode smoke --seeds 0 --device cpu --workers 8 --out-dir results_smoke
    `
- [ ] **Gate 2 — Kiểm tra output trong `results_smoke/`:**
  - [ ] Đủ 4 CSV thô (`exp1_portfolio.csv`, `exp2_inventory.csv`, `exp3_market_making.csv`, `exp4_rl_control.csv`), 4 `summary_exp*.csv`, `summary_report.txt`, `run_config.json`.
  - [ ] Đủ 6 hình trong `results_smoke/figures/` (`fig1`, `fig2`, `fig3` định dạng `.png` và `.pdf`).
  - [ ] Không có lỗi CUDA/fork, không có `NaN` ở cột mean, `lip_ppo+cert_dz` cắt turnover rõ rệt so với `lip_ppo+raw`.

---

## Giai đoạn 3: Pilot 1 seed cho Hopper (~5–10 phút, chỉ chạy nếu Hopper = True)

- [ ] Chạy thử riêng `seed 0` ở cấu hình `paper` cho nhánh `rl` để đo thời gian thực và kiểm tra độ hội tụ Hopper ở `rl_train_updates=250`:
      `bash
    python run_experiments.py --mode paper --exps rl --seeds 0 --device cpu --workers 8 --out-dir results_pilot_s0
    `
- [ ] **Gate 3 — Soi `results_pilot_s0/summary_exp4_rl_control.csv`:**
  - [ ] Ghi lại thời gian chạy thực tế của 1 seed (×5 để ước tính tổng thời gian full run).
  - [ ] Kiểm tra `return_mean` của `hopper` chế độ `clean`: nếu hội tụ tốt thì đi tiếp Giai đoạn 4; nếu return còn thấp/chưa ổn định ở 250 updates (~256k steps), dừng báo người dùng để tăng `rl_train_updates` lên `500–800` trong `config.py` trước khi chạy full 5 seeds.

---

## Giai đoạn 4: Chạy Full 5 Seeds chuẩn bài báo (trong `tmux` riêng `r02`)

- [ ] Mở phiên `tmux` mới:
      `bash
    tmux new -s r02
    `
- [ ] Bên trong `tmux r02`, kích hoạt lại môi trường và chạy full 5 seeds (`0 1 2 3 4`) có `--resume` (dùng `--workers 8`, hoặc `10–12` nếu máy không chạy job nào khác):
      ```bash
      cd ~/r02_work/r02_paper_experiments
      source ~/r02_work/r02_venv/bin/activate
      export TMPDIR=/mnt/scratch/r02_tmp PIP_CACHE_DIR=/mnt/scratch/pip_cache
      export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

      nice -n 10 python run_experiments.py --mode paper --device cpu --workers 8 --resume --out-dir results_paper 2>&1 | tee ec2_run.log
      ```

- [ ] Sau 2–3 phút, kiểm tra bằng `free -h`, `df -h / /mnt/scratch`, và `tail -n 30 ec2_run.log`:
  - RAM còn trống phải > 40 GiB, tiến trình chạy đều, log in dần các dòng `[RL done]`.
  - Nếu bị ngắt giữa chừng, chạy lại đúng lệnh trên (`--resume` tự bỏ qua các job đã lưu).

---

## Giai đoạn 5: Kiểm toán số liệu sau khi hoàn tất

- [ ] Xác nhận đủ 5 seeds (`0, 1, 2, 3, 4`) và không có `NaN`/`Inf` trong cả 4 file `results_paper/exp*.csv`.
- [ ] Kiểm tra 5 luận điểm cốt lõi trong `results_paper/summary_report.txt`:
  1. **Exp 1 (Portfolio — Định lý A & C):** `smooth_lip` nổ turnover theo tần số (`25 -> 400 Hz`) trong khi `base_reward` gần như giữ nguyên; `cert_dz` chặn mạnh turnover và giữ `net_reward` cao.
  2. **Exp 2 (Inventory — Định lý B):** Bước nhảy mạnh khi `ratio_2eps_w` vượt `1.0` ở `w_star`; `w_wide` dập tắt được dao động ping-pong.
  3. **Exp 3 (Market Making — Denial-of-Wallet):** `as_smooth` và `hyrl_narrow` cạn ngân sách phí (`budget_exhausted_rate` cao) ở tần số cao; `cert_dz` giữ `survival_fraction` cao.
  4. **Exp 4 (RL Control):** `ppo+raw`, `sa_ppo+raw`, `lip_ppo+raw`, `lip_ppo+hyrl_narrow` nổ turnover theo tần số dưới PGD; `lip_ppo+cert_dz` khóa phẳng turnover (cả `pgd_stealth` lẫn `pgd_adaptive`) và giữ `return` sạch ổn định.
  5. **Bẫy hằng số $L$ lớn:** Đối chiếu `L_exact` của `ppo+raw` vs `lip_ppo+raw` và mức tụt `return` sạch của `ppo+cert_dz`.
- [ ] Xác nhận đủ checkpoints trong `results_paper/checkpoints/*.pt` và 6 hình trong `results_paper/figures/*.{png,pdf}`.

---

## Giai đoạn 6: Đóng gói kết quả trên EBS & Báo cáo

- [ ] Đóng gói báo cáo, CSV, config, hình vẽ và log (loại trừ `checkpoints/` để file gọn nhẹ):
      `bash
    python -c "
    import os, zipfile
    out_zip = os.path.expanduser('~/r02_work/r02_paper_results_bundle.zip')
    base = os.path.expanduser('~/r02_work/r02_paper_experiments')
    targets = ['ec2_run.log', 'results_paper/summary_report.txt', 'results_paper/run_config.json']
    with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
        for rel in targets:
            p = os.path.join(base, rel)
            if os.path.exists(p): zf.write(p, rel)
        for sub in ['results_paper', 'results_paper/figures']:
            d = os.path.join(base, sub)
            if not os.path.exists(d): continue
            for fn in sorted(os.listdir(d)):
                fp = os.path.join(d, fn)
                if os.path.isfile(fp) and fn.endswith(('.csv', '.png', '.pdf')):
                    zf.write(fp, os.path.relpath(fp, base))
    print('Created:', out_zip, os.path.getsize(out_zip), 'bytes')
    "
    `
- [ ] Gửi báo cáo tóm tắt cho người dùng gồm:
  1. Thời gian chạy thực tế, trạng thái `Hopper`, và dung lượng đĩa sau chạy.
  2. Toàn bộ nội dung `results_paper/summary_report.txt`.
  3. Đường dẫn file `~/r02_work/r02_paper_results_bundle.zip` và mọi cảnh báo (nếu có).
