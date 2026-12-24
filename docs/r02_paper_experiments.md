# R02 Paper Experiment Suite: Turnover-Inflation Attacks & Certified Dead Zones

Bo ma nguon thuc nghiem day du cho bai bao **R02** (0% Bedrock API, chay doc lap bang PyTorch/NumPy; ho tro ca CPU local lan GPU EC2).

## Cau truc thu muc (da gop vao repo chinh)
- `src/experiments/r02_config.py`: Preset `smoke` (chay nhanh local) va `paper` (5 seed day du cho EC2).
- `src/envs/portfolio_env.py`: Exp 1 -- Danh muc dau tu co phi ty le & phi co dinh (Dinh ly A & C).
- `src/envs/inventory_env.py`: Exp 2 -- Quan ly ton kho `(s, S)` & chuyen pha bong ban (Dinh ly B).
- `src/envs/market_making_env.py`: Exp 3 -- Market Making dong lenh Hawkes co ngan sach phi (Denial-of-Wallet).
- `src/envs/control_envs.py`: Exp 4 -- Dieu khien lien tuc da tan so (`pendulum`, `multi_actuator` 3-DOF, va `hopper` MuJoCo khi cai tren EC2).
- `src/agents/r02_policies.py` & `src/agents/ppo_trainer.py`: Huan luyen 5 thuat toan (`ppo`, `sa_ppo`, `lip_ppo`, `impulse_ppo`, `adv_ppo`).
- `src/agents/wrappers.py`: 3 lop boc suy luan (`raw`, `hyrl_narrow`, `cert_dz` da chieu theo chuan L2).
- `src/attacks/turnover_attacks.py`: Tan cong PGD theo batch (an minh + thich ung nham bien vung chet).
- `src/analysis/summarize.py` & `src/analysis/plot_figures.py`: Tong hop CSV da seed + ve bieu do PDF/PNG.
- `tests/test_preflight.py`: Kiem thu truoc khi chay (xac minh can Lipschitz chinh xac & bat bien vung chet).

## Chay thu nhanh tren may local (~45-90 giay tren CPU)
```bash
pip install -r requirements.txt
python tests/test_preflight.py
python scripts/run_experiments.py --mode smoke --out-dir results_smoke
```

## Chay full 5 seed tren EC2 (khuyen nghi trong tmux)
```bash
pip install -r requirements.txt
pip install -r requirements_ec2_mujoco.txt   # tuy chon de bat them MuJoCo Hopper
tmux new -s r02
WORKERS=4 bash scripts/run_ec2_full.sh 2>&1 | tee ec2_run.log
```
*Ho tro `--resume`: neu bi ngat giua chung, chay lai dung lenh tren se tu dong bo qua cac job `(env, algo, seed)` da xong.*
