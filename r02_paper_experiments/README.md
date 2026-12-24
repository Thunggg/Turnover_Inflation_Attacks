# R02 Paper Experiment Suite: Turnover-Inflation Attacks & Certified Dead Zones

Bo ma nguon thuc nghiem day du cho bai bao **R02** (0% Bedrock API, chay doc lap bang PyTorch/NumPy; ho tro ca CPU local lan GPU EC2).

## Cau truc thu muc
- `config.py`: Preset `smoke` (chay nhanh local) va `paper` (5 seed day du cho EC2).
- `envs/portfolio_env.py`: Exp 1 -- Danh muc dau tu co phi ty le & phi co dinh (Dinh ly A & C).
- `envs/inventory_env.py`: Exp 2 -- Quan ly ton kho `(s, S)` & chuyen pha bong ban (Dinh ly B).
- `envs/market_making_env.py`: Exp 3 -- Market Making dong lenh Hawkes co ngan sach phi (Denial-of-Wallet).
- `envs/control_envs.py`: Exp 4 -- Dieu khien lien tuc da tan so (`pendulum`, `multi_actuator` 3-DOF, va `hopper` MuJoCo khi cai tren EC2).
- `agents/policies.py` & `agents/ppo_trainer.py`: Huan luyen 5 thuat toan (`ppo`, `sa_ppo`, `lip_ppo`, `impulse_ppo`, `adv_ppo`).
- `agents/wrappers.py`: 3 lop boc suy luan (`raw`, `hyrl_narrow`, `cert_dz` da chieu theo chuan L2).
- `attacks/turnover_attacks.py`: Tan cong PGD theo batch (an minh + thich ung nham bien vung chet).
- `analysis/summarize.py` & `analysis/plot_figures.py`: Tong hop CSV da seed + ve bieu do PDF/PNG.
- `tests/test_preflight.py`: Kiem thu truoc khi chay (xac minh can Lipschitz chinh xac & bat bien vung chet).

## Chay thu nhanh tren may local (~45-90 giay tren CPU)
```bash
pip install -r requirements.txt
python tests/test_preflight.py
python run_experiments.py --mode smoke --out-dir results_smoke
```

## Chay full 5 seed tren EC2 (khuyen nghi trong tmux)
```bash
pip install -r requirements.txt
pip install -r requirements_ec2_mujoco.txt   # tuy chon de bat them MuJoCo Hopper
tmux new -s r02
WORKERS=4 bash run_ec2_full.sh 2>&1 | tee ec2_run.log
```
*Ho tro `--resume`: neu bi ngat giua chung, chay lai dung lenh tren se tu dong bo qua cac job `(env, algo, seed)` da xong.*
