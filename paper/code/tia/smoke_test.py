"""Fast end-to-end check without any learning (about 10 s on a CPU).

Runs scripted controllers on E1-E3 clean and under attack, with and without the dead zone,
and checks the qualitative predictions of Theorems A-C. With --rl it also trains PPO for a
few thousand steps to check that the Stable-Baselines3 path runs (needs torch).
"""
import sys
import numpy as np
from .envs import make_env
from .evaluate import paired_eval
from .attacks import TIAAlt, TIAOutward
from .controllers import Linear, SSPolicy
from .wrapper import DeadZone


def main():
    eps, ok = 0.05, True
    print("E1 portfolio, linear policy a = 0.5 * signal, TIA-Alt on the signal coordinate")
    for dt in (1 / 16, 1 / 256):
        mk = lambda: make_env("portfolio", dt=dt, T=5.0)
        pol = Linear([[0.5, 0.0]])
        raw = paired_eval(mk, pol, TIAAlt(eps, [1.0, 0.0]), episodes=10)
        dz = paired_eval(mk, DeadZone(pol, 0.5, eps, margin=0.2), TIAAlt(eps, [1.0, 0.0]), episodes=10)
        print(f"  dt={dt:.4f}  raw: TO clean {raw['turnover_clean']:.2f} att {raw['turnover_att']:.2f}"
              f" | dead zone: TO att {dz['turnover_att']:.2f} switches {dz['switches_att']:.1f}"
              f" | task return raw att {raw['task_return_att']:.4f} dz att {dz['task_return_att']:.4f}")
        ok &= raw["turnover_att"] > raw["turnover_clean"] and dz["turnover_att"] < raw["turnover_att"]
    print("E2 inventory, one-sided (s,S) policy: Proposition 2 predicts no inflation of the order count")
    for e in (0.02, 0.2):
        mk = lambda: make_env("inventory", dt=1 / 16, T=20.0)
        pol = SSPolicy(s=0.2, S=0.5)                 # band S - s = 0.3 in normalised units
        res = paired_eval(mk, pol, TIAAlt(e), episodes=10)
        print(f"  eps={e}: orders clean {res['switches_clean']:.1f} attacked {res['switches_att']:.1f}")
        ok &= res["switches_att"] <= res["switches_clean"] + 2
    print("E3 market making, linear inventory skew, TIA-Alt on the mid-change coordinate")
    mk = lambda: make_env("market_making", dt=1 / 64, T=5.0)
    pol = Linear([[0.05, 0.3, 0.0], [-0.05, -0.3, 0.0]], lo=0.0, hi=1.0)
    pol_shift = lambda o: np.clip(pol(o) + 0.5, 0, 1)
    res = paired_eval(mk, pol_shift, TIAAlt(1.0, [1.0, 0.0, 0.0]), episodes=10)
    print(f"  re-quotes clean {res['switches_clean']:.1f} attacked {res['switches_att']:.1f};"
          f" fees clean {res['fees_clean']:.2f} attacked {res['fees_att']:.2f}")
    if "--rl" in sys.argv:
        from .train import train
        from .controllers import SB3Mean
        m = train("ppo", "portfolio", dict(dt=1 / 16, T=5.0), 4096, seed=0)
        print("  PPO path ok:", paired_eval(lambda: make_env("portfolio", dt=1 / 16, T=5.0),
                                           SB3Mean(m), TIAAlt(eps), episodes=2)["turnover_att"])
    print("SMOKE TEST", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
