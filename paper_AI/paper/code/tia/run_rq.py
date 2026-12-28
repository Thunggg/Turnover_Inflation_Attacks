"""Run one research question from a YAML config and append rows to a CSV file.

  python -m tia.run_rq configs/rq1_scaling.yaml

UNTESTED end to end in the build environment (needs torch + stable-baselines3).
The scripted-controller path (controllers: [linear, ss, hysteresis, cdz_linear]) is exercised by
`python -m tia.smoke_test`.
"""
import sys
import numpy as np
import yaml
from .envs import make_env
from .evaluate import paired_eval, append_csv
from .attacks import TIAAlt, TIAOutward, TIAFiniteDiff
from .controllers import SB3Mean, GatedMean, Hysteresis
from .wrapper import DeadZone, lipschitz_bound_linf, sb3_weights, certified_switch_bound


def build_controller(name, cfg, env_name, env_kwargs, seed):
    from .train import train
    steps, eps = cfg["train_steps"], cfg["eps_train"]
    if name == "ppo":
        return SB3Mean(train("ppo", env_name, env_kwargs, steps, seed)), None
    if name == "hyrl":
        m = train("ppo", env_name, env_kwargs, steps, seed)
        return Hysteresis(SB3Mean(m), cfg["hyrl_band"]), None
    if name in ("iappo", "iappo_adv"):
        m = train("iappo" if name == "iappo" else "advtrain", env_name, env_kwargs, steps, seed, eps)
        act_dim = make_env(env_name, **env_kwargs).action_space.shape[0]
        return GatedMean(m, act_dim), None
    if name == "cdz_ppo":
        m = train("ppo", env_name, env_kwargs, steps, seed)
        act_dim = make_env(env_name, **env_kwargs).action_space.shape[0]
        L = lipschitz_bound_linf(sb3_weights(m)) * act_dim     # l_inf -> l_1
        return DeadZone(SB3Mean(m), L, eps, cfg["margin"]), L
    raise ValueError(f"controller {name}: SA-PPO and Lipschitz-constrained baselines must be "
                     "trained with their reference implementations and loaded here")


def build_attack(name, eps, controller):
    if name == "alt":
        return TIAAlt(eps)
    if name == "outward":
        return TIAOutward(eps)
    if name == "fd":
        return TIAFiniteDiff(controller, eps)
    if name == "adaptive":
        return TIAFiniteDiff(controller, eps, steps=32, tau=getattr(controller, "tau", 0.0))
    raise ValueError(name)


def main(path):
    cfg = yaml.safe_load(open(path))
    for env_name in cfg["envs"]:
        for dt in cfg["dts"]:
            env_kwargs = dict(cfg.get("env_kwargs", {}).get(env_name, {}), dt=dt)
            for seed in range(cfg["seeds"]):
                for cname in cfg["controllers"]:
                    ctrl, L = build_controller(cname, cfg, env_name, env_kwargs, seed)
                    for aname in cfg["attacks"]:
                        for eps in cfg["eps"]:
                            res = paired_eval(lambda: make_env(env_name, **env_kwargs), ctrl,
                                              build_attack(aname, eps, ctrl), cfg["episodes"],
                                              seed0=10_000 * seed)
                            row = dict(rq=cfg["rq"], env=env_name, dt=dt, seed=seed,
                                       controller=cname, attack=aname, eps=eps,
                                       L_hat=L if L is not None else np.nan, **res)
                            append_csv(cfg["out"], row)
                            print(row)


if __name__ == "__main__":
    main(sys.argv[1])
