"""Paired clean / attacked rollouts and the metrics reported in the paper."""
import csv, os
import numpy as np


def rollout(env, controller, attack=None, seed=0):
    """controller: callable obs -> action, optional .reset(). Returns a dict of episode sums."""
    if hasattr(controller, "reset"):
        controller.reset()
    if attack is not None:
        attack.reset()
    obs, _ = env.reset(seed=seed)
    prev = np.zeros(env.action_space.shape)
    tot = dict(task_return=0.0, turnover=0.0, switches=0.0, fees=0.0, steps=0)
    k, done = 0, False
    while not done:
        seen = attack(obs, prev, k) if attack is not None else obs
        act = np.asarray(controller(seen), float).reshape(env.action_space.shape)
        obs, _, term, trunc, info = env.step(act)
        tot["task_return"] += info["task_reward"]; tot["turnover"] += info["turnover"]
        tot["switches"] += info["switch"]; tot["fees"] += info["fee"]; tot["steps"] += 1
        prev, k, done = act, k + 1, term or trunc
    tot["net_return"] = tot["task_return"] - tot["fees"]
    return tot


def paired_eval(make_env, controller, attack, episodes=100, seed0=0):
    """Same plant-noise seed for the clean and the attacked episode; returns per-metric
    mean of clean, attacked and induced (= attacked - clean)."""
    keys = ["task_return", "net_return", "turnover", "switches", "fees"]
    acc = {f"{k}_{s}": [] for k in keys for s in ("clean", "att", "induced")}
    for e in range(episodes):
        c = rollout(make_env(), controller, None, seed0 + e)
        a = rollout(make_env(), controller, attack, seed0 + e)
        for k in keys:
            acc[f"{k}_clean"].append(c[k]); acc[f"{k}_att"].append(a[k])
            acc[f"{k}_induced"].append(a[k] - c[k])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def append_csv(path, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
