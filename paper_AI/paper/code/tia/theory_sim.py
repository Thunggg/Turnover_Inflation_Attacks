"""Numerical validation of Theorems A, B and C on synthetic diffusions (no learning).

Writes CSV files that the PGFPlots figures read directly:
  results/theory/thmA_frequency.csv   turnover vs. decision interval dt
  results/theory/thmB_phase.csv       interventions vs. eps / w for a reset band policy
  results/theory/thmC_wrapper.csv     wrapper switches vs. dt, with the certified bound

Run:  python -m tia.theory_sim --out ../results/theory --seeds 5
Runtime: about one minute on one CPU core.
"""
import argparse, os
import numpy as np


def ou_paths(rng, n_paths, n_steps, dt, theta, sigma, clip=2.0):
    """Euler scheme for dx = -theta * clip(x, -clip, clip) dt + sigma dW, x0 = 0.
    The drift is bounded by theta * clip, as Assumption 1 requires.
    Returns array (n_paths, n_steps + 1)."""
    x = np.zeros((n_paths, n_steps + 1))
    s = sigma * np.sqrt(dt)
    for k in range(n_steps):
        x[:, k + 1] = (x[:, k] - theta * np.clip(x[:, k], -clip, clip) * dt
                       + s * rng.standard_normal(n_paths))
    return x


def dead_zone(raw, tau):
    """Hold the previous action unless the raw action moved by more than tau.
    raw: (n_paths, n_steps + 1). Returns held actions and switch counts."""
    held = np.empty_like(raw)
    held[:, 0] = raw[:, 0]
    switches = np.zeros(raw.shape[0])
    cur = raw[:, 0].copy()
    for k in range(1, raw.shape[1]):
        sw = np.abs(raw[:, k] - cur) > tau
        cur = np.where(sw, raw[:, k], cur)
        switches += sw
        held[:, k] = cur
    return held, switches


def exp_A_C(rng, T, dts, eps, L, theta, sigma, margin, n_paths):
    """Linear policy pi(x) = L x on an OU state; alternating-sign attack."""
    rows = []
    for dt in dts:
        n = int(round(T / dt))
        x = ou_paths(rng, n_paths, n, dt, theta, sigma)
        sign = np.where(np.arange(n + 1) % 2 == 0, 1.0, -1.0)
        a_clean = L * x
        a_att = L * (x + eps * sign)
        to_clean = np.abs(np.diff(a_clean, axis=1)).sum(1)
        to_att = np.abs(np.diff(a_att, axis=1)).sum(1)
        # tracking loss: time integral of (a - pi(x))^2, a proxy for task-reward loss
        loss_att = ((a_att - a_clean) ** 2).sum(1) * dt
        tau = 2 * L * eps + L * margin
        h_clean, sw_clean = dead_zone(a_clean, tau)
        h_att, sw_att = dead_zone(a_att, tau)
        to_wr_att = np.abs(np.diff(h_att, axis=1)).sum(1)
        loss_wr_att = ((h_att - a_clean) ** 2).sum(1) * dt
        rows.append(dict(dt=dt, freq=1 / dt,
                         to_clean=to_clean.mean(), to_att=to_att.mean(),
                         to_wr_att=to_wr_att.mean(),
                         lower_A=max((T / dt) * (2 * L * eps) - to_clean.mean(), 0.0),
                         upper_A=(T / dt) * (2 * L * eps) + to_clean.mean(),
                         loss_att=loss_att.mean(), loss_wr_att=loss_wr_att.mean(),
                         sw_wr_clean=sw_clean.mean(), sw_wr_att=sw_att.mean(),
                         sw_raw_att=float(n)))
    return rows


def band_interventions(rng, T, dt, w, eps, sigma, n_paths):
    """Reset band policy on a Brownian deviation y: intervene iff |y_obs| >= w, then
    shift by -y_obs. Attack: delta = eps * sign(y) (push the observation outward)."""
    n = int(round(T / dt))
    y = np.zeros(n_paths)
    count = np.zeros(n_paths)
    for _ in range(n):
        y = y + sigma * np.sqrt(dt) * rng.standard_normal(n_paths)
        obs = y + eps * np.sign(y)
        hit = np.abs(obs) >= w
        y = np.where(hit, y - obs, y)
        count += hit
    return count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="../results/theory")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--paths", type=int, default=400)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    T, eps, L, theta, sigma, margin = 10.0, 0.05, 1.0, 1.0, 1.0, 0.1
    dts = [2.0 ** (-j) for j in range(1, 13)]

    # ---- Theorems A and C ---------------------------------------------------
    per_seed = [exp_A_C(np.random.default_rng(s), T, dts, eps, L, theta, sigma, margin, args.paths)
                for s in range(args.seeds)]
    keys = list(per_seed[0][0].keys())
    d = margin  # tau / L - 2 eps
    with open(os.path.join(args.out, "thmA_frequency.csv"), "w") as f:
        f.write(",".join(keys + [k + "_std" for k in keys[2:]] + ["boundC"]) + "\n")
        for i, dt in enumerate(dts):
            m = {k: np.mean([ps[i][k] for ps in per_seed]) for k in keys}
            sd = {k: np.std([ps[i][k] for ps in per_seed]) for k in keys[2:]}
            # Theorem C(ii), adapted attacker, scalar state, |drift| <= b = theta * clip:
            # E[SW] <= 2 b T / d + 4 sigma^2 T / d^2.
            b = theta * 2.0
            boundC = 2 * b * T / d + 4 * sigma ** 2 * T / d ** 2
            f.write(",".join([f"{m[k]:.6g}" for k in keys] + [f"{sd[k]:.6g}" for k in keys[2:]]
                             + [f"{boundC:.6g}"]) + "\n")

    # ---- Theorem B: phase transition in eps / w ------------------------------
    w, Tb = 0.5, 10.0
    ratios = np.round(np.arange(0.0, 1.0001, 0.05), 3)
    with open(os.path.join(args.out, "thmB_phase.csv"), "w") as f:
        f.write("ratio,eps,dt,count,count_std,rate,bound_i,pingpong\n")
        for dt in (1e-2, 1e-3):
            for r in ratios:
                e = r * w
                c = [band_interventions(np.random.default_rng(100 + s), Tb, dt, w, e, sigma,
                                        args.paths).mean() for s in range(args.seeds)]
                bound = 1 + sigma ** 2 * Tb / (w - 2 * e) ** 2 if 2 * e < w else float("nan")
                f.write(f"{r},{e:.4g},{dt},{np.mean(c):.6g},{np.std(c):.6g},"
                        f"{np.mean(c) / Tb:.6g},{bound:.6g},{Tb / dt:.6g}\n")

    # ---- Theorem B: frequency dependence on both sides of the threshold -------
    with open(os.path.join(args.out, "thmB_frequency.csv"), "w") as f:
        f.write("dt,freq,count_clean,count_below,count_above,count_robust\n")
        for dt in [2.0 ** (-j) for j in range(3, 12)]:
            vals = []
            for (ww, e) in ((w, 0.0), (w, 0.2 * w), (w, 0.6 * w), (w + 2 * 0.6 * w, 0.6 * w)):
                c = [band_interventions(np.random.default_rng(200 + s), Tb, dt, ww, e, sigma,
                                        args.paths).mean() for s in range(args.seeds)]
                vals.append(np.mean(c))
            f.write(f"{dt:.6g},{1 / dt:.6g}," + ",".join(f"{v:.6g}" for v in vals) + "\n")
    print("wrote CSV files to", args.out)


if __name__ == "__main__":
    main()
