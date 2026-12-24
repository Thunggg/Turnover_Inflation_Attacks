# Baseline adapters

The draft compares against SA-PPO (Zhang et al. 2020), Lipschitz-constrained policies (Barbara et al. 2024) and HyRL-style hysteresis (de Priester et al. 2022). The repository reimplements each one (labelled `reimplementation = true` in every output row) and provides adapters for the original code. Nothing is downloaded or vendored.

| Baseline | Reimplementation (default) | Adapter for the original | Status |
| --- | --- | --- | --- |
| SA-PPO | SB3 PPO plus the SA regulariser max over the eps-box of ||mu(o + delta) - mu(o)||^2 (PGD, 3 steps) after each rollout, alpha_1 = 1 | `baselines/external_wrappers.py::SAPPOReferenceAdapter` | stub until a policy is exported |
| Lipschitz policy | every policy-mean layer projected onto the l_inf row-norm ball of radius L^(1/n_layers) after each update; the product bound is then at most L (checked in `tests/test_agents.py`) | `LipschitzNetworkReferenceAdapter` | stub |
| HyRL-style hysteresis | hold the previous action unless the proposal moves by more than a band = k_noise x std of clean proposal changes (k_noise = 2); never certified (the band is not tied to the attack budget); for the RQ4 ratio its switches are divided by M_d with d = `cert_margin` | `HyRLReferenceAdapter` (original: two policies with switching logic) | stub |

## Export format expected by the adapters

A directory with:

* `policy.pt`: TorchScript module, float32 raw observations `(batch, obs_dim)` -> deterministic mean action `(batch, act_dim)`, clipped to the action bounds (stateful TorchScript for HyRL);
* `policy.json`: `{"obs_dim": int, "act_dim": int, "obs_scale": [..] | null, "lipschitz_linf_to_linf": float | null, "lipschitz_source": "constructed" | "estimated" | null, "reference": str, "env": str, "dt": float}`. Required keys: `obs_dim, act_dim, obs_scale, lipschitz_linf_to_linf, reference, env, dt`.

Without these files the adapter raises `FileNotFoundError` with a TODO; with a malformed `policy.json` it raises `ValueError`. `tests/test_baselines.py` checks both cases and loads a dummy export (a random network, not a reference policy) to check the schema.

## Dummies

`baselines/dummy.py` (`ZeroController`, `RandomController`) exist for tests only; their names start with `dummy_` and no config uses them as a baseline.
