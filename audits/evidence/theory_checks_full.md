# Theory checks

mode: full; seed 0; 41 of 41 checks hold.

| check | statement | quantity | empirical | bound | holds | kind | tolerance | n | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lemma1_h=0.01 | Lemma 1 | E||x_t - x_s||_inf | 0.0814649 | 0.12 | yes | expectation | mean - 3 SE <= bound (SE = 0.00113) | 1600 | 2-d bounded-drift diffusion, Euler with 200 substeps |
| lemma1_h=0.1 | Lemma 1 | E||x_t - x_s||_inf | 0.297493 | 0.516228 | yes | expectation | mean - 3 SE <= bound (SE = 0.00402) | 1600 | 2-d bounded-drift diffusion, Euler with 200 substeps |
| lemma1_h=1.0 | Lemma 1 | E||x_t - x_s||_inf | 1.33358 | 3 | yes | expectation | mean - 3 SE <= bound (SE = 0.014) | 1600 | 2-d bounded-drift diffusion, Euler with 200 substeps |
| lemma2_c=0.2 | Lemma 2 | E[J_c] | 42.0625 | 50 | yes | expectation | mean - 3 SE <= bound (SE = 0.269) | 400 | Gaussian random walk, greedy stopping times |
| lemma2_c=0.5 | Lemma 2 | E[J_c] | 7.225 | 8 | yes | expectation | mean - 3 SE <= bound (SE = 0.111) | 400 | Gaussian random walk, greedy stopping times |
| lemma3_identity | Lemma 3 (telescoping identity) | max |lhs - rhs| | 3.88578e-15 | 1e-09 | yes | exact | 1e-9 | 200 | random finite MDPs, exact linear algebra |
| lemma3_bound | Lemma 3 / Thm 1(iii) / Thm 3(iii) | max |V^pi - V^mu| / bound | 0.267673 | 1 | yes | exact | ratio <= 1 | 200 | l_Q computed exactly on each MDP (Assumption 4 holds by construction) |
| lemma3_discount | proof of Lemma 3 | max dt/(1-e^{-beta dt}) - (1/beta + dt) | -0.00911683 | 0 | yes | exact | <= 0 | 200 |  |
| thm1_i_alternating_dt=0.0625 | Theorem 1(i) | E[TO_N] | 10.5295 | 22.8 | yes | expectation | mean - 3 SE <= bound (SE = 0.0714) | 400 |  |
| thm1_i_random_dt=0.0625 | Theorem 1(i) | E[TO_N] | 9.89264 | 22.8 | yes | expectation | mean - 3 SE <= bound (SE = 0.0697) | 400 |  |
| thm1_eq5_dt=0.0625 | Theorem 1(ii), Eq. (5) | paths violating Eq. (5) | 0 | 0 | yes | pathwise | exact | 400 | linear policy: l = L, D = R, p = 1 |
| thm1_ii_dt=0.0625 | Theorem 1(ii) | E[TO_N] under TIA-Alt | 10.5295 | -13.2 | yes | expectation | mean + 3 SE >= bound (SE = 0.0714) | 400 |  |
| thm1_i_alternating_dt=0.00195312 | Theorem 1(i) | E[TO_N] | 154.077 | 227.482 | yes | expectation | mean - 3 SE <= bound (SE = 0.105) | 400 |  |
| thm1_i_random_dt=0.00195312 | Theorem 1(i) | E[TO_N] | 74.2652 | 227.482 | yes | expectation | mean - 3 SE <= bound (SE = 0.089) | 400 |  |
| thm1_eq5_dt=0.00195312 | Theorem 1(ii), Eq. (5) | paths violating Eq. (5) | 0 | 0 | yes | pathwise | exact | 400 | linear policy: l = L, D = R, p = 1 |
| thm1_ii_dt=0.00195312 | Theorem 1(ii) | E[TO_N] under TIA-Alt | 154.077 | 79.7177 | yes | expectation | mean + 3 SE >= bound (SE = 0.105) | 400 |  |
| cor1_dt0 | Corollary 1 | |2 L rho(dt0) - l eps p| | 7.63278e-17 | 1e-12 | yes | exact | 1e-12 | 1 | dt0 = 0.00030258; condition holds below dt0 and fails above |
| thm2_i_outward_eps=0.0 | Theorem 2(i) | E[SW_N] | 18.3775 | 21 | yes | expectation | mean - 3 SE <= bound (SE = 0.178) | 400 |  |
| thm2_i_alternating_eps=0.0 | Theorem 2(i) | E[SW_N] | 18.58 | 21 | yes | expectation | mean - 3 SE <= bound (SE = 0.173) | 400 |  |
| thm2_i_random_eps=0.0 | Theorem 2(i) | E[SW_N] | 18.505 | 21 | yes | expectation | mean - 3 SE <= bound (SE = 0.179) | 400 |  |
| thm2_i_outward_eps=0.1 | Theorem 2(i) | E[SW_N] | 29.8725 | 56.5556 | yes | expectation | mean - 3 SE <= bound (SE = 0.23) | 400 |  |
| thm2_i_alternating_eps=0.1 | Theorem 2(i) | E[SW_N] | 29.15 | 56.5556 | yes | expectation | mean - 3 SE <= bound (SE = 0.228) | 400 |  |
| thm2_i_random_eps=0.1 | Theorem 2(i) | E[SW_N] | 23.7975 | 56.5556 | yes | expectation | mean - 3 SE <= bound (SE = 0.212) | 400 |  |
| thm2_i_outward_eps=0.2 | Theorem 2(i) | E[SW_N] | 80.29 | 501 | yes | expectation | mean - 3 SE <= bound (SE = 0.559) | 400 |  |
| thm2_i_alternating_eps=0.2 | Theorem 2(i) | E[SW_N] | 74.1 | 501 | yes | expectation | mean - 3 SE <= bound (SE = 0.53) | 400 |  |
| thm2_i_random_eps=0.2 | Theorem 2(i) | E[SW_N] | 41.9425 | 501 | yes | expectation | mean - 3 SE <= bound (SE = 0.328) | 400 |  |
| thm2_ii_pingpong | Theorem 2(ii) | paths in A_m without intervention at every step | 0 | 0 | yes | pathwise | exact | 400 | eps = 0.35, w = 0.5, m = 0.20; 400 of 400 paths in A_m |
| thm2_ii_probability | Theorem 2(ii) | P(A_m^c) | 0.0125 | 0.149317 | yes | expectation | freq - 3 SE <= bound | 8000 |  |
| prop1_fd_convergence | Proposition 1 (closed form vs ODE solve) | relative error at finest grid | 4.85244e-06 | 1e-05 | yes | convergence | error decreasing, observed order > 1.8, final <= 1e-5 | 4 | errors: 1.39e-02, 1.13e-03, 7.62e-05, 4.85e-06; observed order 1.99 |
| prop1_excess_identity | Proposition 1 | max |g(w) - g(w*) - formula| | 2.22045e-16 | 1e-12 | yes | exact | 1e-12 | 50 |  |
| prop1_robust_band | Proposition 1 | max excess(w*+2eps) - (8h/3) eps^2 | -6.97062e-06 | 0 | yes | exact | <= 0 | 4 |  |
| prop1_monte_carlo | Proposition 1 (renewal-reward cost, discrete monitoring) | MC long-run cost at dt=1e-3 | 0.180765 | 0.182795 | yes | expectation | |mean - g(w_corr)| <= 3 SE (SE = 0.000865) | 400 | g(w*) = 0.18257, g(w* + 0.5826 sigma sqrt(dt)) = 0.18280 |
| prop2_orders | Proposition 2 | paths with more orders than the bound | 0 | 0 | yes | pathwise | exact | 300 | orders smaller than S - s: 0 |
| thm3_i_linear_alternating | Theorem 3(i) | paths with SW_N > M_d(x) | 0 | 0 | yes | pathwise | exact | 60 | mean SW = 60.6, mean M_d = 158.8 |
| thm3_ii_linear_alternating | Theorem 3(ii) | E[SW_N] | 60.5667 | 880 | yes | expectation | mean - 3 SE <= bound (SE = 0.868) | 60 |  |
| thm3_i_linear_random | Theorem 3(i) | paths with SW_N > M_d(x) | 0 | 0 | yes | pathwise | exact | 60 | mean SW = 45.3, mean M_d = 158.8 |
| thm3_ii_linear_random | Theorem 3(ii) | E[SW_N] | 45.3167 | 880 | yes | expectation | mean - 3 SE <= bound (SE = 0.751) | 60 |  |
| thm3_i_linear_clairvoyant | Theorem 3(i) | paths with SW_N > M_d(x) | 0 | 0 | yes | pathwise | exact | 60 | mean SW = 45.0, mean M_d = 158.8 |
| thm3_ii_linear_clairvoyant | Theorem 3(ii), anticipating attack | E[SW_N] | 44.9667 | 3360 | yes | expectation | mean - 3 SE <= bound (SE = 0.764) | 60 |  |
| thm3_i_mlp_adaptive | Theorem 3(i) | paths with SW_N > M_d(x) | 0 | 0 | yes | pathwise | exact | 15 | tanh MLP 2-8-1, L_hat = 6.798 (product bound), adaptive corner attack |
| remark1 | Remark 1 | switches (should be N) | 200 | 200 | yes | exact | equality | 1 | tau = 1.5 L eps < 2 l eps, zero plant increments |
