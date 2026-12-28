# Notation consistency check

Checked by reading every section and appendix against Table 3 (notation).

| Symbol | Defined | Used consistently | Note |
| --- | --- | --- | --- |
| x_t, x_k, Delta (macro `\dt`), T, N | Sec. 2 | yes | `dt` inside an SDE is the differential; the decision interval is always Delta |
| tilde x_k, delta_k, eps | Sec. 3 | yes | l_inf norm on observations throughout |
| pi, L, hat L | Sec. 2, 5.4, Ass. 2 | yes | L is the true constant in the theorems, hat L the bound used by the wrapper |
| l, v, D, p | Ass. 3 | yes | |
| a_k, bar a_k | Sec. 2, Alg. 1 | yes | Sec. 2 and Thm A use a_k for the executed action of the raw policy; with the wrapper the executed action is bar a_k. Stated in Thm A ("let the raw policy be executed") |
| TO_N, SW_N, C_N, kappa, K | Sec. 2 | yes | **kappa_0** (first intervention step, Thm B) reuses the letter kappa with a subscript; acceptable but could be renamed |
| G, beta, eta, l_Q, Q^pi_Delta, V^pi | Sec. 3, Ass. 4 | yes | G excludes switching cost everywhere |
| bar b, bar sigma, rho(Delta) | Ass. 1 | yes | sigma without bar is the scalar noise scale of Thm B and Prop. 1 |
| y_k, y_k^+, xi_k, w, w*, m, A_m | Sec. 6.3 | yes | w is the reset-to-trigger distance, said explicitly |
| tau, mu, d | Alg. 1, Thm C | yes | mu (margin) is distinct from the drift; the drift bound is bar b, never mu |
| M_d(x) | Def. 1 | yes | M_t, M_k also denote martingales in the proofs (Lemma 2, Thm B, Thm C): **overloaded letter M**; context separates them, renaming the martingale to Z would be cleaner |
| h | Prop. 1 | yes | holding-cost rate only |
| S, s | Prop. 2 | yes | |

Open items (cosmetic): rename kappa_0 and the martingale M to avoid the two overloads.
