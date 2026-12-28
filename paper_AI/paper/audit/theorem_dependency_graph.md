# Theorem dependency graph

```
Ass. 1 (bounded increments) --> Lemma 1 (increment bound) --> Thm A(i),(ii)
                                                          \-> Thm C(ii)
Ass. 2 (Lipschitz policy) ----------------------------------> Thm A(i),(ii),(iii); Thm C(i),(ii),(iii)
Ass. 3 (local strict monotonicity, occupancy p) ------------> Thm A(ii); Remark 1
Ass. 4 (action-Lipschitz task value) --> Lemma 3 (performance difference) --> Thm A(iii); Thm C(iii)
Lemma 2 (counting large martingale moves) ------------------> Thm B(i); Thm C(ii)
Thm A(ii) --> Corollary 1 (Lipschitz regularisation does not remove the rate)
Thm B(i)  --> Proposition 1 (price of a robust band; also uses Dynkin + renewal-reward)
(no dependency) Proposition 2 (one-sided bands are immune)

Experiments:
Thm A  --> Fig. 3 (frequency scaling), RQ1, RQ2
Thm B, Prop. 1 --> Fig. 5 (phase transition, widened band), RQ1
Prop. 2 --> E2 one-sided vs two-sided inventory (RQ1, planned)
Thm C  --> Fig. 6 (switch count vs bound), RQ3, RQ4
```

The same graph is drawn as Figure 8 (Appendix A); Proposition 2 is omitted from the drawing because it uses no assumption or lemma.
