"""tia: code for "Draining the Fee Budget: Turnover-Inflation Attacks on
Reinforcement-Learning Controllers and Certified Dead Zones".

The package implements the switching-cost environments (E1-E4 and the controlled
diffusion of Sec. 4), the turnover-inflation attacks (TIA-Alt, TIA-PGD, TIA-Adaptive),
impulse-aware PPO, adversarial training, the certified dead-zone wrapper (Algorithm 1),
the closed forms of every formal result of the draft, numerical checks of those results,
and experiment runners that write the CSV files the paper reads.

No paper-level result is shipped with the package: every number is produced by a run
that writes a run record (see ``tia.utils.provenance``).
"""

__version__ = "0.1.0"
PAPER_TITLE = (
    "Draining the Fee Budget: Turnover-Inflation Attacks on Reinforcement-Learning "
    "Controllers and Certified Dead Zones"
)

__all__ = ["PAPER_TITLE", "__version__"]
