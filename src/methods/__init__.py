"""Method steps of Sec. 5: dead-zone wrapper (Algorithm 1), band policies, Lipschitz
bounds, impulse-aware PPO gating. Adversarial training lives in ``tia.agents``."""

from .band_policy import ResetBandController, SSController, reset_band_interventions, simulate_reset_band
from .dead_zone import Certificate, DeadZoneWrapper, action_distance, dead_zone_path
from .iappo import GatedActionEnv, GatedController
from .lipschitz import (
    MLPSpec,
    empirical_local_slope,
    ibp_local_change_bound,
    ibp_output_box,
    layer_norm_linf,
    mlp_lipschitz_bound,
    project_rows_linf,
)

__all__ = [
    "Certificate", "DeadZoneWrapper", "GatedActionEnv", "GatedController", "MLPSpec", "ResetBandController",
    "SSController", "action_distance", "dead_zone_path", "empirical_local_slope", "ibp_local_change_bound",
    "ibp_output_box", "layer_norm_linf", "mlp_lipschitz_bound", "project_rows_linf",
    "reset_band_interventions", "simulate_reset_band",
]
