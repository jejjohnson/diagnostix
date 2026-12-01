"""How good a prediction is, as functions that can be losses."""

from __future__ import annotations

from diagnostix._src.skill.collocation import TripleCollocation, triple_collocation
from diagnostix._src.skill.comparison import DieboldMariano, diebold_mariano
from diagnostix._src.skill.ensemble import (
    SpreadSkill,
    crps,
    energy_score,
    spread_skill,
    threshold_weighted_crps,
)
from diagnostix._src.skill.physical import (
    density_inversion_fraction,
    geostrophic_imbalance,
    qg_balance_residual,
    rms_divergence,
)
from diagnostix._src.skill.pointwise import (
    bias,
    correlation,
    mae,
    nrmse_score,
    r2_score,
    rmse,
)
from diagnostix._src.skill.ranks import (
    RankUniformity,
    Reliability,
    calibration_ranks,
    coverage,
    rank_histogram,
    rank_uniformity,
    reliability,
)
from diagnostix._src.skill.spectral import (
    PSDScore,
    band_rmse,
    psd_score,
    resolved_scale,
)
from diagnostix._src.skill.structural import (
    PhaseShift,
    gradient_difference,
    phase_shift_error,
)


__all__ = [
    "DieboldMariano",
    "PSDScore",
    "PhaseShift",
    "RankUniformity",
    "Reliability",
    "SpreadSkill",
    "TripleCollocation",
    "band_rmse",
    "bias",
    "calibration_ranks",
    "correlation",
    "coverage",
    "crps",
    "density_inversion_fraction",
    "diebold_mariano",
    "energy_score",
    "geostrophic_imbalance",
    "gradient_difference",
    "mae",
    "nrmse_score",
    "phase_shift_error",
    "psd_score",
    "qg_balance_residual",
    "r2_score",
    "rank_histogram",
    "rank_uniformity",
    "reliability",
    "resolved_scale",
    "rms_divergence",
    "rmse",
    "spread_skill",
    "threshold_weighted_crps",
    "triple_collocation",
]
