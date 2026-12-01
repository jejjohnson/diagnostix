"""How good a prediction is, as functions that can be losses."""

from __future__ import annotations

from diagnostix._src.skill.categorical import (
    ContingencyTable,
    accuracy,
    contingency_table,
    critical_success_index,
    equitable_threat_score,
    false_alarm_ratio,
    frequency_bias,
    gerrity_score,
    heidke_skill_score,
    multicategory_table,
    odds_ratio,
    odds_ratio_skill_score,
    peirce_skill_score,
    probability_of_detection,
    probability_of_false_detection,
    success_ratio,
)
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
from diagnostix._src.skill.probability import (
    ROC,
    Discrimination,
    brier_score,
    discrimination,
    ranked_probability_score,
    roc,
    threshold_brier_score,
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
    "ContingencyTable",
    "DieboldMariano",
    "Discrimination",
    "PSDScore",
    "PhaseShift",
    "ROC",
    "RankUniformity",
    "Reliability",
    "SpreadSkill",
    "TripleCollocation",
    "accuracy",
    "band_rmse",
    "bias",
    "brier_score",
    "calibration_ranks",
    "contingency_table",
    "correlation",
    "coverage",
    "critical_success_index",
    "crps",
    "density_inversion_fraction",
    "diebold_mariano",
    "discrimination",
    "energy_score",
    "equitable_threat_score",
    "false_alarm_ratio",
    "frequency_bias",
    "geostrophic_imbalance",
    "gerrity_score",
    "gradient_difference",
    "heidke_skill_score",
    "mae",
    "multicategory_table",
    "nrmse_score",
    "odds_ratio",
    "odds_ratio_skill_score",
    "peirce_skill_score",
    "phase_shift_error",
    "probability_of_detection",
    "probability_of_false_detection",
    "psd_score",
    "qg_balance_residual",
    "r2_score",
    "rank_histogram",
    "rank_uniformity",
    "ranked_probability_score",
    "reliability",
    "resolved_scale",
    "rms_divergence",
    "rmse",
    "roc",
    "spread_skill",
    "success_ratio",
    "threshold_brier_score",
    "threshold_weighted_crps",
    "triple_collocation",
]
