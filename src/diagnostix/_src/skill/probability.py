"""Scores of a probability given to an event: Brier, RPS, ROC and discrimination."""

from __future__ import annotations

import dataclasses
from typing import Any

from jaxtyping import Float
from pipekit_array.arrays import (
    boolean_like,
    constants_like,
    divide_or_nan,
    floating_inputs,
    register_record,
    used_weights,
)
from pipekit_array.kernels import elementwise

from diagnostix._src.reduce import require_axis
from diagnostix._src.skill.bins import edges_table, membership
from diagnostix._src.skill.categorical import (
    contingency_table,
    probability_of_detection,
    probability_of_false_detection,
)
from diagnostix._src.skill.members import axes_of, ensemble_inputs, require_members
from diagnostix._src.skill.moments import Axis, paired_inputs
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = [
    "ROC",
    "Discrimination",
    "brier_score",
    "discrimination",
    "ranked_probability_score",
    "roc",
    "threshold_brier_score",
]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class ROC:
    """The relative operating characteristic of a probability.

    Attributes:
        false_alarm_rate: POFD of the forecast p ≥ t, at each threshold t.
        hit_rate: POD of the same forecast.
        area: The area under the curve through (1, 1), these points and (0, 0):
            1 is perfect and 0.5 no better than chance.
    """

    false_alarm_rate: Float[Any, "... threshold"]
    hit_rate: Float[Any, "... threshold"]
    area: Float[Any, "..."]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class Discrimination:
    """The distribution of a probability given the event and given none.

    Attributes:
        event: The share of the cases with the event in each bin.
        no_event: The share of those without it.
    """

    event: Float[Any, " bin"]
    no_event: Float[Any, " bin"]


@elementwise()
def brier_score(probability: ArrayLike, observed: ArrayLike) -> Any:
    """The Brier score of each case: the square error of a probability.

    BS = (p − o)², with o 1 where the event happened and 0 where not. 0 is
    perfect; a mean over cases is the Brier score of the forecast.

    Args:
        probability: p of the event, in [0, 1].
        observed: o, whether it happened: boolean, or 0 and 1, broadcast against
            ``probability``.

    Returns:
        The score of each case: a NumPy array, or a DataArray where an argument
        is one.

    Raises:
        BackendError: If an argument is of an unknown library.

    References:
        Brier (1950), Verification of forecasts expressed in terms of
        probability, Monthly Weather Review 78, 1–3.

    Examples:
        >>> brier_score([0.25, 1.0, 0.5], [False, True, True])
        array([0.0625, 0.    , 0.25  ])
    """
    _, (p, o) = floating_inputs(probability, observed)
    return (p - o) ** 2


def threshold_brier_score(
    ensemble: ArrayLike,
    observed: ArrayLike,
    thresholds: ArrayLike,
    *,
    member_axis: int = 0,
) -> Any:
    """The Brier score of an ensemble for exceeding each threshold.

    BS(t) = (p(t) − 1[y > t])², with p(t) = (1/E) ∑ₑ 1[xₑ > t] the share of the E
    members above t. Its integral over t is the CRPS of the members (Gneiting
    and Ranjan 2011).

    Args:
        ensemble: x, the members along ``member_axis``.
        observed: y, broadcast against the ensemble without that axis.
        thresholds: t, 1-D, in the unit of the fields.
        member_axis: The axis of the members.

    Returns:
        The score of each case and threshold, (*case, threshold). NaN where a
        member or the observation is.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis, or no member, or
            ``thresholds`` is not 1-D.

    References:
        Gneiting and Ranjan (2011), Comparing density forecasts using
        threshold- and quantile-weighted scoring rules, Journal of Business and
        Economic Statistics 29, 411–422.

    Examples:
        >>> import numpy as np
        >>> x = np.asarray([[1.0], [2.0], [3.0], [4.0]])
        >>> threshold_brier_score(x, [2.5], [0.0, 2.5, 3.5])
        array([[0.    , 0.25  , 0.0625]])
    """
    xp, x, y, _ = ensemble_inputs(ensemble, observed, member_axis=member_axis)
    t = constants_like(thresholds, x, xp)
    if t.ndim != 1:
        msg = f"'thresholds' must be 1-D, got shape {t.shape}"
        raise ValidationError(msg)
    n = float(x.shape[-1])
    # p(t) − o(t) = (∑ₑ 1[xₑ > t] − E o(t)) / E, a whole number over E, so that a
    # perfect forecast is 0 exactly, also where jit divides by E as a product
    above = xp.sum(xp.astype(x[..., None, :] > t[:, None], x.dtype), axis=-1)
    o = xp.astype(y[..., None] > t, x.dtype)
    score = ((above - n * o) / n) ** 2
    unknown = xp.any(xp.isnan(x), axis=-1) | xp.isnan(y)
    return xp.where(unknown[..., None], xp.full_like(score, xp.nan), score)


def ranked_probability_score(
    probabilities: ArrayLike,
    observed: ArrayLike,
    *,
    category_axis: int = -1,
    n_members: int | None = None,
) -> Any:
    """The ranked probability score of each case, over cumulative categories.

    RPS = ∑ₖ (Fₖ − Oₖ)², with Fₖ = ∑ᵢ₌₁ᵏ pᵢ and Oₖ = ∑ᵢ₌₁ᵏ oᵢ the cumulative
    probabilities of the forecast and the observation over the K ordered
    categories. 0 is perfect, and a forecast one category off scores less than
    one two off.

    With E members counted into the categories, the fair score of Ferro (2014)
    subtracts their sampling error, ∑ₖ Fₖ (1 − Fₖ) / (E − 1), so that a small
    ensemble scores on average as its distribution, as `crps` does.

    Args:
        probabilities: p of each category along ``category_axis``, in order.
        observed: o, 1 for the observed category and 0 for the others, of the
            shape of ``probabilities`` once broadcast.
        category_axis: The axis of the categories, of both.
        n_members: E ≥ 2, the number of members the probabilities were counted
            from, for the fair score; the score as it is if not given.

    Returns:
        The score of each case, without ``category_axis``. NaN where a
        probability or the observation is.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis, or ``n_members`` is below 2.

    References:
        Epstein (1969), A scoring system for probability forecasts of ranked
        categories, Journal of Applied Meteorology 8, 985–987. Ferro (2014),
        Fair scores for ensemble forecasts, Quarterly Journal of the Royal
        Meteorological Society 140, 1917–1923.

    Examples:
        >>> round(float(ranked_probability_score([0.2, 0.5, 0.3], [0, 1, 0])), 12)
        0.13
        >>> p = [0.25, 0.5, 0.25]  # one of four members in each outer category
        >>> float(ranked_probability_score(p, [0, 1, 0], n_members=4))
        0.0
    """
    if n_members is not None:
        require_members(n_members, 2, "a fair score")
    xp, (p, o) = floating_inputs(probabilities, observed)
    p, o = xp.broadcast_arrays(p, o)
    require_axis(p, category_axis)
    p, o = (xp.moveaxis(a, category_axis, -1) for a in (p, o))
    # Fₖ = ∑ᵢ₌₁ᵏ pᵢ, Oₖ = ∑ᵢ₌₁ᵏ oᵢ
    cumulative_p, cumulative_o = p[..., 0], o[..., 0]
    score = (cumulative_p - cumulative_o) ** 2
    spread = cumulative_p * (1.0 - cumulative_p)
    for k in range(1, p.shape[-1]):
        cumulative_p = cumulative_p + p[..., k]
        cumulative_o = cumulative_o + o[..., k]
        score = score + (cumulative_p - cumulative_o) ** 2
        spread = spread + cumulative_p * (1.0 - cumulative_p)
    if n_members is None:
        return score
    return score - spread / float(n_members - 1)


def roc(
    probability: ArrayLike,
    observed: ArrayLike,
    *,
    thresholds: ArrayLike,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> ROC:
    """The hit and false alarm rates of a probability by threshold, and their area.

    At threshold t the event is forecast where p ≥ t, and `contingency_table`
    counts the cases: the hit rate is `probability_of_detection` and the false
    alarm rate `probability_of_false_detection`. The area under the curve
    through (1, 1), the points in order of t and (0, 0) is by the trapezoid rule.

    Args:
        probability: p of the event.
        observed: Whether it happened: boolean, or 0 and 1, broadcast against
            ``probability``.
        thresholds: t, concrete and ascending, at least 2. Those in (0, 1] are
            the edges of probability bins; an ensemble of E members has the
            useful ones k / E.
        weights: w ≥ 0 of each case, broadcast against both; 1 if not given.
        valid: Which cases to count (True = count), broadcast against both. A
            NaN in a valid case gives NaN.
        axis: The axis or axes to pool; every one if not given.

    Returns:
        The rates (*rest, threshold) and the area (*rest). NaN where every case,
        or no case, was an event.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If ``thresholds`` is not 1-D, finite and ascending, or
            there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> out = roc(
        ...     [0.1, 0.4, 0.6, 0.9],
        ...     [False, False, True, True],
        ...     thresholds=[0.5, 1.0],
        ... )
        >>> out.hit_rate, out.false_alarm_rate, float(out.area)
        (array([1., 0.]), array([0., 0.]), 1.0)
    """
    table = edges_table(thresholds, "thresholds")
    xp, p, o, cells = paired_inputs(probability, observed, weights, valid, axis)
    pooled = tuple(range(p.ndim)) if axis is None else axes_of(p, axis)
    t = constants_like(table, p, xp)
    # the event is forecast where p ≥ t; a NaN is neither
    above = xp.astype(p[..., None] >= t, p.dtype)
    forecast = xp.where(xp.isnan(p)[..., None], p[..., None], above)
    counts = contingency_table(
        forecast,
        o[..., None],
        weights=cells.used[..., None],
        axis=pooled,
    )
    hit_rate = probability_of_detection(counts)
    false_alarm_rate = probability_of_false_detection(counts)
    # the curve from (1, 1) through each threshold to (0, 0)
    ones = xp.ones_like(hit_rate[..., :1])
    x = xp.concat([ones, false_alarm_rate, 0.0 * ones], axis=-1)
    y = xp.concat([ones, hit_rate, 0.0 * ones], axis=-1)
    area = xp.sum((x[..., :-1] - x[..., 1:]) * (y[..., :-1] + y[..., 1:]), axis=-1)
    return ROC(
        false_alarm_rate=false_alarm_rate,
        hit_rate=hit_rate,
        area=0.5 * area,
    )


def discrimination(
    probability: ArrayLike,
    observed: ArrayLike,
    *,
    edges: ArrayLike,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
) -> Discrimination:
    """The histograms of a probability given the event, and given none.

    hₖ = ∑ m w o 1[p ∈ Bₖ] / ∑ m w o for the event, and the same with 1 − o for
    none, with Bₖ the bins. A forecast that discriminates puts the two apart;
    one that does not gives them the same shape. `reliability` bins the same
    probabilities the other way round, by the event's frequency in each bin.

    Args:
        probability: p of each case, in [0, 1].
        observed: Whether the event happened, boolean or 0 and 1, broadcast
            against ``probability``.
        edges: The edges of the bins, concrete and ascending. A bin holds its
            lower edge, and the last its upper one too. A case outside them is
            in no bin.
        weights: w ≥ 0 of each case, broadcast; 1 if not given.
        valid: Which cases to use (True = use), broadcast. A NaN in a valid case
            makes every bin NaN.

    Returns:
        The two histograms, pooled over every case; NaN where no case had the
        event, or none lacked it.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If ``edges`` is not 1-D, finite and ascending.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> out = discrimination(
        ...     [0.1, 0.2, 0.9, 0.6],
        ...     [False, False, True, True],
        ...     edges=[0.0, 0.5, 1.0],
        ... )
        >>> out.event, out.no_event
        (array([0., 1.]), array([1., 0.]))
    """
    table = edges_table(edges)
    given = () if weights is None else (weights,)
    xp, (p, o, *w) = floating_inputs(probability, observed, *given, params=(valid,))
    m = () if valid is None else (boolean_like(valid, p, xp),)
    p, o, *rest = xp.broadcast_arrays(p, o, *w, *m)
    mask = rest.pop() if m else None
    used = used_weights(xp, p, rest.pop() if w else None, mask)
    if mask is not None:
        p, o = (xp.where(mask, a, xp.zeros_like(a)) for a in (p, o))
    p, o, used = (xp.reshape(a, (-1,)) for a in (p, o, used))
    member = xp.astype(membership(p, table, xp), p.dtype)
    # a probability that is not a number is in no bin, or in any of them
    unknown = xp.sum(xp.where(xp.isnan(p), p, xp.zeros_like(p)))

    def histogram(weight: Any) -> Any:
        counts = xp.sum(weight[:, None] * member, axis=0, dtype=p.dtype)
        return divide_or_nan(counts, xp.sum(weight), xp) + unknown

    return Discrimination(
        event=histogram(used * o), no_event=histogram(used * (1.0 - o))
    )
