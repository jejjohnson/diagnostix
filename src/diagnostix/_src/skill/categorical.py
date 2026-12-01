"""Contingency tables of events and categories, and the scores of each."""

from __future__ import annotations

import dataclasses
from types import ModuleType
from typing import Any

from jaxtyping import Float
from pipekit_array.arrays import (
    divide_or_nan,
    floating_inputs,
    namespace_of,
    register_record,
)

from diagnostix._src.skill.bins import edges_table, membership
from diagnostix._src.skill.members import axes_of
from diagnostix._src.skill.moments import Axis, paired_inputs
from diagnostix._typing import ArrayLike
from diagnostix.exceptions import ValidationError


__all__ = [
    "ContingencyTable",
    "accuracy",
    "contingency_table",
    "critical_success_index",
    "equitable_threat_score",
    "false_alarm_ratio",
    "frequency_bias",
    "gerrity_score",
    "heidke_skill_score",
    "multicategory_table",
    "odds_ratio",
    "odds_ratio_skill_score",
    "peirce_skill_score",
    "probability_of_detection",
    "probability_of_false_detection",
    "success_ratio",
]


@register_record
@dataclasses.dataclass(frozen=True, eq=False)
class ContingencyTable:
    """How often a forecast event and an observed one did and did not happen.

    Each count is a sum of weights, the number of cases without weights.

    Attributes:
        hits: a, forecast and observed.
        misses: c, observed but not forecast.
        false_alarms: b, forecast but not observed.
        correct_negatives: d, neither.
    """

    hits: Float[Any, "..."]
    misses: Float[Any, "..."]
    false_alarms: Float[Any, "..."]
    correct_negatives: Float[Any, "..."]


def contingency_table(
    forecast: ArrayLike,
    observed: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> ContingencyTable:
    """The 2×2 contingency table of a forecast event against an observed one.

    a = ∑ m w f o, b = ∑ m w f (1 − o), c = ∑ m w (1 − f) o and
    d = ∑ m w (1 − f)(1 − o), with f and o the forecast and observed events (1 or
    0) and m the validity.

    Args:
        forecast: f, whether the event was forecast: boolean, or 0 and 1.
        observed: o, whether it happened, broadcast against ``forecast``.
        weights: w ≥ 0 of each case, broadcast against both; 1 if not given.
        valid: Which cases to count (True = count), broadcast against both. A NaN
            in a valid case gives NaN.
        axis: The axis or axes to pool; every one if not given.

    Returns:
        The four counts, without the pooled axes.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If there is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> table = contingency_table(
        ...     [True, True, False, False, True], [True, False, True, False, True]
        ... )
        >>> float(table.hits), float(table.misses), float(table.false_alarms)
        (2.0, 1.0, 1.0)
        >>> float(table.correct_negatives)
        1.0
    """
    xp, f, o, cells = paired_inputs(forecast, observed, weights, valid, axis)

    def total(values: Any) -> Any:
        return xp.sum(cells.used * values, axis=axis, dtype=values.dtype)

    return ContingencyTable(
        hits=total(f * o),
        misses=total((1.0 - f) * o),
        false_alarms=total(f * (1.0 - o)),
        correct_negatives=total((1.0 - f) * (1.0 - o)),
    )


def multicategory_table(
    forecast: ArrayLike,
    observed: ArrayLike,
    *,
    edges: ArrayLike,
    weights: ArrayLike | None = None,
    valid: ArrayLike | None = None,
    axis: Axis = None,
) -> Any:
    """The K×K contingency table of a forecast and an observed value, by category.

    nᵢⱼ = ∑ m w 1[f ∈ Cᵢ] 1[o ∈ Cⱼ], with Cₖ the category between edges k and
    k + 1 and m the validity.

    Args:
        forecast: f, of any shape and unit.
        observed: o, broadcast against ``forecast``.
        edges: The K + 1 edges of the categories, concrete and ascending. A
            category holds its lower edge, and the last its upper one too. A case
            outside them is counted in none.
        weights: w ≥ 0 of each case, broadcast against both; 1 if not given.
        valid: Which cases to count (True = count), broadcast against both. A NaN
            in a valid case gives NaN.
        axis: The axis or axes to pool; every one if not given.

    Returns:
        n, of shape (*rest, K, K): the forecast category along the second-last
        axis and the observed one along the last.

    Raises:
        BackendError: If an argument is a DataArray or of another library.
        ValidationError: If ``edges`` is not 1-D, finite and ascending, or there
            is no such axis.
        ValueError: If ``valid`` is not boolean.

    Examples:
        >>> multicategory_table(
        ...     [0.5, 1.5, 2.5, 2.5], [0.5, 2.5, 2.5, 1.5], edges=[0, 1, 2, 3]
        ... )
        array([[1., 0., 0.],
               [0., 0., 1.],
               [0., 1., 1.]])
    """
    table = edges_table(edges)
    xp, f, o, cells = paired_inputs(forecast, observed, weights, valid, axis)
    pooled = tuple(range(f.ndim)) if axis is None else axes_of(f, axis)
    in_forecast = xp.astype(membership(f, table, xp), f.dtype)
    in_observed = xp.astype(membership(o, table, xp), f.dtype)
    # nᵢⱼ = ∑ m w 1[f ∈ Cᵢ] 1[o ∈ Cⱼ]
    pairs = in_forecast[..., :, None] * in_observed[..., None, :]
    counts = xp.sum(cells.used[..., None, None] * pairs, axis=pooled, dtype=f.dtype)
    # a value that is not a number is in no category, or in any of them
    unknown = xp.isnan(f) | xp.isnan(o)
    nan = xp.where(unknown, xp.full_like(f, xp.nan), xp.zeros_like(f))
    return counts + xp.sum(nan, axis=pooled)[..., None, None]


def probability_of_detection(table: ContingencyTable) -> Any:
    """The share of the observed events that were forecast, the hit rate.

    POD = a / (a + c). 1 is perfect.

    Args:
        table: The counts, from `contingency_table`.

    Returns:
        POD, NaN where no event was observed.

    Examples:
        >>> table = contingency_table([True, True, False], [True, False, True])
        >>> float(probability_of_detection(table))
        0.5
    """
    xp = namespace_of(table.hits)
    return divide_or_nan(table.hits, table.hits + table.misses, xp)


def false_alarm_ratio(table: ContingencyTable) -> Any:
    """The share of the forecast events that did not happen.

    FAR = b / (a + b). 0 is perfect.

    Args:
        table: The counts, from `contingency_table`.

    Returns:
        FAR, NaN where no event was forecast.

    Examples:
        >>> table = contingency_table([True, True, True], [True, False, False])
        >>> round(float(false_alarm_ratio(table)), 12)
        0.666666666667
    """
    xp = namespace_of(table.hits)
    return divide_or_nan(table.false_alarms, table.hits + table.false_alarms, xp)


def probability_of_false_detection(table: ContingencyTable) -> Any:
    """The share of the non-events that were forecast as events, the false alarm rate.

    POFD = b / (b + d). 0 is perfect.

    Args:
        table: The counts, from `contingency_table`.

    Returns:
        POFD, NaN where every case was an event.

    Examples:
        >>> table = contingency_table(
        ...     [True, False, False, True], [True, False, False, False]
        ... )
        >>> round(float(probability_of_false_detection(table)), 12)
        0.333333333333
    """
    xp = namespace_of(table.hits)
    non_events = table.false_alarms + table.correct_negatives
    return divide_or_nan(table.false_alarms, non_events, xp)


def success_ratio(table: ContingencyTable) -> Any:
    """The share of the forecast events that happened.

    SR = a / (a + b) = 1 − FAR. 1 is perfect.

    Args:
        table: The counts, from `contingency_table`.

    Returns:
        SR, NaN where no event was forecast.

    Examples:
        >>> table = contingency_table(
        ...     [True, True, True, False], [True, False, False, True]
        ... )
        >>> round(float(success_ratio(table)), 12)
        0.333333333333
    """
    xp = namespace_of(table.hits)
    return divide_or_nan(table.hits, table.hits + table.false_alarms, xp)


def critical_success_index(table: ContingencyTable) -> Any:
    """The hits over every case in which the event was forecast or observed.

    CSI = a / (a + b + c), the threat score. 1 is perfect, and correct negatives
    do not count.

    Args:
        table: The counts, from `contingency_table`.

    Returns:
        CSI, NaN where the event was neither forecast nor observed.

    Examples:
        >>> table = contingency_table(
        ...     [True, True, False, False], [True, False, True, False]
        ... )
        >>> round(float(critical_success_index(table)), 12)
        0.333333333333
    """
    xp = namespace_of(table.hits)
    either = table.hits + table.misses + table.false_alarms
    return divide_or_nan(table.hits, either, xp)


def equitable_threat_score(table: ContingencyTable) -> Any:
    """The critical success index less the hits a random forecast would score.

    ETS = (a − aᵣ) / (a + b + c − aᵣ), with aᵣ = (a + c)(a + b) / N the hits of a
    random forecast of the same frequency, the Gilbert skill score. 1 is
    perfect, 0 is no better than chance, and it is at least −1/3.

    Args:
        table: The counts, from `contingency_table`.

    Returns:
        ETS, NaN where it is 0 / 0.

    Examples:
        >>> table = contingency_table(
        ...     [True, True, False, False], [True, False, True, False]
        ... )
        >>> float(equitable_threat_score(table))  # a random forecast
        0.0
    """
    xp = namespace_of(table.hits)
    a, b, c = table.hits, table.false_alarms, table.misses
    total = a + b + c + table.correct_negatives
    # aᵣ = (a + c)(a + b) / N
    random_hits = divide_or_nan((a + c) * (a + b), total, xp)
    return divide_or_nan(a - random_hits, a + b + c - random_hits, xp)


def frequency_bias(table: ContingencyTable) -> Any:
    """How often the event was forecast over how often it happened.

    FBI = (a + b) / (a + c). 1 is unbiased, above 1 forecasts it too often.

    Args:
        table: The counts, from `contingency_table`.

    Returns:
        FBI, NaN where no event was observed.

    Examples:
        >>> table = contingency_table(
        ...     [True, True, True, False], [True, False, True, False]
        ... )
        >>> float(frequency_bias(table))
        1.5
    """
    xp = namespace_of(table.hits)
    forecast = table.hits + table.false_alarms
    return divide_or_nan(forecast, table.hits + table.misses, xp)


def odds_ratio(table: ContingencyTable) -> Any:
    """The odds of a hit over the odds of a false alarm.

    θ = a d / (b c). 1 is no skill, and larger is better.

    Args:
        table: The counts, from `contingency_table`.

    Returns:
        θ, NaN where b c is 0.

    Examples:
        >>> table = contingency_table(
        ...     [True, True, True, False, False, False],
        ...     [True, True, False, True, False, False],
        ... )
        >>> float(odds_ratio(table))  # 2 · 2 / (1 · 1)
        4.0
    """
    xp = namespace_of(table.hits)
    concordant = table.hits * table.correct_negatives
    return divide_or_nan(concordant, table.false_alarms * table.misses, xp)


def odds_ratio_skill_score(table: ContingencyTable) -> Any:
    """The odds ratio mapped onto [−1, 1], Yule's Q.

    Q = (a d − b c) / (a d + b c) = (θ − 1) / (θ + 1). 1 is perfect, 0 is no
    skill.

    Args:
        table: The counts, from `contingency_table`.

    Returns:
        Q, NaN where a d + b c is 0.

    Examples:
        >>> table = contingency_table(
        ...     [True, True, True, False, False, False],
        ...     [True, True, False, True, False, False],
        ... )
        >>> float(odds_ratio_skill_score(table))  # (4 − 1) / (4 + 1)
        0.6
    """
    xp = namespace_of(table.hits)
    concordant = table.hits * table.correct_negatives
    discordant = table.false_alarms * table.misses
    return divide_or_nan(concordant - discordant, concordant + discordant, xp)


def accuracy(table: ContingencyTable | ArrayLike) -> Any:
    """The share of the cases whose category was forecast right.

    A = ∑ᵢ nᵢᵢ / N, the proportion correct. 1 is perfect.

    Args:
        table: The counts, from `contingency_table`, or n of shape (*rest, K, K)
            from `multicategory_table`.

    Returns:
        A, NaN where there is no case.

    Raises:
        BackendError: If ``table`` is a DataArray or of another library.
        ValidationError: If ``table`` is not square in its last two axes.

    Examples:
        >>> float(accuracy([[3.0, 1.0], [0.0, 4.0]]))
        0.875
    """
    xp, n = _square(table)
    return divide_or_nan(_correct(xp, n), _total(xp, n), xp)


def heidke_skill_score(table: ContingencyTable | ArrayLike) -> Any:
    """The accuracy less that of chance, over its largest possible gain.

    HSS = (A − E) / (1 − E), with E = ∑ᵢ pᵢ qᵢ the accuracy of a random forecast,
    and pᵢ and qᵢ the shares of the cases forecast and observed in category i.
    1 is perfect and 0 no better than chance. For two categories it is
    2 (a d − b c) / ((a + c)(c + d) + (a + b)(b + d)).

    Args:
        table: The counts, from `contingency_table`, or n of shape (*rest, K, K)
            from `multicategory_table`.

    Returns:
        HSS, NaN where it is 0 / 0.

    Raises:
        BackendError: If ``table`` is a DataArray or of another library.
        ValidationError: If ``table`` is not square in its last two axes.

    Examples:
        >>> float(heidke_skill_score([[1.0, 1.0], [1.0, 1.0]]))  # chance
        0.0
        >>> float(heidke_skill_score([[2.0, 0.0], [0.0, 2.0]]))
        1.0
    """
    xp, n = _square(table)
    total = _total(xp, n)
    hit = divide_or_nan(_correct(xp, n), total, xp)
    chance = _chance(xp, n, total)
    return divide_or_nan(hit - chance, 1.0 - chance, xp)


def peirce_skill_score(table: ContingencyTable | ArrayLike) -> Any:
    """The accuracy less that of chance, over that of a forecast unbiased by design.

    PSS = (A − E) / (1 − ∑ᵢ qᵢ²), with E = ∑ᵢ pᵢ qᵢ, and pᵢ and qᵢ the shares of
    the cases forecast and observed in category i; the Hanssen–Kuipers score,
    or true skill statistic. For two categories it is POD − POFD. 1 is perfect
    and 0 no better than chance.

    Args:
        table: The counts, from `contingency_table`, or n of shape (*rest, K, K)
            from `multicategory_table`.

    Returns:
        PSS, NaN where every case was observed in one category.

    Raises:
        BackendError: If ``table`` is a DataArray or of another library.
        ValidationError: If ``table`` is not square in its last two axes.

    Examples:
        >>> table = contingency_table(
        ...     [True, True, False, False], [True, False, False, False]
        ... )
        >>> round(float(peirce_skill_score(table)), 12)  # 1 − 1/3
        0.666666666667
    """
    xp, n = _square(table)
    total = _total(xp, n)
    hit = divide_or_nan(_correct(xp, n), total, xp)
    observed = divide_or_nan(xp.sum(n, axis=-2), total[..., None], xp)
    chance = _chance(xp, n, total)
    return divide_or_nan(hit - chance, 1.0 - xp.sum(observed**2, axis=-1), xp)


def gerrity_score(table: ContingencyTable | ArrayLike) -> Any:
    """The equitable score of ordered categories that rewards a near miss.

    GS = ∑ᵢⱼ nᵢⱼ sᵢⱼ / N, with the symmetric scoring matrix, for i ≤ j,

    sᵢⱼ = (∑ᵣ₌₁ⁱ⁻¹ 1/aᵣ − (j − i) + ∑ᵣ₌ⱼᴷ⁻¹ aᵣ) / (K − 1), aᵣ = (1 − Qᵣ) / Qᵣ,

    and Qᵣ the share of the cases observed in categories 1 to r (Gerrity 1992).
    1 is perfect and 0 is no better than chance, or than always the same
    category. For two categories it is the Peirce skill score.

    Args:
        table: The counts, from `contingency_table`, or n of shape (*rest, K, K)
            from `multicategory_table`, with the categories in order.

    Returns:
        GS, NaN where the first or the last category was never observed.

    Raises:
        BackendError: If ``table`` is a DataArray or of another library.
        ValidationError: If ``table`` is not square in its last two axes.

    References:
        Gerrity (1992), A note on Gandin and Murphy's equitable skill score,
        Monthly Weather Review 120, 2709–2712.

    Examples:
        >>> table = [[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]]
        >>> round(float(gerrity_score(table)), 12)
        0.52380952381
    """
    xp, n = _square(table)
    k = n.shape[-1]
    total = _total(xp, n)
    observed = xp.sum(n, axis=-2)
    # aᵣ = (1 − Qᵣ) / Qᵣ, r = 1 … K − 1
    below = xp.zeros_like(total)
    odds = []
    for r in range(k - 1):
        below = below + observed[..., r]
        odds.append(divide_or_nan(total - below, below, xp))
    inverse = [divide_or_nan(xp.ones_like(a), a, xp) for a in odds]
    score = xp.zeros_like(total)
    for i in range(k):
        for j in range(k):
            low, high = min(i, j), max(i, j)
            # sᵢⱼ = (∑ᵣ₌₁ⁱ⁻¹ 1/aᵣ − (j − i) + ∑ᵣ₌ⱼᴷ⁻¹ aᵣ) / (K − 1)
            s = sum(inverse[:low], xp.zeros_like(total)) - float(high - low)
            s = (s + sum(odds[high:], xp.zeros_like(total))) / float(k - 1)
            score = score + n[..., i, j] * s
    return divide_or_nan(score, total, xp)


def _square(table: ContingencyTable | ArrayLike) -> tuple[ModuleType, Any]:
    """The namespace, and the counts as a K×K table (forecast, observed).

    Raises:
        ValidationError: If the table is not square in its last two axes.
    """
    if isinstance(table, ContingencyTable):
        xp = namespace_of(table.hits)
        no = xp.stack([table.correct_negatives, table.misses], axis=-1)
        yes = xp.stack([table.false_alarms, table.hits], axis=-1)
        return xp, xp.stack([no, yes], axis=-2)
    xp, (n,) = floating_inputs(table)
    if n.ndim < 2 or n.shape[-1] != n.shape[-2] or n.shape[-1] < 2:
        msg = f"'table' must be K×K in its last two axes, K ≥ 2, got {n.shape}"
        raise ValidationError(msg)
    return xp, n


def _total(xp: ModuleType, n: Any) -> Any:
    """N = ∑ᵢⱼ nᵢⱼ."""
    return xp.sum(n, axis=(-2, -1))


def _correct(xp: ModuleType, n: Any) -> Any:
    """∑ᵢ nᵢᵢ."""
    return sum((n[..., i, i] for i in range(1, n.shape[-1])), n[..., 0, 0])


def _chance(xp: ModuleType, n: Any, total: Any) -> Any:
    """E = ∑ᵢ pᵢ qᵢ, the accuracy of a random forecast of the same shares."""
    forecast = divide_or_nan(xp.sum(n, axis=-1), total[..., None], xp)
    observed = divide_or_nan(xp.sum(n, axis=-2), total[..., None], xp)
    return xp.sum(forecast * observed, axis=-1)
