# Climate

A field's annual cycle, and what is left without it.

Samples are grouped by slots of the year, integers 1 … `n_slots`. A daily climatology uses `calendar_day`, a leap-year calendar on which every date has one slot in every year: 29 February is 60 and 1 March is 61, always. Grouped by the day of the year instead, 1 March moves between two slots and every later date with it. Months are slots 1 … 12, and any other labels (seasons, weekdays, the days of a 360-day calendar) are the caller's.

```python
from diagnostix.climate import calendar_day, climatology, harmonic_climatology

day = calendar_day(month, day_of_month)
# x: (T, Ny, Nx); the years before 2020 only, so the score of 2020 is honest
daily = climatology(x, day, axis=0, base=year < 2020)
# a mean and three harmonics, defined on every day
cycle = harmonic_climatology(x, day, axis=0, base=year < 2020)
```

`anomaly` takes a climatology away from each sample and `add_climatology` gives it back, exactly. `linear_trend` and `detrend` centre the times before they square them, so days since 1950 do for float32 samples, and give no significance: that of a correlated series is a modelling choice. `running_mean` has an odd window, skips invalid samples, and is truncated at the ends unless the series wraps.

```python
from diagnostix.climate import add_climatology, anomaly, detrend

# x′ = x − x̄(d), without its trend
departure = detrend(anomaly(x, cycle, day, axis=0), days_since_1950, axis=0)
# back to x
x = add_climatology(anomaly(x, cycle, day, axis=0), cycle, day, axis=0)
```

The grouping is static: slots and the base period are concrete, and under JAX only the samples are traced. `valid` says which samples count (True = use); a NaN in a valid sample gives NaN.

29 February has a quarter of the samples of its neighbours, and a quarter of their weight in the harmonic fit and in `smooth_climatology`.

## Events

A marine heatwave is a run of at least five days above the 90th percentile of the season, with gaps of up to two days bridged ([Hobday et al., 2016](https://doi.org/10.1016/j.pocean.2015.12.014)). `percentile_climatology` gives the threshold, `runs` labels the days of each event, `events` says what each was like, and `event_errors` compares a forecast's events with the reference's:

```python
from diagnostix.climate import (
    event_errors,
    events,
    percentile_climatology,
    runs,
    smooth_climatology,
)

# sst, forecast: (T,), daily; the threshold and the mean of the same base period
mean = smooth_climatology(climatology(sst, day, base=year < 2020), 31)
p90 = smooth_climatology(percentile_climatology(sst, day, base=year < 2020), 31)
threshold = p90.mean[day - 1]
observed = events(sst, runs(sst > threshold), mean, day)
predicted = events(forecast, runs(forecast > threshold), mean, day)
# late onsets are positive; NaN where the forecast missed the event
errors = event_errors(predicted, observed)
```

The intensity is measured from the mean climatology, not from the threshold. A day that is NaN is not above the threshold, so a short gap of them is bridged and the mean and the peak become NaN; pass `valid=~np.isnan(sst)` to `runs` to end the event there instead. An event that touches an end of the record is `censored`: its onset or its end is not known. `runs` takes any state, so `runs(rain < 1.0, min_length=10, max_gap=0)` labels dry spells.

::: diagnostix.climate
    options:
      show_root_heading: false
      show_source: false
