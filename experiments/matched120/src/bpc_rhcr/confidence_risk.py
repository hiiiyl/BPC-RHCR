"""Binomial uncertainty conditional on a fixed simulated command and model."""
from functools import lru_cache
from numbers import Integral
import numpy as np
from scipy.stats import beta


@lru_cache(maxsize=4096)
def upper_bound(events, samples):
    if not isinstance(events, Integral) or not isinstance(samples, Integral) or not 0 <= events <= samples or samples < 1:
        raise ValueError("invalid binomial sample")
    return 1. if events == samples else float(beta.ppf(.95, events + 1, samples - events))


def bound_frequency(frequency, samples):
    events = round(frequency * samples)
    if abs(events - frequency * samples) > 1e-7:
        raise ValueError("risk is not a binomial sample frequency")
    return upper_bound(events, samples)


def stream_seed(seed, step, stage):
    return int(np.random.SeedSequence([seed, step, stage]).generate_state(1, dtype=np.uint64)[0])

