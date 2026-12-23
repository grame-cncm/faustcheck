"""Measurements of a render shared by the claims scripts.

What a measure means for a library (which keys, which tolerances) stays in
the script; here are the computations two scripts would otherwise each write,
with one floor and one convention.
"""

import math

import numpy as np

FLOOR = 1e-300  # added to a magnitude or an energy before its logarithm


def rms(y):
    return np.sqrt(np.mean(y ** 2))


def cents(f, ref):
    """The interval from REF to F, in cents."""
    return 1200 * math.log2(f / ref)


def band_peak(mag, hz, lo, hi):
    """The largest bin of MAG strictly between LO and HI Hz (HZ: the frequency of each
    bin), and its offset in bins from a parabola through the log magnitudes of it and
    its neighbours: (bin, offset), or None when the largest bin is an edge of the band
    (no peak inside it)."""
    band = np.flatnonzero((hz > lo) & (hz < hi))
    k = band[np.argmax(mag[band])]
    if k in (band[0], band[-1]):
        return None
    a, b, c = np.log(mag[k - 1:k + 2] + FLOOR)
    return k, 0.5 * (a - c) / (a - 2 * b + c)


def blackman_harris(n):
    """4-term Blackman-Harris window: sidelobes at -92 dB, main lobe 4 bins wide each side."""
    t = 2 * np.pi * np.arange(n) / (n - 1)
    return 0.35875 - 0.48829 * np.cos(t) + 0.14128 * np.cos(2 * t) - 0.01168 * np.cos(3 * t)


def alias_db(y, sr, f0):
    """Energy outside the harmonics of f0 against the energy in them (dB), above 20 Hz.

    A Hann window would leak -55 dB of a pure sine past the mask, more than the
    best antialiased functions alias: Blackman-Harris, masked 8 bins each side."""
    x = y - y.mean()
    n = len(x)
    p = np.abs(np.fft.rfft(x * blackman_harris(n))) ** 2
    hz = np.fft.rfftfreq(n, 1 / sr)
    harm = np.zeros(len(p), bool)
    for k in range(1, int(sr / 2 / f0) + 1):
        harm |= np.abs(hz - k * f0) < 8 * sr / n
    above = hz > 20
    inside = p[above & harm].sum()
    return 10 * math.log10(max(p[above & ~harm].sum(), FLOOR) / max(inside, FLOOR))


def ratio(cents):
    """The factor of a frequency for an interval in CENTS."""
    return 2.0 ** (np.asarray(cents) / 1200)


def _differences(y, lags, begin, width):
    """The normalised difference, 1 - 2 cov / (var + var), between the WIDTH samples of Y from
    each index of BEGIN and those LAG samples later, for each of LAGS (lags x begins): 0 when
    the two are the same up to a constant, 1 when they have nothing in common."""
    total = np.concatenate([[0.0], np.cumsum(y)])
    square = np.concatenate([[0.0], np.cumsum(y * y)])
    end = begin + width
    first = total[end] - total[begin]
    first_var = square[end] - square[begin] - first ** 2 / width
    out = np.empty((len(lags), len(begin)))
    for i, lag in enumerate(lags):
        product = np.concatenate([[0.0], np.cumsum(y[:len(y) - lag] * y[lag:])])
        second = total[end + lag] - total[begin + lag]
        second_var = square[end + lag] - square[begin + lag] - second ** 2 / width
        cov = product[end] - product[begin] - first * second / width
        out[i] = 1 - 2 * cov / np.maximum(first_var + second_var, FLOOR)
    return out


PITCH_RANGE = (20.0, 5000.0)  # Hz: an asked pitch outside is not followed
PITCH_SPAN = 120.0            # cents: how far from the asked pitch the played one is searched
PITCH_WINDOW = 0.018          # seconds compared with the same a period later, at least
PITCH_PERIODS = 2.2           # and periods, at least: 53 ms at 41 Hz
PITCH_HARMONICS = (2, 3, 5)   # a sound that also repeats in 1/k of the period plays harmonic k


def pitch_near(y, sr, asked, hop=0.005):
    """The pitch of Y (one channel) near ASKED, the frequency asked at each of its samples (Hz),
    every HOP seconds: (times, cents, difference, level), or None when Y is too short or
    nothing within PITCH_RANGE is asked.

    - times: the start of each window (s). The pitch comes from the window and the same one
      a period later, all after that time: a note followed from its first sample is not mixed
      with the one before it;
    - cents: the pitch played against the one asked at the middle of what is compared; NaN
      when nothing is asked there, or when no period stands out within PITCH_SPAN;
    - difference: that of the two windows, 0 for a periodic sound, 1 for a noise or another
      pitch; a noise N dB under a tone gives 1 / (1 + 10^(N/10)): 0.2 at 6 dB, 0.09 at 10 dB;
    - level: the RMS of the first period (dB, its mean removed).

    The period is the lag of the smallest difference (_differences, the normalised square
    difference of McLeod and Wyvill, 2005), interpolated by a parabola: within 2 cents on a
    sawtooth from 41 Hz to 4.2 kHz at 44.1 kHz. For a high note several periods are compared
    (2.5 ms at least), for the resolution of the lag. A sound an octave above the asked
    pitch repeats at the asked period too: when 1/k of the period does as well as the period,
    the sound plays harmonic k and its cents say so (+1200)."""
    y = np.asarray(y, dtype=float)
    asked = np.where((asked >= PITCH_RANGE[0]) & (asked <= PITCH_RANGE[1]), asked, np.nan)
    if not np.isfinite(asked).any():
        return None
    low, high = np.nanmin(asked), np.nanmax(asked)
    periods = min(5, max(1, math.ceil(0.0025 * high)))
    width = int(round(max(PITCH_WINDOW, PITCH_PERIODS / low) * sr))
    span = float(ratio(PITCH_SPAN))
    longest = int((periods + 0.5) * sr / low * span) + 3
    begin = np.round(np.arange(0, len(y) - width - longest, hop * sr)).astype(int)
    if not len(begin):
        return None
    at = np.arange(len(begin))
    want = asked[begin + int((width + periods * sr / low) / 2)]
    lags = np.arange(max(1, int(periods * sr / high / span) - 1), int(periods * sr / low * span) + 3)
    diff = _differences(y, lags, begin, width)
    with np.errstate(invalid="ignore"):
        around = periods * sr / want
        inside = (lags[:, None] >= around / span) & (lags[:, None] <= around * span)
    dip = np.zeros_like(inside)
    dip[1:-1] = (diff[1:-1] <= diff[:-2]) & (diff[1:-1] <= diff[2:])
    masked = np.where(inside & dip, diff, np.inf)
    best = np.clip(masked.argmin(axis=0), 1, len(lags) - 2)
    found = np.isfinite(masked.min(axis=0))
    a, b, c = diff[best - 1, at], diff[best, at], diff[best + 1, at]
    curve = a - 2 * b + c
    offset = np.where(curve > 1e-15, 0.5 * (a - c) / np.where(curve > 1e-15, curve, 1.0), 0.0)
    difference = np.where(found, np.maximum(b - 0.25 * (a - c) * offset, 0.0), 1.0)
    period = (lags[best] + offset) / periods
    cents_off = np.full(len(begin), np.nan)
    cents_off[found] = 1200 * np.log2(sr / period[found] / want[found])
    if found.any():
        plain = found.copy()
        for k in PITCH_HARMONICS:
            lag = np.where(found, (periods + 1 / k) * period, periods * sr / high)
            near = np.arange(max(1, int(lag.min()) - 1), int(lag.max()) + 3)
            short = _differences(y, near, begin, width)
            i = np.clip(np.round(lag).astype(int) - near[0], 1, len(near) - 2)
            x = lag - near[i]
            a, b, c = short[i - 1, at], short[i, at], short[i + 1, at]
            value = b + 0.5 * x * (c - a) + 0.5 * x ** 2 * (a - 2 * b + c)
            hit = plain & (value < difference + 0.02)
            cents_off[hit] += 1200 * math.log2(k)
            plain &= ~hit
    one = max(int(hop * sr), int(sr / low))
    total = np.concatenate([[0.0], np.cumsum(y)])
    square = np.concatenate([[0.0], np.cumsum(y * y)])
    power = (square[begin + one] - square[begin]) / one - ((total[begin + one] - total[begin]) / one) ** 2
    return begin / sr, cents_off, difference, 10 * np.log10(np.maximum(power, FLOOR))
