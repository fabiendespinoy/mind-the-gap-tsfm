"""Every constant that defines an experimental protocol, defined once.

Scripts import from here rather than declaring their own copy: a protocol constant that is
restated per script can drift between scripts, and a table cell computed under a different
horizon than its neighbours is not detectable from the number alone.

Nowcasting. A recording is cut into target windows of WINDOW steps at a stride of STRIDE; the
first CURRENT_CONTEXT steps of each window are the current context, which is what the model
predicts, and the remaining STRIDE steps are unused. The model is shown a REFERENCE_CONTEXT-step
window drawn at random from a different recording, optionally followed by DELIMITER all-NaN rows,
and then the current context with the target channel withheld.
"""

import numpy as np

# --- nowcasting --------------------------------------------------------------------------------
REFERENCE_CONTEXT = 1200    # length of the reference context drawn from another recording (C)
CURRENT_CONTEXT = 64        # length of the window predicted (H)
STRIDE = 16                 # step between consecutive target windows
WINDOW = CURRENT_CONTEXT + STRIDE   # extracted per target window; the last STRIDE steps are unused
DELIMITER = 64              # all-NaN rows between the reference and current contexts (L)
SEED = 42                   # reference-context draw seed of the reported runs

# Timestamp axis. The models that take one are positional rather than calendar-aware -- a Chronos-2
# forecast is byte-identical at 50ms and at 10min, and TabPFN without derived features is identical
# under true dates and under an artificial axis -- and Chronos-2's `predict_df` requires the current
# context to continue the reference context. The axis is therefore one unbroken grid from an
# arbitrary epoch at the dataset's true sampling interval: the spacing is real, the dates are not,
# and the discontinuity between the two contexts is carried by the NaN delimiter rather than by the
# axis.
EPOCH = "2000-01-01"

# --- Noise Test --------------------------------------------------------------------------------
# An instance is NOISE_COVARIATES independent i.i.d. Gaussian channels, min-max normalised to
# [0, 1] over the whole span, plus a target derived from a random subset of them through a random
# transform. The target is shown over NOISE_CONTEXT steps and predicted over NOISE_HORIZON, with
# the covariates known throughout. The target inherits the covariates' statistics, so its own
# history offers nothing beyond its median: whatever a model scores below the covariate-blind floor
# it obtained by reading across channels.
NOISE_COVARIATES = 6
NOISE_CONTEXT = 352
NOISE_HORIZON = 48
NOISE_INSTANCES = 100       # instances are seeds 0 .. NOISE_INSTANCES - 1

# The channels carry no calendar, so the timestamp axis only has to be a regular grid; this is the
# interval the reported runs used. Models that ignore timestamps are unaffected by it.
NOISE_FREQ = "50ms"

# Lagged variant: every source link receives a lag, drawn from 1 .. max_lag. A probability below 1
# would leave some links contemporaneous and blur the variable the sweep reports. The grid opens at
# zero, which is the contemporaneous construction itself, and closes past the point where the
# relation is no longer recoverable; it grows geometrically so that the interesting range, where a
# lag first starts to cost something, is resolved more finely than the tail.
NOISE_LAG_PROBABILITY = 1.0
NOISE_LAG_MAX = (0, 1, 4, 16, 32, 64)

# Distribution-shift variant. The horizon covariates are displaced by NOISE_SHIFT_SCALES[i], in
# normalised covariate units, along a direction that leaves the target unchanged to first order,
# and to second order where the curvature allows it;
# each displaced row is then projected back onto the target's level set, so the covariates leave
# the region the context covered while the target keeps its in-distribution values. The grid runs
# past the point where every model reaches the covariate-blind floor, and its spacing puts the four
# scales the manuscript anchors on -- 0, 0.5, 1, 2 -- exactly on grid points.
NOISE_SHIFT_SCALES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5)
NOISE_SHIFT_TOLERANCE = 1e-6    # convergence of the projection, as a fraction of the context range
NOISE_SHIFT_MAX_ITERS = 50

# A target drawing on a single covariate cannot be displaced without moving the target itself, so
# those instances admit no shift. They are excluded at every scale and for every model alike.
NOISE_MIN_SOURCES = 2

# Offset variant. A single covariate of white noise leads the target by exactly delta steps, and
# the horizon is delta steps long -- so every value the horizon needs lies in the context, and the
# task is to carry it across the forecast boundary rather than to infer a relation from covariates
# observed alongside it. The context is longer than the other variants' because the question is how
# far back a model can reach, and a short context would cap the answer before the model did.
OFFSET_CONTEXT = 1024
OFFSET_DELTAS = (1, 4, 16, 32, 64)
OFFSET_INSTANCES = 100      # instances are seeds 0 .. OFFSET_INSTANCES - 1
OFFSET_FREQ = "D"           # as inert here as NOISE_FREQ is there; this is what the reported runs used

# X-mind preemption. The offset construction at one lag, with real structure blended into the
# leading covariate: sqrt(1 - alpha) * noise + sqrt(alpha) * z(window), which preserves the unit
# variance, so alpha is the structured share of the covariate's variance. The target remains an
# exact delayed copy, so the covariate determines the horizon completely at every alpha and a
# model that reads it scores zero throughout; what alpha buys is a story the target's own history
# can tell instead. The grid runs to 1, where the covariate carries no noise at all.
#
# Each model is swept at a lag it demonstrably reads on the offset test. Chronos-2 is reported at
# XMIND_DELTA, the lag of Ghoroghchian et al.'s NVDA leading-covariate case, and also run at 4;
# TiRex-2 reads little at 16 (0.79 on the offset test) and is run at 1. The horizon equals the lag,
# so it belongs to the case rather than to the task, as in the offset variant.
XMIND_DELTA = 16
XMIND_DELTAS = (1, 4, 16)
XMIND_ALPHAS = tuple(round(0.05 * i, 2) for i in range(21))
XMIND_INSTANCES = 100
# A window is rejected when it is flat, or flat but for one burst -- its rolling standard deviation
# falling below this share of its own. Such a window is structure a model cannot use and noise the
# blend then understates, so it would report as preemption what is really a degenerate draw.
XMIND_REJECT_WINDOW = 96
XMIND_REJECT_RATIO = 0.05

# --- quantiles ---------------------------------------------------------------------------------
# The cross-model grid is Chronos-2's 21 native training levels; every model's output is saved on
# it. TiRex-2's head is a fixed 9-quantile regressor, so its 21-level file is an interpolation, and
# a clamp at the four levels outside 0.1-0.9. NATIVE9 is the grid on which no model's value is
# interpolated, and is what the reported quantile metric uses.
LEVELS = np.array([0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
                   0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99])
NATIVE9 = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

MEDIAN_LEVEL = 0.5
NATIVE9_MASK = np.isin(LEVELS, NATIVE9)
MEDIAN_MASK = LEVELS == MEDIAN_LEVEL
MEDIAN_INDEX = int(np.flatnonzero(MEDIAN_MASK)[0])

# --- metrics -----------------------------------------------------------------------------------
EPS = 1e-8                  # guards the ratio when both error terms vanish

assert NATIVE9_MASK.sum() == len(NATIVE9) and MEDIAN_INDEX == 10
