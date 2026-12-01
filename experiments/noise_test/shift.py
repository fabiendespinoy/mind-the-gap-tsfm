"""The distribution-shift variant: covariates pushed out of the range the relation was learned from.

An in-context-learned relation is only useful if it survives outside the covariate region it was
learned in, which is the first thing deployment data stops respecting. This variant tests that
directly. Each instance starts from its contemporaneous counterpart at the same seed, the context
is left untouched, and only the horizon covariates are displaced -- by a distance rho in normalised
covariate units, along a direction chosen so that the target does not move.

Holding the target fixed is what makes the result attributable. If the target moved too, a rising
error could simply mean the model was asked for values outside the range it had seen, which is
ordinary extrapolation and not a statement about cross-variate skill. Here the target keeps its
in-distribution values to numerical precision, so what changed is only where the covariates live.

Three steps, in order:

  direction   The displacement is confined to the channels the target actually depends on --
              moving a distractor leaves the target unchanged trivially while the informative
              covariates stay in distribution, which would test nothing. Within that subspace it
              lies in the null space of the target's gradient, so the sources move in a
              compensating combination, and among those directions it takes the one that also
              cancels the second-order change where one exists, and otherwise the flattest.
  projection  Second order is not enough at large rho for a strongly nonlinear relation, so every
              displaced row is Newton-projected back onto the level set of its original target
              value. The residual is recorded per instance rather than assumed.
  retention   A target with a single source cannot be displaced at all, so those instances are
              excluded -- identically at every rho and for every model.

Because the displacement's direction and sign depend only on the seed, the sweep over rho rescales
one fixed displacement per instance rather than drawing a new one at each scale.
"""

import numpy as np

from utils.protocol import (NOISE_CONTEXT, NOISE_COVARIATES, NOISE_HORIZON, NOISE_INSTANCES,
                            NOISE_MIN_SOURCES, NOISE_SHIFT_MAX_ITERS, NOISE_SHIFT_SCALES,
                            NOISE_SHIFT_TOLERANCE)
from utils import dag as dag_module
from experiments.noise_test import data

# Step sizes of the central differences. Small enough that the truncation error is negligible
# against the curvature being measured, large enough to stay clear of float32 cancellation -- the
# relation's inputs are rounded to float32, as they are everywhere else (its arithmetic is float64).
JACOBIAN_STEP = 1e-4
HESSIAN_STEP = 1e-3

TARGET_COLUMN = NOISE_COVARIATES        # the derived channel's index within a row


def evaluate(dag, point):
    """The relation at one covariate row."""
    row = np.asarray(point, dtype=np.float32).reshape(1, NOISE_COVARIATES)
    return float(dag_module.apply_dag(row, dag)[0, TARGET_COLUMN])


def jacobian(dag, point, step=JACOBIAN_STEP):
    """Gradient of the relation at `point`, by central differences."""
    gradient = np.zeros(NOISE_COVARIATES, dtype=np.float64)
    centre = np.asarray(point, dtype=np.float64)
    for k in range(NOISE_COVARIATES):
        unit = np.zeros(NOISE_COVARIATES, dtype=np.float64)
        unit[k] = 1.0
        gradient[k] = (evaluate(dag, centre + step * unit)
                       - evaluate(dag, centre - step * unit)) / (2.0 * step)
    return gradient


def hessian(dag, point, step=HESSIAN_STEP):
    """Curvature of the relation at `point`, by central second differences.

    Valid for a pointwise relation, which is why this variant runs only on contemporaneous
    instances: with lags the target at a step is not a function of the covariates at that step.
    """
    centre = np.asarray(point, dtype=np.float64)
    at_centre = evaluate(dag, centre)
    curvature = np.zeros((NOISE_COVARIATES, NOISE_COVARIATES), dtype=np.float64)
    for i in range(NOISE_COVARIATES):
        ei = np.zeros(NOISE_COVARIATES)
        ei[i] = 1.0
        curvature[i, i] = (evaluate(dag, centre + step * ei) - 2.0 * at_centre
                           + evaluate(dag, centre - step * ei)) / (step ** 2)
        for j in range(i + 1, NOISE_COVARIATES):
            ej = np.zeros(NOISE_COVARIATES)
            ej[j] = 1.0
            mixed = (evaluate(dag, centre + step * (ei + ej))
                     - evaluate(dag, centre + step * (ei - ej))
                     - evaluate(dag, centre + step * (-ei + ej))
                     + evaluate(dag, centre - step * (ei + ej)))
            curvature[i, j] = curvature[j, i] = mixed / (4.0 * step ** 2)
    return curvature


def displacement(gradient, curvature, sources, rng, scale):
    """The horizon displacement: `scale` in length, supported on the source channels, target-neutral.

    Within the source subspace the null space of the gradient holds the directions along which the
    target is unchanged to first order. Among them this picks the flattest to second order: where
    the projected curvature is indefinite a direction of exactly zero second-order drift exists and
    is taken, and otherwise the smallest-curvature eigenvector is. What drift survives is removed
    row by row by `project`.

    Fewer than two sources leaves no such direction, so the displacement is zero and the instance
    carries no shift.
    """
    subspace = list(sources)
    if len(subspace) < NOISE_MIN_SOURCES:
        return np.zeros(NOISE_COVARIATES, dtype=np.float32)

    width = len(subspace)
    restricted_gradient = gradient[subspace]
    restricted_curvature = curvature[np.ix_(subspace, subspace)]

    if np.linalg.norm(restricted_gradient) < 1e-8:
        # the target is locally insensitive to its own sources: any direction in them will do
        direction = rng.standard_normal(width)
    else:
        _, _, right = np.linalg.svd(restricted_gradient.reshape(1, width), full_matrices=True)
        null_space = right[1:].T
        projected = null_space.T @ restricted_curvature @ null_space
        projected = 0.5 * (projected + projected.T)            # symmetrise against rounding
        eigenvalues, eigenvectors = np.linalg.eigh(projected)
        if eigenvalues[0] < -1e-10 and eigenvalues[-1] > 1e-10:
            # indefinite: a combination of the extreme eigenvectors has zero second-order drift
            low = float(np.sqrt(eigenvalues[-1]))
            high = float(np.sqrt(-eigenvalues[0]))
            direction = low * eigenvectors[:, 0] + high * eigenvectors[:, -1]
        else:
            direction = eigenvectors[:, int(np.argmin(np.abs(eigenvalues)))]
        direction = null_space @ direction

    direction = direction * rng.choice([-1.0, 1.0])            # sign fixed by the seed
    offset = np.zeros(NOISE_COVARIATES, dtype=np.float64)
    offset[subspace] = direction
    norm = np.linalg.norm(offset)
    if norm < 1e-10:
        return np.zeros(NOISE_COVARIATES, dtype=np.float32)
    return (scale * offset / norm).astype(np.float32)


def project(row, value, dag, tolerance, max_iters=NOISE_SHIFT_MAX_ITERS):
    """Newton-project one covariate row back onto the level set where the relation equals `value`.

    Steps along the local gradient, which lies in the source subspace, so the distractor channels
    are never touched. Returns the projected row and the residual it reached; callers record the
    residual rather than trusting the iteration count.
    """
    point = np.asarray(row, dtype=np.float64).copy()
    for _ in range(max_iters):
        current = evaluate(dag, point)
        if abs(current - value) <= tolerance:
            break
        gradient = jacobian(dag, point)
        squared = float(gradient @ gradient)
        if squared < 1e-12:
            break
        point = point - (current - value) * gradient / squared
    point = point.astype(np.float32)
    return point, abs(evaluate(dag, point) - value)


def shifted(seed, scale):
    """One instance's covariate channels after the displacement, with its relation and residual."""
    base, dag, rng = data.draw(seed)
    sources = dag[0][0]
    if scale <= 0 or len(sources) < NOISE_MIN_SOURCES:
        # nothing to displace; the generator is left where the contemporaneous instance leaves it
        return base, dag, 0.0

    operating_point = base[:NOISE_CONTEXT].mean(axis=0)
    offset = displacement(jacobian(dag, operating_point), hessian(dag, operating_point),
                          sources, rng, scale)
    if np.linalg.norm(offset) == 0:
        return base, dag, 0.0

    targets = dag_module.apply_dag(base, dag)[NOISE_CONTEXT:, TARGET_COLUMN].astype(np.float64)
    # a tolerance relative to the context target range, so it means the same for every relation
    context_range = float(np.ptp(dag_module.apply_dag(base[:NOISE_CONTEXT], dag)[:, TARGET_COLUMN]))
    tolerance = NOISE_SHIFT_TOLERANCE * max(context_range, 1e-12)

    worst = 0.0
    for step in range(NOISE_HORIZON):
        row = NOISE_CONTEXT + step
        base[row], residual = project(base[row] + offset, float(targets[step]), dag, tolerance)
        worst = max(worst, residual)
    return base, dag, worst / max(context_range, 1e-12)


def instances(scale, seeds=range(NOISE_INSTANCES)):
    """The instance set at one shift scale, with the single-source instances marked unretained."""
    frames, dags, residuals = [], [], []
    for seed in seeds:
        base, dag, residual = shifted(seed, scale)
        frames.append(data.frame(base, dag))
        dags.append(dag)
        residuals.append(residual)
    sources = np.array([len(dag[0][0]) for dag in dags])
    return data.collect(frames, dags, residuals, retained=sources >= NOISE_MIN_SOURCES)


def retained(instances):
    """Which instances this variant admits.

    A target drawing on a single covariate cannot be displaced without moving the target, so those
    instances carry no shift and are excluded -- at every scale and for every model alike, which is
    what keeps the sweep's points comparable to each other.
    """
    return instances.sources >= NOISE_MIN_SOURCES


def case(scale):
    """The results-directory name for one shift scale."""
    return f"shift{scale:.2f}"


SCALES = tuple(NOISE_SHIFT_SCALES)
# A scale of zero displaces nothing, so that point of the sweep *is* the contemporaneous instance
# set, restricted to the instances this variant retains. It gets no case of its own: the sweep
# reads the contemporaneous runs rather than storing a second copy of the same predictions.
SHIFTED = tuple(scale for scale in SCALES if scale > 0)
CASES = tuple(case(scale) for scale in SHIFTED)
SCALE_OF = dict(zip(CASES, SHIFTED))
