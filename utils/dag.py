"""Randomised cross-variate dependency DAGs: the synthetic coupling the experiments are built from.

A DAG turns independent base channels into a multivariate series whose cross-variate structure is
known exactly. Each derived channel draws one to four sources from the channels already computed, a
transform from the library below, and that transform's parameters; applying the DAG appends the
derived channels to the base ones. The structure is drawn rather than fixed, so no model can have
memorised it, and it is recorded per instance (`dag_to_dict`), so the relation a prediction had to
recover is known.

Two experiments read the coupling from here, which is why it lives in one place. The Noise Test
derives a single target channel from independent base channels and asks a model to predict it from
the others, with no usable target history -- cross-variate inference is then the only route to the
answer. Continued pretraining derives several channels per sample pair and trains on them. A change
to a transform or to the order the parameters are drawn in changes both, so the two cannot drift
apart.

Every transform is closed over the reals as used: powers and logarithms are sign-preserving, gates
are clipped before the exponential, and `apply_dag` clamps and de-NaNs each derived channel, so no
parameter draw yields a non-finite series.
"""

import numpy as np

# --- 1-variate transforms ----------------------------------------------------------------------


def linear_combo(inputs: list, params: dict) -> np.ndarray:
    """Weighted sum: c0*x0 + c1*x1 + ... + bias. Used at every arity up to three."""
    result = params["bias"]
    for i, x in enumerate(inputs):
        result = result + params["coeffs"][i] * x
    return result


def safe_power(inputs: list, params: dict) -> np.ndarray:
    """Sign-preserving power: a * sign(x) * |x|^p + b"""
    x = inputs[0]
    return params["a"] * np.sign(x) * np.abs(x) ** params["p"] + params["b"]


def tanh_transform(inputs: list, params: dict) -> np.ndarray:
    """Bounded nonlinear: a * tanh(b * x) + c"""
    x = inputs[0]
    return params["a"] * np.tanh(params["b"] * x) + params["c"]


def safe_log(inputs: list, params: dict) -> np.ndarray:
    """Sign-preserving log: a * sign(x) * log1p(|x|) + b"""
    x = inputs[0]
    return params["a"] * np.sign(x) * np.log1p(np.abs(x)) + params["b"]


# --- 2-variate transforms ----------------------------------------------------------------------


def product(inputs: list, params: dict) -> np.ndarray:
    """Scaled product: a * (x0 * x1 * ...) + b"""
    result = inputs[0]
    for x in inputs[1:]:
        result = result * x
    return params["a"] * result + params["b"]


def sigmoid_gate(inputs: list, params: dict) -> np.ndarray:
    """Sigmoid gating: a * x0 * sigmoid(b * x1) + c"""
    x0, x1 = inputs[0], inputs[1]
    gate = 1.0 / (1.0 + np.exp(-np.clip(params["b"] * x1, -20, 20)))
    return params["a"] * x0 * gate + params["c"]


def sin_modulation(inputs: list, params: dict) -> np.ndarray:
    """Oscillatory modulation: a * x0 * sin(b * x1) + c"""
    x0, x1 = inputs[0], inputs[1]
    return params["a"] * x0 * np.sin(params["b"] * x1) + params["c"]


def power_interaction(inputs: list, params: dict) -> np.ndarray:
    """Power interaction: a * sign(x0) * |x0|^p * x1 + b"""
    x0, x1 = inputs[0], inputs[1]
    return params["a"] * np.sign(x0) * np.abs(x0) ** params["p"] * x1 + params["b"]


def exp_decay(inputs: list, params: dict) -> np.ndarray:
    """Exponential decay: a * x0 * exp(-|b * x1|) + c"""
    x0, x1 = inputs[0], inputs[1]
    return params["a"] * x0 * np.exp(-np.abs(params["b"] * x1)) + params["c"]


# --- 3-variate transforms ----------------------------------------------------------------------


def linear_interaction(inputs: list, params: dict) -> np.ndarray:
    """Linear + interaction: a * x0 + b * x1 * x2 + c"""
    x0, x1, x2 = inputs[0], inputs[1], inputs[2]
    return params["a"] * x0 + params["b"] * x1 * x2 + params["c"]


def triple_product(inputs: list, params: dict) -> np.ndarray:
    """Scaled triple product: a * x0 * x1 * x2 + b"""
    x0, x1, x2 = inputs[0], inputs[1], inputs[2]
    return params["a"] * x0 * x1 * x2 + params["b"]


def tanh_gated_combo(inputs: list, params: dict) -> np.ndarray:
    """Tanh-gated combination: a * tanh(b * x0) * x1 + c * x2"""
    x0, x1, x2 = inputs[0], inputs[1], inputs[2]
    return params["a"] * np.tanh(params["b"] * x0) * x1 + params["c"] * x2


def sin_with_linear(inputs: list, params: dict) -> np.ndarray:
    """Oscillatory + linear: a * x0 * sin(b * x1) + c * x2"""
    x0, x1, x2 = inputs[0], inputs[1], inputs[2]
    return params["a"] * x0 * np.sin(params["b"] * x1) + params["c"] * x2


def sigmoid_weighted_sum(inputs: list, params: dict) -> np.ndarray:
    """Sigmoid-weighted sum: a * x0 * sigmoid(b * x1) + c * x2"""
    x0, x1, x2 = inputs[0], inputs[1], inputs[2]
    gate = 1.0 / (1.0 + np.exp(-np.clip(params["b"] * x1, -20, 20)))
    return params["a"] * x0 * gate + params["c"] * x2


def power_with_linear(inputs: list, params: dict) -> np.ndarray:
    """Power interaction + linear: a * sign(x0) * |x0|^p * x1 + c * x2"""
    x0, x1, x2 = inputs[0], inputs[1], inputs[2]
    return params["a"] * np.sign(x0) * np.abs(x0) ** params["p"] * x1 + params["c"] * x2


def exp_decay_combo(inputs: list, params: dict) -> np.ndarray:
    """Exponential decay + linear: a * x0 * exp(-|b * x1|) + c * x2"""
    x0, x1, x2 = inputs[0], inputs[1], inputs[2]
    return params["a"] * x0 * np.exp(-np.abs(params["b"] * x1)) + params["c"] * x2


# --- 4-variate transforms ----------------------------------------------------------------------


def pairwise_products(inputs: list, params: dict) -> np.ndarray:
    """Pairwise products: a * x0 * x1 + b * x2 * x3 + c"""
    x0, x1, x2, x3 = inputs[0], inputs[1], inputs[2], inputs[3]
    return params["a"] * x0 * x1 + params["b"] * x2 * x3 + params["c"]


def triple_plus_linear(inputs: list, params: dict) -> np.ndarray:
    """Triple product + linear: a * x0 * x1 * x2 + b * x3 + c"""
    x0, x1, x2, x3 = inputs[0], inputs[1], inputs[2], inputs[3]
    return params["a"] * x0 * x1 * x2 + params["b"] * x3 + params["c"]


def sin_product_combo(inputs: list, params: dict) -> np.ndarray:
    """Oscillatory product: a * x0 * sin(b * x1) + c * x2 * x3"""
    x0, x1, x2, x3 = inputs[0], inputs[1], inputs[2], inputs[3]
    return params["a"] * x0 * np.sin(params["b"] * x1) + params["c"] * x2 * x3


def double_gate(inputs: list, params: dict) -> np.ndarray:
    """Double sigmoid gating: a * x0 * sigmoid(b * x1) + c * x2 * sigmoid(d * x3)"""
    x0, x1, x2, x3 = inputs[0], inputs[1], inputs[2], inputs[3]
    g1 = 1.0 / (1.0 + np.exp(-np.clip(params["b"] * x1, -20, 20)))
    g2 = 1.0 / (1.0 + np.exp(-np.clip(params["d"] * x3, -20, 20)))
    return params["a"] * x0 * g1 + params["c"] * x2 * g2


def quad_power_mix(inputs: list, params: dict) -> np.ndarray:
    """Power mix: a * sign(x0)*|x0|^p * x1 + b * x2 * x3 + c"""
    x0, x1, x2, x3 = inputs[0], inputs[1], inputs[2], inputs[3]
    return (params["a"] * np.sign(x0) * np.abs(x0) ** params["p"] * x1
            + params["b"] * x2 * x3
            + params["c"])


# --- the transform library ---------------------------------------------------------------------


def _sign(rng):
    return rng.choice([-1, 1])


# Keyed by number of inputs; each entry is (name, function, parameter sampler). The parameter
# ranges keep a transform's output on the same order of magnitude as its inputs, so a chain of
# derived channels neither vanishes nor saturates the clamp. Both the order of the lists and the
# order the samplers draw in are part of the protocol: a DAG is reproduced from its seed alone, so
# reordering an entry or a sampler's keys silently regenerates every published instance.
TRANSFORMS = {
    1: [
        ("linear_1", linear_combo,
         lambda rng: {"coeffs": rng.uniform(-2.0, 2.0, size=1), "bias": rng.uniform(-1, 1)}),
        ("safe_power", safe_power,
         lambda rng: {"a": rng.uniform(0.5, 2.0) * _sign(rng), "b": rng.uniform(-1, 1),
                      "p": rng.uniform(0.3, 2.0)}),
        ("tanh", tanh_transform,
         lambda rng: {"a": rng.uniform(1.0, 5.0), "b": rng.uniform(0.1, 2.0),
                      "c": rng.uniform(-1, 1)}),
        ("safe_log", safe_log,
         lambda rng: {"a": rng.uniform(0.5, 3.0) * _sign(rng), "b": rng.uniform(-1, 1)}),
    ],
    2: [
        ("linear_2", linear_combo,
         lambda rng: {"coeffs": rng.uniform(-2.0, 2.0, size=2), "bias": rng.uniform(-1, 1)}),
        ("product", product,
         lambda rng: {"a": rng.uniform(0.1, 2.0) * _sign(rng), "b": rng.uniform(-1, 1)}),
        ("sigmoid_gate", sigmoid_gate,
         lambda rng: {"a": rng.uniform(0.5, 3.0) * _sign(rng), "b": rng.uniform(0.5, 3.0),
                      "c": rng.uniform(-1, 1)}),
        ("sin_modulation", sin_modulation,
         lambda rng: {"a": rng.uniform(0.5, 2.0) * _sign(rng), "b": rng.uniform(0.1, 2.0),
                      "c": rng.uniform(-1, 1)}),
        ("power_interaction", power_interaction,
         lambda rng: {"a": rng.uniform(0.1, 1.0) * _sign(rng), "b": rng.uniform(-1, 1),
                      "p": rng.uniform(0.3, 1.5)}),
        ("exp_decay", exp_decay,
         lambda rng: {"a": rng.uniform(0.5, 3.0) * _sign(rng), "b": rng.uniform(0.1, 1.0),
                      "c": rng.uniform(-1, 1)}),
    ],
    3: [
        ("linear_3", linear_combo,
         lambda rng: {"coeffs": rng.uniform(-2.0, 2.0, size=3), "bias": rng.uniform(-1, 1)}),
        ("linear_interaction", linear_interaction,
         lambda rng: {"a": rng.uniform(-2, 2), "b": rng.uniform(-1, 1), "c": rng.uniform(-1, 1)}),
        ("triple_product", triple_product,
         lambda rng: {"a": rng.uniform(0.1, 1.5) * _sign(rng), "b": rng.uniform(-1, 1)}),
        ("tanh_gated_combo", tanh_gated_combo,
         lambda rng: {"a": rng.uniform(0.5, 3.0) * _sign(rng), "b": rng.uniform(0.2, 2.0),
                      "c": rng.uniform(-2, 2)}),
        ("sin_with_linear", sin_with_linear,
         lambda rng: {"a": rng.uniform(0.5, 2.0) * _sign(rng), "b": rng.uniform(0.1, 2.0),
                      "c": rng.uniform(-2, 2)}),
        ("sigmoid_weighted_sum", sigmoid_weighted_sum,
         lambda rng: {"a": rng.uniform(0.5, 3.0) * _sign(rng), "b": rng.uniform(0.5, 3.0),
                      "c": rng.uniform(-2, 2)}),
        ("power_with_linear", power_with_linear,
         lambda rng: {"a": rng.uniform(0.1, 1.0) * _sign(rng), "p": rng.uniform(0.3, 1.5),
                      "c": rng.uniform(-2, 2)}),
        ("exp_decay_combo", exp_decay_combo,
         lambda rng: {"a": rng.uniform(0.5, 3.0) * _sign(rng), "b": rng.uniform(0.1, 1.0),
                      "c": rng.uniform(-2, 2)}),
    ],
    4: [
        ("pairwise_products", pairwise_products,
         lambda rng: {"a": rng.uniform(0.1, 1.5) * _sign(rng),
                      "b": rng.uniform(0.1, 1.5) * _sign(rng), "c": rng.uniform(-1, 1)}),
        ("triple_plus_linear", triple_plus_linear,
         lambda rng: {"a": rng.uniform(0.1, 1.0) * _sign(rng), "b": rng.uniform(-2, 2),
                      "c": rng.uniform(-1, 1)}),
        ("sin_product_combo", sin_product_combo,
         lambda rng: {"a": rng.uniform(0.5, 2.0) * _sign(rng), "b": rng.uniform(0.1, 2.0),
                      "c": rng.uniform(0.1, 1.5) * _sign(rng)}),
        ("double_gate", double_gate,
         lambda rng: {"a": rng.uniform(0.5, 3.0) * _sign(rng), "b": rng.uniform(0.5, 3.0),
                      "c": rng.uniform(0.5, 3.0) * _sign(rng), "d": rng.uniform(0.5, 3.0)}),
        ("quad_power_mix", quad_power_mix,
         lambda rng: {"a": rng.uniform(0.1, 1.0) * _sign(rng), "p": rng.uniform(0.3, 1.5),
                      "b": rng.uniform(0.1, 1.0) * _sign(rng), "c": rng.uniform(-1, 1)}),
    ],
}

# A derived channel is held to this magnitude. The bound is far outside the range of a normalised
# base channel, so it only ever catches a product or a power that has run away.
VALUE_CLAMP = 1e6

# Favour two sources, then three, then one and four equally: enough interaction to make the relation
# genuinely multivariate, while keeping most targets simple enough to be recoverable at all.
N_INPUTS_WEIGHTS = np.array([0.15, 0.40, 0.30, 0.15])


# --- generating and applying a DAG -------------------------------------------------------------


def generate_dag(n_base: int, n_output: int, rng: np.random.Generator, use_lags: bool = False,
                 lag_probability: float = 0.4, max_lag: int = 25) -> list:
    """Draw a dependency DAG for the `n_output - n_base` derived channels.

    Sources are drawn from the channels already computed -- base channels and earlier derived ones
    -- which is what makes the result acyclic and lets a derived channel depend on another. The
    4-input transforms become available only once four channels exist.

    With `use_lags`, each source link independently receives a lag of 1 to `max_lag` steps with
    probability `lag_probability`, so the derived channel depends on its sources' past rather than
    on their current value. A model then has to locate the lag as well as the relation.

    Returns one (sources, lags, name, function, params) tuple per derived channel, in the order the
    channels are computed.
    """
    dag = []

    for i in range(n_output - n_base):
        current_idx = n_base + i
        available = list(range(current_idx))

        max_n = min(4, len(available))
        choices = list(range(1, max_n + 1))
        weights = N_INPUTS_WEIGHTS[: len(choices)]
        n_in = rng.choice(choices, p=weights / weights.sum())

        sources = sorted(rng.choice(available, size=n_in, replace=False).tolist())

        if use_lags:
            lags = [int(rng.integers(1, max_lag + 1)) if rng.random() < lag_probability else 0
                    for _ in sources]
        else:
            lags = [0] * len(sources)

        name, func, sampler = TRANSFORMS[n_in][rng.integers(len(TRANSFORMS[n_in]))]
        params = sampler(rng)

        dag.append((sources, lags, name, func, params))

    return dag


def _apply_lag(channel: np.ndarray, lag: int) -> np.ndarray:
    """Shift a channel forward by `lag` steps, so the source leads the channel derived from it.

    The first `lag` steps are filled with the channel's first value: the shift must not introduce
    NaNs, which would propagate through every downstream channel.
    """
    if lag == 0:
        return channel
    shifted = np.empty_like(channel)
    shifted[lag:] = channel[:-lag]
    shifted[:lag] = channel[0]
    return shifted


def apply_dag(base_data: np.ndarray, dag: list) -> np.ndarray:
    """Compute the derived channels of `dag` from `base_data` (seq_len, n_base).

    Returns (seq_len, n_base + len(dag)): the base channels unchanged, then the derived ones in DAG
    order. Each derived channel is clamped and de-NaNed before the next one reads it, so a runaway
    value cannot spread through the rest of the graph.
    """
    seq_len, n_base = base_data.shape
    n_output = n_base + len(dag)
    result = np.zeros((seq_len, n_output))
    result[:, :n_base] = base_data

    for i, (sources, lags, _name, func, params) in enumerate(dag):
        inputs = [_apply_lag(result[:, s], lag) for s, lag in zip(sources, lags)]
        ch = func(inputs, params)
        ch = np.clip(ch, -VALUE_CLAMP, VALUE_CLAMP)
        ch = np.nan_to_num(ch, nan=0.0, posinf=VALUE_CLAMP, neginf=-VALUE_CLAMP)
        result[:, n_base + i] = ch

    return result


# --- recording a DAG ---------------------------------------------------------------------------


def _params_to_serializable(params: dict) -> dict:
    """Round numpy arrays and scalars to JSON-writable floats."""
    out = {}
    for k, v in params.items():
        if isinstance(v, np.ndarray):
            out[k] = [round(float(x), 6) for x in v]
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = round(float(v), 6)
        elif isinstance(v, float):
            out[k] = round(v, 6)
        else:
            out[k] = v
    return out


def dag_to_dict(dag: list, n_base: int) -> list:
    """Describe a DAG as one JSON-writable record per derived channel.

    This is what makes an instance interpretable after the fact: which channels the target depends
    on, through which transform, at which lags. Rounded for readability, so it documents a DAG
    rather than reconstructing one -- a DAG is reproduced from its seed.
    """
    channels = []
    for i, (sources, lags, name, _func, params) in enumerate(dag):
        channels.append({
            "channel": f"ch{n_base + i}",
            "transform": name,
            "sources": [f"ch{s}" for s in sources],
            "lags": lags,
            "params": _params_to_serializable(params),
        })
    return channels
