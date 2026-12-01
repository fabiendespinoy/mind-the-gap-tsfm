"""Score the stored Noise Test runs, and report each variant's results.

    python -m experiments.noise_test.score contemporaneous
    python -m experiments.noise_test.score shift
    python -m experiments.noise_test.score lag
    python -m experiments.noise_test.score offset
    python -m experiments.noise_test.score xmind

Scoring is what every variant needs, whether or not it ends up as a table: the manuscript reports
the contemporaneous test as one, the distribution shift as a figure, and both are built from the
per-instance relMAE computed here. The `paper` modules read these functions rather than recomputing
the metric beside the drawing code.

Nothing here loads a model. The instances are rebuilt and the predictions read from disk, so this
runs in any environment; each row is checked against the manifest it was produced under and against
the digest of the instance set, so a result is never assembled from runs that saw different data.
"""

import argparse
import sys

import numpy as np

from utils import metrics, protocol, results
from experiments.noise_test import lag, offset, runs, shift, xmind


def forecasts(case=runs.CONTEMPORANEOUS, root=None, rows=None):
    """{label: (instances, levels, horizon) quantiles} for the rows of `case`, plus what is missing.

    Every check that a result rests on happens here: the manifest is read, its protocol constants
    are held against the current ones, and its instance digest against the set just rebuilt. What
    a caller then divides the error by is its own business -- the Noise Test variants use the
    covariate-blind floor, the X-mind sweep each model's univariate forecast -- so this returns the
    forecasts rather than a metric.

    `rows` defaults to everything run on the case, which is not always what a result reports: the
    contemporaneous case also carries TabPFN's RunningIndex configuration, which exists for the
    lagged sweep and is not a row of the contemporaneous table. A caller that is building a
    particular table asks for that table's rows.
    """
    instances = runs.build_instances(case)
    fingerprint = instances.fingerprint
    key = (case, instances.target)
    task = runs.task_for(case)

    declared = runs.CASES[case]
    out, missing = {}, []
    # a row the case does not declare is not part of this result and is not reported missing;
    # the offset test declares one such gap, recorded in `runs.OFFSET_UNSUPPORTED`
    for row in (declared if rows is None else [row for row in rows if row in declared]):
        directory = results.run_dir(case, row.model, row.variant, task=task, root=root)
        manifest = results.read_manifest(directory)
        if manifest is None or not results.is_complete(directory, [key]):
            missing.append(row)
            continue

        results.check_protocol(manifest, directory)
        check_instances(manifest, instances, fingerprint, directory)

        out[row.label] = results.load_predictions(directory, [key])[key]
    return out, missing, instances


# How far a run's worst projection residual may sit from the rebuild's, relative to it, before the
# two are taken to be different constructions rather than one construction on two machines
SHIFT_RESIDUAL_TOLERANCE = 0.01
_rounded = set()        # shift cases already reported as agreeing up to rounding


def check_instances(manifest, instances, fingerprint, directory):
    """Raise unless the run predicted the instance set just rebuilt.

    The digest settles it wherever the instances are drawn rather than computed, which is every
    variant but one, and those rebuild bit for bit on any machine. The distribution shift is the
    exception: its horizon covariates are Newton-projected through the relation, whose
    transcendentals round differently on different CPUs, so a sweep run elsewhere can hash
    differently while holding the same instances up to rounding -- the cluster's runs, rescored
    here, agree to four decimals of gmean relMAE. A shift run whose digest differs is therefore
    held to what its manifest records of the construction instead: the same number of instances
    retained, and the same worst residual to within SHIFT_RESIDUAL_TOLERANCE. A different seed set,
    scale or projection moves one of them.
    """
    stored = manifest.get("instances_sha256")
    if stored == fingerprint:
        return
    case = manifest.get("case")
    if case in shift.CASES:
        worst = float(instances.residuals.max())
        if (manifest.get("retained") == int(instances.retained.sum())
                and abs(manifest.get("worst_residual", np.inf) - worst)
                <= SHIFT_RESIDUAL_TOLERANCE * worst):
            if case not in _rounded:
                _rounded.add(case)
                print(f"{case}: instances agree with the runs' up to rounding, not bit for bit",
                      file=sys.stderr)
            return
    raise ValueError(f"{directory}: scored instances {stored} but this result is built "
                     f"from {fingerprint} -- the two runs did not see the same data")


def medians(case=runs.CONTEMPORANEOUS, root=None, rows=None):
    """The same, reduced to the median level, which is what every metric here is built on."""
    out, missing, instances = forecasts(case, root, rows)
    return ({label: quantiles[:, protocol.MEDIAN_INDEX, :] for label, quantiles in out.items()},
            missing, instances)


def scores(case=runs.CONTEMPORANEOUS, root=None, rows=None):
    """{label: per-instance relMAE against the covariate-blind floor}, unmasked.

    Which instances a result reports on belongs to the variant, not to the scoring: the same
    contemporaneous predictions serve the reported table, which uses all of them, and the shift
    sweep's zero point, which uses the retained ones.
    """
    out, missing, instances = medians(case, root, rows)
    return ({label: metrics.relmae(median, instances.truth, instances.context_targets)
             for label, median in out.items()}, missing, instances)


def errors(case, root=None, rows=None):
    """{label: per-instance horizon MAE}, for the variants whose denominator is not the floor."""
    out, missing, instances = medians(case, root, rows)
    return ({label: np.mean(np.abs(median - instances.truth), axis=-1)
             for label, median in out.items()}, missing, instances)


def sweep(cases, axis, retain=None, root=None, rows=None):
    """{label: {axis value: per-instance relMAE}} along a variant's sweep, plus its retention mask.

    `cases` are the cases in `axis` order and `retain` is the variant's rule for which instances it
    admits, applied to whichever case supplies each point. A variant whose zero point reuses another
    case -- the shift reads the contemporaneous runs, which were scored on every instance -- is
    therefore restricted here rather than needing a case of its own.
    """
    curves, missing, mask = {}, [], None
    for value, case in zip(axis, cases):
        out, absent, instances = scores(case, root, rows)
        retained = (np.ones(len(instances), dtype=bool) if retain is None
                    else np.asarray(retain(instances)))
        if mask is None:
            mask = retained
        elif not np.array_equal(retained, mask):
            raise ValueError(f"{case}: a different set of instances is retained")
        missing += [(row, case) for row in absent]
        for label, values in out.items():
            curves.setdefault(label, {})[value] = values[retained]
    return curves, missing, mask


# --- reports -------------------------------------------------------------------------------


def report_contemporaneous(root=None):
    out, missing, _ = scores(runs.CONTEMPORANEOUS, root, runs.TABLE_RUNS)

    header = f"{'Model (config)':40s}  {'relMAE':>7s}  {'median':>7s}  {'IQR':>16s}  {'>=1':>6s}"
    print(f"\nContemporaneous Noise Test, {protocol.NOISE_INSTANCES} instances, "
          f"C = {protocol.NOISE_CONTEXT}, H = {protocol.NOISE_HORIZON}, "
          f"K = {protocol.NOISE_COVARIATES}")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for label, relmae in out.items():
        low, high = np.percentile(relmae, [25, 75])
        print(f"{label:40s}  {metrics.gmean(relmae):7.3f}  {np.median(relmae):7.3f}  "
              f"[{low:6.3f},{high:6.3f}]  {100 * np.mean(relmae >= 1.0):5.1f}%")
    print("=" * len(header))

    for row in missing:
        print(f"not yet run: {row.label}  ({row.model} / {row.variant})")


def report_shift(root=None):
    curves, missing, mask = sweep(runs.SHIFT_CASES, shift.SCALES, shift.retained, root,
                                  runs.SHIFT_RUNS)

    print(f"\nDistribution-shift Noise Test, gmean relMAE over the {int(mask.sum())} retained "
          f"instances of {len(mask)}")
    header = f"{'rho':40s}  " + "  ".join(f"{s:>5g}" for s in shift.SCALES)
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for label, byscale in curves.items():
        print(f"{label:40s}  "
              + "  ".join(f"{metrics.gmean(byscale[s]):5.3f}" if s in byscale else "    -"
                          for s in shift.SCALES))
    print("=" * len(header))
    print("models outside the sweep are not listed: at rho = 0 they already sit at the "
          "covariate-blind\nfloor, so the shift has nothing to take away.")

    for row, case in missing:
        print(f"not yet run: {row.label}  ({row.model} / {row.variant}) on {case}")


def report_lag(root=None):
    curves, missing, _ = sweep(runs.LAG_CASES, lag.MAX_LAGS, None, root, runs.LAG_RUNS)

    print(f"\nLagged Noise Test, gmean relMAE over {protocol.NOISE_INSTANCES} instances")
    header = f"{'max lag':40s}  " + "  ".join(f"{d:>5d}" for d in lag.MAX_LAGS)
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for label, bylag in curves.items():
        print(f"{label:40s}  "
              + "  ".join(f"{metrics.gmean(bylag[d]):5.3f}" if d in bylag else "    -"
                          for d in lag.MAX_LAGS))
    print("-" * len(header))
    realized = [lag.realized_lags(runs.build_instances(case)) for case in runs.LAG_CASES]
    print(f"{'mean lag actually drawn':40s}  "
          + "  ".join(f"{mean:5.1f}" for mean, _ in realized))
    print("=" * len(header))

    for row, case in missing:
        print(f"not yet run: {row.label}  ({row.model} / {row.variant}) on {case}")


def report_offset(root=None):
    curves, missing, _ = sweep(runs.OFFSET_CASES, offset.DELTAS, None, root, runs.OFFSET_RUNS)

    print(f"\nOffset Noise Test, gmean relMAE over {protocol.OFFSET_INSTANCES} instances, "
          f"C = {protocol.OFFSET_CONTEXT}, H = delta")
    header = f"{'offset delta':40s}  " + "  ".join(f"{d:>5d}" for d in offset.DELTAS)
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for label, bydelta in curves.items():
        print(f"{label:40s}  "
              + "  ".join(f"{metrics.gmean(bydelta[d]):5.3f}" if d in bydelta else "    -"
                          for d in offset.DELTAS))
    print("=" * len(header))

    for row, case in missing:
        print(f"not yet run: {row.label}  ({row.model} / {row.variant}) on {case}")


def xmind_curves(source, model="chronos2", delta=protocol.XMIND_DELTA, root=None):
    """{label: {alpha: per-instance MAE}} for one model's sweep at one lag and source, and
    whatever has not been run.

    Both terms of the reported ratio are horizon MAEs, never relMAE: the ratio to the univariate
    forecast is the quantity, and relMAE's own floor would only cancel out of it.
    """
    curves, missing = {}, []
    for alpha, case in zip(xmind.ALPHAS, runs.XMIND_CASES[(delta, source)]):
        mae, absent, _ = errors(case, root, runs.XMIND_ARMS[model])
        missing += [(row, case) for row in absent]
        for label, values in mae.items():
            curves.setdefault(label, {})[alpha] = values
    return curves, missing


def report_xmind(root=None):
    for model, delta in runs.XMIND_SWEEPS:
        observed, withheld, univariate = (row.label for row in runs.XMIND_ARMS[model])
        for source in xmind.SOURCES:
            curves, missing = xmind_curves(source, model, delta, root)
            labels = (observed, withheld, univariate)
            alphas = [a for a in xmind.ALPHAS
                      if all(a in curves.get(label, {}) for label in labels)]
            print(f"\n{runs.XMIND_ARMS[model].observed.label} at delta = {delta}, "
                  f"{xmind.LABELS[source]}: gmean over {protocol.XMIND_INSTANCES} instances")
            header = f"{'alpha':>6}  {'horizon MAE':>22}  {'relMAE vs univariate':>30}"
            print("=" * len(header))
            print(header)
            print(f"{'':>6}  {'over  up to   none':>22}  {'over the horizon':>15}{'up to it':>15}")
            print("-" * len(header))
            for alpha in alphas:
                values = {label: curves[label][alpha] for label in labels}
                print(f"{alpha:6.2f}  "
                      + " ".join(f"{np.mean(values[label]):6.3f}" for label in labels)
                      + "  "
                      + "".join(f"{metrics.gmean(values[label] / values[univariate]):15.3f}"
                                for label in (observed, withheld)))
            print("=" * len(header))
            for row, case in missing:
                print(f"not yet run: {row.label} on {case}")
    print("\n'over' and 'up to' are where the covariate is observed, 'none' is the univariate\n"
          "forecast. Figure 4 draws Chronos-2 'up to' -- blending real structure in makes the\n"
          "horizon covariate correlate with the target, so observing it there lets a model score\n"
          "without resolving the lag -- and TiRex-2 'over', since given 'up to' it forecasts at its\n"
          "univariate forecast throughout. The appendix figure draws both for both.")


REPORTS = {"contemporaneous": report_contemporaneous, "shift": report_shift, "lag": report_lag,
           "offset": report_offset, "xmind": report_xmind}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("variant", choices=tuple(REPORTS),
                        help="which variant's results to report")
    parser.add_argument("--results-root", default=None,
                        help="read from somewhere other than results/")
    arguments = parser.parse_args()
    REPORTS[arguments.variant](arguments.results_root)


if __name__ == "__main__":
    main()
