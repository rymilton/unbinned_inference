"""
Fit the generation parameters of a sample with the trained parameterized classifier.

The classifier's raw logit is the log likelihood ratio:

    f = sigmoid(s)  =>  f / (1 - f) = exp(s) = p(x | theta) / p_ref(x)

so for an observed sample {x_i} with weights w_i,

    -log L(theta) = -sum_i w_i * s(x_i, theta) + (theta-independent constant)

This script minimizes that negative log-likelihood over theta with Adam and
prints the best-fit parameters.

theta only enters the small head of the network, not the body that reads the
particles. So the body runs once per event and every likelihood evaluation
reruns only the head on its cached output.

Usage:
    # Fit one sample
    python infer_parameters.py --data_file pythia_H1_alphaS0.1500_eplus_1Mevents_prep.h5 \
        --parameters alpha_s --nmax 10000

    # Closure test: fit every non-reference manifest sample whose parameters are
    # exactly --parameters, then plot fitted vs. true values
    python infer_parameters.py --closure --parameters alpha_s --nmax 50000

    # Closure test with Poisson-bootstrap uncertainties instead of the Hessian
    python infer_parameters.py --closure --parameters alpha_s --nmax 50000 --bootstrap --n_bootstrap 100

    # Closure test with a likelihood scan instead: best fit at the scan minimum,
    # errors where -2 Delta lnL = 1, and one likelihood-curve plot per sample
    python infer_parameters.py --closure --parameters alpha_s --nmax 50000 --scan

    # Normalization check: log Z(theta) = log <exp(s)>_ref over the training
    # range; a perfect classifier gives 0 everywhere
    python infer_parameters.py --norm_check --parameters alpha_s --nmax 100000 --plot_dir ./plots_norm
"""

import argparse
import json
import os

import numpy as np

# Plotting (matplotlib), scipy and dataloader must load before TensorFlow (see CLAUDE.md).
from inference_plots import plot_closure, plot_likelihood, plot_norm_check
import scipy.special  # noqa: F401
from dataloader import Dataset
import utils

import tensorflow as tf
import horovod.tensorflow.keras as hvd
import horovod.tensorflow as hvd_tf  # for allgather_object, which the keras module lacks
from likelihood import bootstrap, encode, fit, load_model, log, log_normalization, scan, uncertainties


def closure_entries(manifest, param_names):
    """Non-reference manifest samples whose parameters are exactly param_names.

    For param_names = [alpha_s] this picks the pure alpha_s scan and skips the
    samples that also vary b_lund.
    """
    entries = [
        e for e in manifest
        if not e.get("is_reference", False) and set(e["parameters"]) == set(param_names)
    ]
    return sorted(entries, key=lambda e: [e["parameters"][p] for p in param_names])


def norm_check(model, manifest, param_names, reference_values, flags):
    """Scan log Z(theta) over the training range, one parameter at a time."""
    entry = utils.GetManifestEntry(manifest, flags.norm_file) if flags.norm_file \
        else utils.GetReferenceFile(manifest)
    data = Dataset(
        [entry["path"]],
        flags.data_folder,
        nmax=flags.nmax,
        split="test",
        param_names=param_names,
        file_params=[entry["parameters"]],  # placeholder columns, overwritten by theta
    )
    part, evt, mask = data.gen
    enc = encode(model, part, mask, flags.batch_size)
    log(f"Normalization check on {entry['path']} ({len(part)} events)")

    training_points = closure_entries(manifest, param_names)
    results = {"norm_file": entry["path"], "scans": {}}
    for i, name in enumerate(param_names):
        values = [e["parameters"][name] for e in training_points]
        grid = np.linspace(min(values), max(values), flags.norm_points)
        log_z = []
        for value in grid:
            # Scan this parameter; hold the others at the reference values.
            theta = [reference_values.get(p, 1.0) for p in param_names]
            theta[i] = value
            log_z.append(log_normalization(
                model, enc, evt, data.weight, tf.constant(theta, dtype=tf.float32), flags.batch_size))
            log(f"{name} = {value:.4f}  log Z = {log_z[-1]:+.6f}")
        log_z = np.array(log_z)

        # Slope at each training point, for comparison with the closure offsets.
        slope = np.interp(values, grid, np.gradient(log_z, grid))
        for v, sl in zip(values, slope):
            log(f"  d log Z / d {name} at {v:.4f}: {sl:+.4f}")
        results["scans"][name] = {
            "grid": grid.tolist(), "log_z": log_z.tolist(),
            "training_points": values, "slope_at_training_points": slope.tolist(),
        }

        os.makedirs(flags.plot_dir, exist_ok=True)
        path = plot_norm_check(grid, log_z, values, name, flags.plot_dir)
        log(f"Saved: {path}")

    results_path = os.path.join(flags.plot_dir, "norm_check.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    log(f"Saved: {results_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", default="/pscratch/sd/r/rmilton/unbinned_inference_data/pythia_h5/")
    parser.add_argument("--training_config", default="config_surrogate.json")
    parser.add_argument("--weights_directory", default="../weights/")
    parser.add_argument("--data_file", help="Sample to fit (ignored with --closure)")
    parser.add_argument("--closure", action="store_true",
                        help="Fit every non-reference sample whose parameters are exactly --parameters")
    parser.add_argument("--nmax", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument(
        "--parameters",
        nargs="+",
        default=["alpha_s", "b_lund"],
        help="The Pythia parameters we want to match with the data file",
    )
    parser.add_argument("--steps", type=int, default=200, help="Number of Adam steps")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Initial Adam learning rate (cosine-decayed to 0 over --steps)")
    parser.add_argument("--norm_check", action="store_true",
                        help="Scan log Z(theta) on reference events instead of fitting")
    parser.add_argument("--norm_file", default=None,
                        help="Sample for --norm_check (default: the manifest reference)")
    parser.add_argument("--norm_points", type=int, default=37, help="Grid points for --norm_check")
    parser.add_argument("--bootstrap", action="store_true",
                        help="Uncertainties from Poisson-bootstrap refits instead of the Hessian")
    parser.add_argument("--n_bootstrap", type=int, default=100, help="Number of bootstrap replicas")
    parser.add_argument("--bootstrap_seed", type=int, default=0)
    parser.add_argument("--scan", action="store_true",
                        help="Best fit and uncertainties from a likelihood scan instead of Adam + Hessian")
    parser.add_argument("--scan_coarse", type=int, default=19,
                        help="Coarse grid points over the training range")
    parser.add_argument("--scan_points", type=int, default=101,
                        help="Fine grid points over one coarse step either side of the coarse minimum")
    parser.add_argument("--plot_dir", default="./plots_closure",
                        help="Output directory for results, closure and likelihood plots")
    flags = parser.parse_args()
    if not (flags.closure or flags.norm_check) and flags.data_file is None:
        parser.error("give --data_file, or --closure / --norm_check")

    hvd.init()
    # One GPU per rank, as in train.py.
    gpus = tf.config.experimental.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.experimental.set_visible_devices(gpus[hvd.local_rank()], "GPU")
    # TF32 (on by default on A100) rounds matmul inputs to a 10-bit mantissa,
    # which quantizes theta to ~1e-4 and makes the NLL a staircase in theta.
    tf.config.experimental.enable_tensor_float_32_execution(False)

    param_names = flags.parameters
    manifest = utils.LoadManifest("dataset_manifest.yaml")
    reference_values = utils.GetReferenceFile(manifest)["parameters"]
    if flags.norm_check:
        norm_check(load_model(flags), manifest, param_names, reference_values, flags)
        return
    if flags.closure:
        entries = closure_entries(manifest, param_names)
        log(f"Closure test over {len(entries)} samples: {[e['path'] for e in entries]}")
    else:
        entries = [utils.GetManifestEntry(manifest, flags.data_file)]
    # Each rank fits every hvd.size()-th sample.
    entries = entries[hvd.rank()::hvd.size()]

    # Start from the reference values, or 1 for parameters the reference lacks.
    initial = [reference_values.get(p, 1.0) for p in param_names]
    # Training range of each parameter, scanned by --scan.
    training = closure_entries(manifest, param_names)
    ranges = [(min(e["parameters"][p] for e in training), max(e["parameters"][p] for e in training))
              for p in param_names]
    os.makedirs(flags.plot_dir, exist_ok=True)
    model = load_model(flags)

    results = []
    for entry in entries:
        truth = entry["parameters"]
        data = Dataset(
            [entry["path"]],
            flags.data_folder,
            nmax=flags.nmax,
            split="test",
            param_names=param_names,
            file_params=[truth],  # placeholder columns, overwritten by theta in insert_theta
        )
        part, evt, mask = data.gen
        enc = encode(model, part, mask, flags.batch_size)
        log(f"Fitting {entry['path']} ({len(part)} events)")

        result = {}
        if flags.scan:
            theta, low, high, curves = scan(model, enc, evt, data.weight, initial, ranges, flags)
            sigma = (low + high) / 2
            cov = np.diag(sigma ** 2)
            result["sigma_low"] = dict(zip(param_names, low.tolist()))
            result["sigma_high"] = dict(zip(param_names, high.tolist()))
            result["scan"] = dict(zip(param_names, curves))
            stem = os.path.splitext(entry["path"])[0]
            for i, name in enumerate(param_names):
                path = os.path.join(flags.plot_dir, f"likelihood_{stem}_{name}.png")
                plot_likelihood(curves[i], name, truth.get(name), theta[i], low[i], high[i], path)
                log(f"Saved: {path}")
        else:
            theta, grad = fit(model, enc, evt, data.weight, initial, flags)
            result["final_grad"] = grad.tolist()
            if flags.bootstrap:
                # Bootstrap replicas start from the nominal best fit.
                fits = bootstrap(model, enc, evt, data.weight, theta, flags)
                sigma = fits.std(axis=0, ddof=1)
                cov = np.atleast_2d(np.cov(fits.T))
                result["bootstrap_fits"] = fits.tolist()
            else:
                sigma, cov = uncertainties(model, enc, evt, data.weight, theta, flags.batch_size)
        best_fit = dict(zip(param_names, theta.tolist()))
        log(f"Best-fit parameters: {best_fit}")
        log(f"Uncertainties:       {dict(zip(param_names, sigma.tolist()))}")
        log(f"Truth:               { {p: truth.get(p) for p in param_names} }")
        results.append({
            "path": entry["path"],
            "truth": {p: truth.get(p) for p in param_names},
            "fit": best_fit,
            "sigma": dict(zip(param_names, sigma.tolist())),
            "covariance": cov.tolist(),
            **result,
        })

    # Collect every rank's results, back in parameter order.
    results = sum(hvd_tf.allgather_object(results), [])
    results.sort(key=lambda r: [r["truth"][p] for p in param_names])

    if hvd.rank() == 0:
        name = "closure_results.json" if flags.closure else "fit_results.json"
        results_path = os.path.join(flags.plot_dir, name)
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        log(f"Saved: {results_path}")
        if flags.closure:
            for path in plot_closure(results, param_names, flags.plot_dir):
                log(f"Saved: {path}")


if __name__ == "__main__":
    main()
