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

    # Normalization check: log Z(theta) = log <exp(s)>_ref over the training
    # range; a perfect classifier gives 0 everywhere
    python infer_parameters.py --norm_check --parameters alpha_s --nmax 100000 --plot_dir ./plots_norm
"""

import argparse
import json
import os
import time

import numpy as np

# matplotlib and scipy (imported by surrogate_model) must load before TensorFlow (see CLAUDE.md).
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.special  # noqa: F401
from dataloader import Dataset
import utils

import tensorflow as tf
import horovod.tensorflow.keras as hvd
import horovod.tensorflow as hvd_tf  # for allgather_object, which the keras module lacks
from surrogate_model import SurrogateModel

import mplhep as hep

hep.style.use("CMS")

# Display labels for the tunable parameters, keyed by manifest/config name.
PARAM_LABELS = {
    "alpha_s": r"$\alpha_s$",
    "b_lund": r"$b_{\mathrm{Lund}}$",
}

START_TIME = time.time()


def log(message):
    """Print with the rank and elapsed wall time; each rank fits different samples."""
    print(f"[rank {hvd.rank()}] [{time.time() - START_TIME:7.1f}s] {message}", flush=True)


def load_model(flags):
    """Rebuild the Classifier, restore the checkpoint, and load the EMA weights into it."""
    surrogate = SurrogateModel(
        version="inference",
        config_file=flags.training_config,
        verbose=False,
        weights_directory=flags.weights_directory,
    )
    surrogate.PrepareModel()
    checkpoint = os.path.join(flags.weights_directory, surrogate.opt["MODEL_NAME"], "checkpoint")
    surrogate.model.load_weights(checkpoint).expect_partial()
    log(f"Loaded weights from {checkpoint}")
    # Inference uses the EMA weights. body/head share their layers with .classifier,
    # so copying the EMA weights into .classifier updates them too.
    model = surrogate.model
    model.classifier.set_weights(surrogate.model_ema.get_weights())
    return model


@tf.function
def batch_body(model, part_b, mask_b):
    return model.body([part_b, mask_b], training=False)


def encode(model, part, mask, batch_size):
    """Run the body once over all events; its output does not depend on theta."""
    return np.concatenate([
        batch_body(model, part[s:s + batch_size], mask[s:s + batch_size]).numpy()
        for s in range(0, len(part), batch_size)
    ])


def insert_theta(evt_b, theta):
    """Overwrite the last len(theta) columns of evt_b with theta.

    The dataset was loaded with some fixed parameter values in those columns;
    replacing them lets the network see the trial point instead.
    """
    n_par = theta.shape[0]
    theta_b = tf.tile(tf.reshape(theta, (1, n_par)), [tf.shape(evt_b)[0], 1])
    return tf.concat([evt_b[:, :-n_par], theta_b], axis=1)


def head_logits(model, enc_b, evt_b, theta):
    """Logits from the head alone, given cached body output and trial theta."""
    return tf.nest.flatten(model.head([enc_b, insert_theta(evt_b, theta)], training=False))[0][:, 0]


@tf.function
def batch_nll_and_gradient(model, enc_b, evt_b, w_b, theta):
    """-sum_i w_i * s(x_i, theta) over one batch, and its gradient wrt theta."""
    with tf.GradientTape() as tape:
        tape.watch(theta)
        nll = -tf.reduce_sum(w_b * head_logits(model, enc_b, evt_b, theta))
    return nll, tape.gradient(nll, theta)


def nll_and_gradient(model, enc, evt, weights, theta, batch_size):
    """The NLL over the whole sample and its gradient, summed batch by batch."""
    theta = tf.constant(theta, dtype=tf.float32)
    total = 0.0
    grad = np.zeros(theta.shape[0])
    for start in range(0, len(enc), batch_size):
        s = slice(start, start + batch_size)
        nll_b, grad_b = batch_nll_and_gradient(model, enc[s], evt[s], weights[s], theta)
        total += nll_b.numpy()
        grad += grad_b.numpy()
    return total, grad


@tf.function
def batch_hessian(model, enc_b, evt_b, w_b, theta):
    """Second derivative of the batch NLL wrt theta, shape (n_par, n_par)."""
    with tf.GradientTape() as outer:
        outer.watch(theta)
        with tf.GradientTape() as inner:
            inner.watch(theta)
            nll = -tf.reduce_sum(w_b * head_logits(model, enc_b, evt_b, theta))
        grad = inner.gradient(nll, theta)
    return outer.jacobian(grad, theta)


def uncertainties(model, enc, evt, weights, theta, batch_size):
    """Covariance = inverse Hessian of the NLL at the best fit; returns (sigma, cov)."""
    theta = tf.constant(theta, dtype=tf.float32)
    hessian = np.zeros((theta.shape[0], theta.shape[0]))
    for start in range(0, len(enc), batch_size):
        s = slice(start, start + batch_size)
        hessian += batch_hessian(model, enc[s], evt[s], weights[s], theta).numpy()
    cov = np.linalg.inv(hessian)
    return np.sqrt(np.diag(cov)), cov


@tf.function
def batch_logits(model, enc_b, evt_b, theta):
    return head_logits(model, enc_b, evt_b, theta)


def log_normalization(model, enc, evt, weights, theta, batch_size):
    """log Z(theta): log of the weighted mean of exp(s) over reference events.

    A perfect classifier gives Z = 1 (log Z = 0) at every theta. If log Z
    varies with theta, the fit is pulled toward theta values where it is
    higher, by roughly W * (d log Z / d theta) / curvature.
    """
    total = 0.0
    for start in range(0, len(enc), batch_size):
        s = slice(start, start + batch_size)
        logits = batch_logits(model, enc[s], evt[s], theta).numpy().astype(np.float64)
        total += np.sum(weights[s] * np.exp(logits))
    return np.log(total / np.sum(weights))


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
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.axhline(0.0, color="gray", ls="--", lw=1.5, label="Perfect classifier")
        ax.plot(grid, log_z, marker="o", ms=5, color="#1f77b4", lw=1.5, label=r"$\log Z$")
        for v in values:
            ax.axvline(v, color="gray", ls=":", lw=1, alpha=0.6)
        ax.set_xlabel(PARAM_LABELS.get(name, name), fontsize=20)
        ax.set_ylabel(r"$\log Z = \log \langle e^{s} \rangle_{\mathrm{ref}}$", fontsize=18)
        ax.legend(fontsize=14)
        ax.grid(alpha=0.3)
        path = os.path.join(flags.plot_dir, f"norm_check_{name}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        log(f"Saved: {path}")

    results_path = os.path.join(flags.plot_dir, "norm_check.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    log(f"Saved: {results_path}")


def fit(model, enc, evt, weights, initial, flags, verbose=True):
    """Minimize the NLL with Adam from `initial`. Returns (theta, last gradient)."""
    theta = tf.Variable(initial, dtype=tf.float32)
    # Decaying the learning rate to 0 lets Adam settle at the minimum instead
    # of oscillating around it with a step size of order lr.
    schedule = tf.keras.optimizers.schedules.CosineDecay(flags.lr, flags.steps)
    # beta_2=0.9 instead of the default 0.999: the default remembers the large
    # early gradients for hundreds of steps, which shrinks the steps near the
    # minimum and stalls the fit short of it.
    optimizer = tf.keras.optimizers.Adam(schedule, beta_2=0.9)

    for step in range(flags.steps):
        nll, grad = nll_and_gradient(model, enc, evt, weights, theta.numpy(), flags.batch_size)
        if verbose and (step % 10 == 0 or step == flags.steps - 1):
            log(f"step {step:4d}  NLL = {nll:.4f}  theta = {theta.numpy()}  grad = {grad}")
        optimizer.apply_gradients([(tf.constant(grad, dtype=tf.float32), theta)])
    return theta.numpy(), grad


def bootstrap(model, enc, evt, weights, initial, flags):
    """Refit with each event weight multiplied by Poisson(1); returns the (n_bootstrap, n_par) fits."""
    rng = np.random.default_rng(flags.bootstrap_seed)
    fits = []
    for b in range(flags.n_bootstrap):
        w_b = weights * rng.poisson(1.0, len(weights)).astype(np.float32)
        theta, _ = fit(model, enc, evt, w_b, initial, flags, verbose=False)
        log(f"bootstrap {b + 1}/{flags.n_bootstrap}: theta = {theta}")
        fits.append(theta)
    return np.array(fits)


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


def plot_closure(results, param_names, plot_dir):
    """Fitted vs. true value per parameter, with the fitted/true ratio below."""
    os.makedirs(plot_dir, exist_ok=True)
    for name in param_names:
        label = PARAM_LABELS.get(name, name)
        truth = np.array([r["truth"][name] for r in results])
        fitted = np.array([r["fit"][name] for r in results])
        sigma = np.array([r["sigma"][name] for r in results])

        fig, (ax, ax_ratio) = plt.subplots(
            2, 1, figsize=(9, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05}
        )
        lo, hi = truth.min(), truth.max()
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="gray", ls="--", lw=1.5, label="Fit = truth")
        ax.errorbar(truth, fitted, yerr=sigma, marker="o", ms=8, color="#1f77b4", ls="-", lw=1.5,
                    capsize=4, label="Best fit")
        ax.set_ylabel(f"Fitted {label}", fontsize=20)
        ax.legend(fontsize=16)
        ax.grid(alpha=0.3)

        ax_ratio.axhline(1.0, color="gray", ls="--", lw=1.5)
        ax_ratio.errorbar(truth, fitted / truth, yerr=sigma / truth, marker="o", ms=8, color="#1f77b4",
                          ls="-", lw=1.5, capsize=4)
        ax_ratio.set_xlabel(f"True {label}", fontsize=20)
        ax_ratio.set_ylabel("Fit / truth", fontsize=16)
        ax_ratio.grid(alpha=0.3)

        path = os.path.join(plot_dir, f"closure_{name}.png")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        log(f"Saved: {path}")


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
    parser.add_argument("--plot_dir", default="./plots_closure",
                        help="Output directory for --closure and --norm_check")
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
        log(f"Fitting {entry['path']} ({len(part)} events) from {dict(zip(param_names, initial))}")

        theta, grad = fit(model, enc, evt, data.weight, initial, flags)
        best_fit = dict(zip(param_names, theta.tolist()))
        result = {}
        if flags.bootstrap:
            # Bootstrap replicas start from the nominal best fit.
            fits = bootstrap(model, enc, evt, data.weight, theta, flags)
            sigma = fits.std(axis=0, ddof=1)
            cov = np.atleast_2d(np.cov(fits.T))
            result["bootstrap_fits"] = fits.tolist()
        else:
            sigma, cov = uncertainties(model, enc, evt, data.weight, theta, flags.batch_size)
        log(f"Best-fit parameters: {best_fit}")
        log(f"Uncertainties:       {dict(zip(param_names, sigma.tolist()))}")
        log(f"Truth:               { {p: truth[p] for p in param_names} }")
        results.append({
            "path": entry["path"],
            "truth": {p: truth[p] for p in param_names},
            "fit": best_fit,
            "sigma": dict(zip(param_names, sigma.tolist())),
            "covariance": cov.tolist(),
            "final_grad": grad.tolist(),
            **result,
        })

    # Collect every rank's results, back in parameter order.
    results = sum(hvd_tf.allgather_object(results), [])
    results.sort(key=lambda r: [r["truth"][p] for p in param_names])

    if flags.closure and hvd.rank() == 0:
        os.makedirs(flags.plot_dir, exist_ok=True)
        results_path = os.path.join(flags.plot_dir, "closure_results.json")
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        log(f"Saved: {results_path}")
        plot_closure(results, param_names, flags.plot_dir)


if __name__ == "__main__":
    main()
