"""
Log-likelihood of a sample under the trained parameterized classifier.

The classifier's raw logit is the log likelihood ratio:

    f = sigmoid(s)  =>  f / (1 - f) = exp(s) = p(x | theta) / p_ref(x)

so for an observed sample {x_i} with weights w_i,

    log L(theta) = sum_i w_i * s(x_i, theta) + (theta-independent constant)

Maximizing that means summing raw logits -- no sigmoid, no reweight() call,
and the reference density never enters.

For now this only evaluates log L on a grid of theta values, which is the
check that the identity above actually holds: the maximum should sit at the
sample's true generation parameters.

Usage:
    # 1D scan
    python infer_parameters.py --data_file pythia_H1_alphaS0.1500_eplus_1Mevents_prep.h5 \
        --nmax 10000 --scan alpha_s 0.10 0.20 11 --plot

    # 2D scan (first --scan is the x axis, second the y axis)
    python infer_parameters.py --data_file pythia_H1_alphaS0.1500_bLund0.8000_eplus_1Mevents_prep.h5 \
        --nmax 10000 --scan alpha_s 0.10 0.20 11 --scan b_lund 0.2 2.0 10 --plot
"""

# matplotlib must be imported before TensorFlow (see CLAUDE.md).
import argparse
import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataloader import Dataset
import utils

import tensorflow as tf
import horovod.tensorflow.keras as hvd
from surrogate_model import SurrogateModel

import mplhep as hep

hep.style.use("CMS")
matplotlib.rcParams["mathtext.cal"] = "cmsy10"


# Display labels for the tunable parameters, keyed by manifest/config name.
PARAM_LABELS = {
    "alpha_s": r"$\alpha_s$",
    "b_lund": r"$b_{\mathrm{Lund}}$",
}

# Label the axis with what is actually summed rather than "log L": the
# reference density cancels out of the sum, so this equals log[L(theta)/L_ref]
# and is a log-likelihood only up to a theta-independent constant.
LOGL_LABEL = r"$\sum_i w_i\, s(x_i, \theta)$"


def param_label(name):
    return PARAM_LABELS.get(name, name)


START_TIME = time.time()


def log(message):
    """Print on rank 0 only, prefixed with elapsed wall time.

    Every long-running stage reports through this so a multi-rank srun log
    stays readable. Requires hvd.init() to have run.
    """
    if hvd.rank() == 0:
        print(f"[{time.time() - START_TIME:7.1f}s] {message}", flush=True)


def format_duration(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.1f}h"


def load_model(flags):
    """Rebuild the Classifier, restore the checkpoint, and return the EMA model."""
    surrogate = SurrogateModel(
        version="inference",
        config_file=flags.training_config,
        verbose=False,
        weights_directory=flags.weights_directory,
    )
    log(f"Building model '{surrogate.opt['MODEL_NAME']}' ...")
    surrogate.PrepareModel()
    checkpoint = os.path.join(flags.weights_directory, surrogate.opt["MODEL_NAME"], "checkpoint")
    surrogate.model.load_weights(checkpoint).expect_partial()
    log(f"Loaded weights from {checkpoint}")
    # Reweighting/inference uses the EMA copy, not the raw trained model.
    return surrogate.model_ema


DELTA_LABEL = r"$-2\Delta\ln\mathcal{L}$"


def parabola_minimum(grid, q, half_width=2):
    """Best fit and 1-sigma error from a parabola through the points around the grid minimum.

    Near its minimum -2ΔlnL ≈ (θ - θ_best)² / σ², so a quadratic a θ² + b θ + c
    fitted there gives θ_best = -b / 2a and σ = 1 / sqrt(a). Uses the grid
    minimum and `half_width` points on each side. Returns (θ_best, σ), or
    (grid minimum, None) if the minimum sits on the edge of the grid or the
    local curve is not convex.
    """
    i = int(np.argmin(q))
    if i == 0 or i == len(grid) - 1:
        return grid[i], None
    lo, hi = max(0, i - half_width), min(len(grid), i + half_width + 1)
    a, b, _ = np.polyfit(grid[lo:hi], q[lo:hi], 2)
    if a <= 0:
        return grid[i], None
    return -b / (2 * a), 1.0 / np.sqrt(a)


def plot_likelihood_1d(grid, values, name, truth_value, plot_dir):
    """-2ΔlogL versus one parameter, with the true value marked."""
    os.makedirs(plot_dir, exist_ok=True)
    q = -2.0 * (values - values.max())   # min = 0 at the best grid point

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(grid, q, lw=2, color="#1f77b4")

    # A little headroom above the curve for the legend (centred at the top, where
    # the curve is low), and vertical lines that stop short of the legend text.
    y_bottom, y_top = -0.05 * q.max(), 1.2 * q.max()
    ax.set_ylim(y_bottom, y_top)
    line_top = 0.8  # axes fraction; the legend's lower edge sits at about 0.85

    best, sigma = parabola_minimum(grid, q)
    best_text = f"{best:.4f}" if sigma is None else f"{best:.4f} ± {sigma:.4f}"
    log(f"Parabola fit: {name} = {best_text}")
    ax.axvline(best, ymax=line_top, color="crimson", ls="--", lw=1.5,
            label=f"Best fit {param_label(name)} = {best_text}")
    if truth_value is not None:
        ax.axvline(truth_value, ymax=line_top, color="darkgreen", ls=":", lw=2.5,
                   label=f"Truth {param_label(name)} = {truth_value:.4f}")

    ax.set_xlabel(param_label(name), fontsize=20)
    ax.set_ylabel(DELTA_LABEL, fontsize=18)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=14, loc="upper center")
    fig.tight_layout()

    path = os.path.join(plot_dir, f"likelihood_{name}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved: {path}")


def plot_likelihood_2d(grid_x, grid_y, values, names, truth_values, plot_dir):
    """log L over two parameters as a colormap, with the true point marked.

    `values` is indexed [y, x] to match pcolormesh's row/column convention.
    """
    os.makedirs(plot_dir, exist_ok=True)
    name_x, name_y = names
    fig, ax = plt.subplots(figsize=(9, 6.5))

    mesh = ax.pcolormesh(grid_x, grid_y, values, shading="nearest", cmap="viridis")
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label(LOGL_LABEL, fontsize=17)

    j, i = np.unravel_index(int(np.argmax(values)), values.shape)
    ax.plot(grid_x[i], grid_y[j], marker="o", ms=11, color="crimson",
            mec="white", mew=1.5, ls="none", label="Grid max")
    if truth_values[0] is not None and truth_values[1] is not None:
        ax.plot(truth_values[0], truth_values[1], marker="*", ms=22, color="red",
                mec="white", mew=1.5, ls="none", label="Truth")

    ax.set_xlabel(param_label(name_x), fontsize=20)
    ax.set_ylabel(param_label(name_y), fontsize=20)
    ax.legend(fontsize=14, loc="best")
    fig.tight_layout()

    path = os.path.join(plot_dir, f"likelihood_{name_x}_vs_{name_y}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", default="/pscratch/sd/r/rmilton/unbinned_inference_data/pythia_h5/")
    parser.add_argument("--training_config", default="config_surrogate.json")
    parser.add_argument("--weights_directory", default="../weights/")
    parser.add_argument("--data_file", required=True)
    parser.add_argument("--nmax", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--scan", nargs=4, metavar=("PARAM", "LOW", "HIGH", "N"),
                        action="append", required=True,
                        help="Scan one parameter: name low high npoints. "
                             "Pass twice for a 2D scan (first is the x axis).")
    parser.add_argument("--plot", action="store_true", help="Save the likelihood plot")
    parser.add_argument("--plot_dir", default="./plots_inference",
                        help="Directory for the plot (created if needed)")
    flags = parser.parse_args()

    if len(flags.scan) > 2:
        raise SystemExit("--scan may be given at most twice (1D or 2D scans only)")

    hvd.init()
    gpus = tf.config.experimental.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    # TF32 (on by default on A100) rounds matmul inputs to a 10-bit mantissa,
    # which quantizes theta to ~1e-4 and makes log L a staircase in theta.
    tf.config.experimental.enable_tensor_float_32_execution(False)

    opt = utils.LoadJson(flags.training_config)
    param_names = opt["PARAMETERS"]
    manifest = utils.LoadManifest("dataset_manifest.yaml")
    truth = utils.GetManifestEntry(manifest, flags.data_file)["parameters"]

    log(f"Loading up to {flags.nmax} events from {flags.data_file} ...")
    data = Dataset(
        [flags.data_file],
        flags.data_folder,
        nmax=flags.nmax,
        split="test",
        param_names=param_names,
        file_params=[truth],
    )
    log(f"Loaded {data.gen[0].shape[0]} events, truth {dict(truth)}")
    model = load_model(flags)

    part, evt, mask = data.gen
    n_par = len(param_names)

    def log_likelihood(theta):
        """sum_i w_i * s(x_i, theta), with theta written into the parameter columns.

        The parameter columns are the last n_par event features and are excluded
        from standardization, so theta goes in as its plain physical value.
        """
        e = evt.copy()
        e[:, -n_par:] = theta
        logits = model.predict([part, e, mask], batch_size=flags.batch_size, verbose=0)[0][:, 0]
        return float(np.sum(data.weight * logits))

    # Parameters not being scanned stay at their true values.
    theta = np.array([truth[p] for p in param_names], dtype=np.float32)
    axes = []
    for name, low, high, npoints in flags.scan:
        if name not in param_names:
            raise SystemExit(f"'{name}' is not in PARAMETERS ({param_names})")
        axes.append((name, param_names.index(name), np.linspace(float(low), float(high), int(npoints))))

    total_points = int(np.prod([len(grid) for _, _, grid in axes]))
    log(f"Scanning {' and '.join(name for name, _, _ in axes)} over {total_points} grid "
        f"point(s); each is one pass over {part.shape[0]} events "
        f"(batch size {flags.batch_size})")
    log("Parameters not being scanned are held at their true values")
    scan_start = time.time()

    if len(axes) == 1:
        name, index, grid = axes[0]
        values = np.empty(len(grid))
        for i, value in enumerate(grid):
            theta[index] = value
            point_start = time.time()
            values[i] = log_likelihood(theta)
            elapsed = time.time() - scan_start
            eta = (total_points - i - 1) * elapsed / (i + 1)
            log(f"  [{i + 1:3d}/{total_points}] {name} = {value:9.4f}   "
                f"log L = {values[i]:14.2f}   "
                f"({format_duration(time.time() - point_start)}/point, "
                f"ETA {format_duration(eta)})")

        best = grid[int(np.argmax(values))]
        log(f"grid maximum at {name} = {best:.4f}   (truth {truth[name]:.4f})")
        if flags.plot:
            plot_likelihood_1d(grid, values, name, truth.get(name), flags.plot_dir)
    else:
        (name_x, index_x, grid_x), (name_y, index_y, grid_y) = axes
        # values[y, x] -- row/column order that pcolormesh expects.
        values = np.empty((len(grid_y), len(grid_x)))
        for j, y_value in enumerate(grid_y):
            theta[index_y] = y_value
            for i, x_value in enumerate(grid_x):
                theta[index_x] = x_value
                point_start = time.time()
                values[j, i] = log_likelihood(theta)
                done = j * len(grid_x) + i + 1
                elapsed = time.time() - scan_start
                eta = (total_points - done) * elapsed / done
                log(f"  [{done:4d}/{total_points}] {name_x} = {x_value:9.4f}, "
                    f"{name_y} = {y_value:9.4f}   log L = {values[j, i]:14.2f}   "
                    f"({format_duration(time.time() - point_start)}/point, "
                    f"ETA {format_duration(eta)})")
            log(f"  -- row {j + 1}/{len(grid_y)} done ({name_y} = {y_value:.4f}), "
                f"row max log L = {values[j].max():.2f}")

        j, i = np.unravel_index(int(np.argmax(values)), values.shape)
        log(f"grid maximum at {name_x} = {grid_x[i]:.4f}, {name_y} = {grid_y[j]:.4f}"
            f"   (truth {truth[name_x]:.4f}, {truth[name_y]:.4f})")
        if flags.plot:
            plot_likelihood_2d(grid_x, grid_y, values, (name_x, name_y),
                               (truth.get(name_x), truth.get(name_y)), flags.plot_dir)

    log(f"Done in {format_duration(time.time() - START_TIME)}")


if __name__ == "__main__":
    main()
