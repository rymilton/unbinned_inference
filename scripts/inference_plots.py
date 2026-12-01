"""
Plots for infer_parameters.py. No TensorFlow here, so it is safe to import first.
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep

hep.style.use("CMS")

# Display labels for the tunable parameters, keyed by manifest/config name.
PARAM_LABELS = {
    "alpha_s": r"$\alpha_s$",
    "b_lund": r"$b_{\mathrm{Lund}}$",
}


def plot_likelihood(curve, name, truth, best, low, high, path):
    """-2 Delta lnL over the training range (left) and zoomed on the minimum (right)."""
    label = PARAM_LABELS.get(name, name)
    fig, (ax_wide, ax_zoom) = plt.subplots(1, 2, figsize=(18, 6.5))

    ax_wide.plot(curve["coarse_grid"], curve["coarse_q"], marker="o", ms=5, lw=1.5, color="#1f77b4")
    ax_wide.axvspan(curve["grid"][0], curve["grid"][-1], color="gray", alpha=0.2, label="Zoomed region")

    ax_zoom.plot(curve["grid"], curve["q"], marker="o", ms=3, lw=1.5, color="#1f77b4")
    ax_zoom.axhline(1.0, color="gray", ls="--", lw=1.5, label=r"$-2\Delta\ln\mathcal{L} = 1$")
    ax_zoom.axvspan(best - low, best + high, color="crimson", alpha=0.15)
    ax_zoom.axvline(best, color="crimson", ls="--", lw=1.5,
                    label=f"Scan: {best:.5f} $_{{-{low:.5f}}}^{{+{high:.5f}}}$")

    for ax in (ax_wide, ax_zoom):
        if truth is not None:
            ax.axvline(truth, color="darkgreen", ls=":", lw=2.5, label=f"Truth: {truth:.4f}")
        ax.set_xlabel(label, fontsize=20)
        ax.set_ylabel(r"$-2\Delta\ln\mathcal{L}$", fontsize=18)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=13, loc="upper center")
    ax_zoom.set_ylim(-0.05 * max(curve["q"]), 1.3 * max(curve["q"]))

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_closure(results, param_names, plot_dir):
    """Fitted vs. true value per parameter, with the fitted/true ratio below. Returns the saved paths."""
    os.makedirs(plot_dir, exist_ok=True)
    paths = []
    for name in param_names:
        label = PARAM_LABELS.get(name, name)
        truth = np.array([r["truth"][name] for r in results])
        fitted = np.array([r["fit"][name] for r in results])
        sigma = np.array([r["sigma"][name] for r in results])
        if "sigma_low" in results[0]:
            # Scan errors are asymmetric: [below, above].
            sigma = np.array([[r["sigma_low"][name] for r in results],
                              [r["sigma_high"][name] for r in results]])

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
        paths.append(path)
    return paths


def plot_norm_check(grid, log_z, training_points, name, plot_dir):
    """log Z versus one parameter, with the training points marked. Returns the saved path."""
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.axhline(0.0, color="gray", ls="--", lw=1.5, label="Perfect classifier")
    ax.plot(grid, log_z, marker="o", ms=5, color="#1f77b4", lw=1.5, label=r"$\log Z$")
    for v in training_points:
        ax.axvline(v, color="gray", ls=":", lw=1, alpha=0.6)
    ax.set_xlabel(PARAM_LABELS.get(name, name), fontsize=20)
    ax.set_ylabel(r"$\log Z = \log \langle e^{s} \rangle_{\mathrm{ref}}$", fontsize=18)
    ax.legend(fontsize=14)
    ax.grid(alpha=0.3)
    path = os.path.join(plot_dir, f"norm_check_{name}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path
