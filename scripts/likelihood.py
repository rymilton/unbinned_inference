"""
The surrogate likelihood and the fits built on it.

The classifier's raw logit is the log likelihood ratio, so for a sample {x_i}
with weights w_i the negative log-likelihood is -sum_i w_i * s(x_i, theta).
theta only enters the small head of the network, so the body runs once per
event (encode) and every evaluation below reruns only the head on its output.

Imports TensorFlow: import this after matplotlib/scipy/dataloader (see CLAUDE.md).
"""

import os
import time

import numpy as np
import tensorflow as tf
import horovod.tensorflow.keras as hvd
from surrogate_model import SurrogateModel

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


def nll(model, enc, evt, weights, theta, batch_size):
    """-sum_i w_i * s(x_i, theta) over the whole sample, without the gradient."""
    theta = tf.constant(theta, dtype=tf.float32)
    total = 0.0
    for start in range(0, len(enc), batch_size):
        s = slice(start, start + batch_size)
        logits = batch_logits(model, enc[s], evt[s], theta).numpy().astype(np.float64)
        total -= np.sum(weights[s] * logits)
    return total


def scan(model, enc, evt, weights, start, ranges, flags):
    """Scan -2 Delta lnL in each parameter, holding the others at `start`.

    A coarse grid over the training range finds the minimum roughly; a fine grid
    of --scan_points over one coarse step either side of it gives the curve.
    Returns the minimum, the distances to the -2 Delta lnL = 1 crossings below
    and above it, and the curves.
    """
    best, low, high, curves = [], [], [], []
    for i, (lo, hi) in enumerate(ranges):
        def nll_on(grid):
            values = []
            for value in grid:
                theta = list(start)
                theta[i] = value
                values.append(nll(model, enc, evt, weights, theta, flags.batch_size))
            return np.array(values)

        coarse = np.linspace(lo, hi, flags.scan_coarse)
        coarse_q = 2 * nll_on(coarse)
        coarse_q -= coarse_q.min()
        center, step = coarse[np.argmin(coarse_q)], coarse[1] - coarse[0]
        fine = np.linspace(center - step, center + step, flags.scan_points)
        q = 2 * nll_on(fine)
        q -= q.min()

        # A parabola through the lowest grid point and its two neighbours places
        # the minimum between grid points; measure the curve from that minimum.
        j = int(np.argmin(q))
        a, b, c = np.polyfit(fine[j - 1:j + 2] - fine[j], q[j - 1:j + 2], 2)
        theta_min = fine[j] - b / (2 * a)
        q -= c - b ** 2 / (4 * a)

        # Where the curve rises to 1 on each side of the minimum.
        left = np.interp(1.0, q[j::-1], fine[j::-1])
        right = np.interp(1.0, q[j:], fine[j:])
        best.append(theta_min)
        low.append(theta_min - left)
        high.append(right - theta_min)
        curves.append({"coarse_grid": coarse.tolist(), "coarse_q": coarse_q.tolist(),
                       "grid": fine.tolist(), "q": q.tolist()})
    return np.array(best), np.array(low), np.array(high), curves
