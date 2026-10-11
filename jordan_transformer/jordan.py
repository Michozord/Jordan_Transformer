"""
Jordan Transformer: data generation, model, training and evaluation.

Implements the method of the paper "An Encoder-Transformer Architecture for
Recognition of the Jordan Structure of a Matrix" (``latex/bit_article.pdf``).
Equation and section numbers in the docstrings refer to that paper.

All scripts of this package are run from the repository root, e.g.
``python -m jordan_transformer.train_from_scratch``, so the paths below are
relative to the repository root.
"""

import csv
import os
import random

import numpy as np
import scipy
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ----------------------------------------------------------------------------
# Paths and experiment constants shared by all scripts
# ----------------------------------------------------------------------------
CHECKPOINT_DIR = "jordan_transformer/checkpoints"
RESULTS_DIR = "jordan_transformer/results"
FIGURES_DIR = "latex/images"

# Phase 1: Encoders, Heads and Transformer trained together (Sec. 3.3).
BASE_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "model_jordan.pth")
# Phase 2: additional Encoders and Heads trained with a frozen Transformer.
EXTENDED_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "model_jordan_modified.pth")

PHASE1_DIMENSIONS = [4, 6, 9, 12, 15, 28]
PHASE2_DIMENSIONS = [35, 33, 25, 23, 19, 13, 7]

KAPPA_FACTOR = 200  # kappa_max = 200 d, constraint on kappa(S) in Eq. (1)
DOUBLING_TOL = 1e-12  # threshold of the doubling test (Sec. 3.2)


# ----------------------------------------------------------------------------
# Data generation (Sec. 3.1)
# ----------------------------------------------------------------------------
def get_superdiagonal(max_block_size, d):
    """
    Sample the superdiagonal of a nilpotent Jordan matrix J of size d x d
    whose largest Jordan block has size exactly ``max_block_size``.

    A run of ``max_block_size - 1`` ones (the largest block) is placed at a
    uniformly random position and surrounded by zeros. The remaining entries
    are fair coin flips, with runs of ones capped at ``max_block_size - 1``
    so that no block exceeds the largest one.

    Uses Python's ``random`` module.

    Returns:
        np.ndarray of shape (d-1,) with entries in {0., 1.}.
    """
    longest_run = max_block_size - 1
    n = d - 1
    superdiag = np.zeros(n, dtype=float)
    run_start = random.randint(0, n - longest_run)
    superdiag[run_start : run_start + longest_run] = 1.0

    # Entries before the largest block; superdiag[run_start - 1] stays 0
    # as a separator.
    if run_start - 1 > 0:
        run = 0
        for i in range(run_start - 1):
            if run >= longest_run:
                superdiag[i] = 0.0
                continue
            superdiag[i] = random.choice([0.0, 1.0])
            if superdiag[i] == 1.0:
                run += 1
            else:
                run = 0

    # Entries after the largest block; superdiag[run_start + longest_run]
    # stays 0 as a separator.
    if run_start + longest_run + 1 < n:
        run = 0
        for i in range(run_start + longest_run + 1, n):
            if run >= longest_run:
                superdiag[i] = 0.0
                continue
            superdiag[i] = random.choice([0.0, 1.0])
            if superdiag[i] == 1.0:
                run += 1
            else:
                run = 0

    return superdiag


def sample_similarity(d):
    """
    Sample S with i.i.d. N(0, 1) entries, conditioned on
    kappa_2(S) < KAPPA_FACTOR * d (rejection sampling, Sec. 3.1).
    """
    while True:
        S = np.random.randn(d, d)
        if np.linalg.cond(S) < KAPPA_FACTOR * d:
            return S


def generate_matrix(d, max_block_size, eps):
    """
    Generate A = S (J + eps E) S^{-1}, Eq. (10).

    J is a nilpotent Jordan matrix with largest block ``max_block_size``
    (see ``get_superdiagonal``), E is a Ginibre matrix normalised to
    ||E||_2 = 1 and S is sampled by ``sample_similarity``.
    E is drawn also for eps = 0 to keep the random stream independent of eps.

    Returns:
        A (np.ndarray, (d, d), float64),
        rho: spectral radius of A, computed from J + eps E (similar to A,
            but better conditioned),
        cond_S: kappa_2(S).
    """
    J = np.diag(get_superdiagonal(max_block_size, d), k=1)

    E = np.random.randn(d, d) / np.sqrt(d)
    E /= np.linalg.norm(E, ord=2)
    N = J + eps * E

    S = sample_similarity(d)
    A = S @ N @ np.linalg.inv(S)

    rho = np.max(np.abs(np.linalg.eigvals(N)))
    return A, rho, np.linalg.cond(S)


def sample_eps(eps_range, no_eps_rate):
    """
    Spike-and-log-uniform perturbation magnitude (Sec. 3.3): eps = 0 with
    probability ``no_eps_rate``, otherwise log(eps) ~ U(log eps_min, log eps_max).
    """
    if np.random.uniform(0, 1) < no_eps_rate:
        return 0.0
    return np.exp(np.random.uniform(np.log(eps_range[0]), np.log(eps_range[1])))


def per_power_features(A):
    """
    Model input sequence: powers of the real Schur form of A.

    With A = Z T Z^T (Z orthogonal, T quasi-upper-triangular) we return
    (T, T^2, ..., T^d). Since T^k = Z^T A^k Z, the Jordan structure, ranks
    and 2-norms are those of A^k. Powers are computed by repeated
    right-multiplication, T^k = T^{k-1} T.

    Returns:
        np.ndarray of shape (d, d, d); entry [k-1] is T^k.
    """
    d = A.shape[0]
    T, _ = scipy.linalg.schur(A)

    powers = [T]
    for _ in range(d - 1):
        powers.append(powers[-1] @ T)
    return np.stack(powers)


def doubling_error(powers):
    """
    Numerical-stability check of the computed powers (doubling test, Sec. 3.2).

    For k = 1, ..., floor(m/2), with P_k the computed k-th power, computes the
    relative error
        delta_k = ||P_{2k} - P_k^2||_2 / ||P_k||_2^2
    (absolute error if ||P_k||_2 = 0) and returns max_k delta_k.

    Parameters:
        powers: sequence of m matrices, powers[k-1] = P_k.
    """
    m = len(powers)
    if m < 2:
        raise ValueError("Not enough powers for doubling test.")

    errors = []
    for k in range(1, m // 2 + 1):
        Pk = powers[k - 1]
        residual = np.linalg.norm(powers[2 * k - 1] - Pk @ Pk, 2)
        denom = np.linalg.norm(Pk, ord=2) ** 2
        errors.append(residual if denom == 0 else residual / denom)
    return max(errors)


def soft_target(m_true, eps, d, c=0.1, eps0=1e-8):
    """
    Soft-target distribution q_{m_true, eps} over classes {1, ..., d},
    Eq. (11)-(12):
        one-hot at m_true                       if eps <= eps0,
        softmax_i( -(i - m_true)^2 / (2 tau^2) ) otherwise,
    with tau = c * log(1 + eps / eps0).

    Returns:
        torch.Tensor of shape (d,), float32, on CPU.
    """
    y = torch.tensor(m_true).float().view(1)
    k = torch.arange(1, d + 1, dtype=torch.float32)

    if float(eps) <= eps0:
        idx = (y.long() - 1).clamp(min=0, max=d - 1)
        out = torch.zeros(d)
        out[idx] = 1.0
        return out

    tau = c * torch.log1p(
        torch.tensor(eps, dtype=torch.float32) / torch.tensor(eps0, dtype=torch.float32)
    )
    logits = -((k - y) ** 2) / (2 * tau**2)
    return torch.softmax(logits, dim=-1)


def generate_dataset(
    d,
    matrices_per_class,
    eps_range=(1e-16, 0.1),
    no_eps_rate=0.1,
    pad_to=None,
):
    """
    Generate ``matrices_per_class`` matrices of the form (10) for every
    largest block size m = 1, ..., d.

    Each matrix:
      1. eps ~ ``sample_eps(eps_range, no_eps_rate)``, A from ``generate_matrix``;
      2. optionally A <- A (+) 0 of size ``pad_to`` x ``pad_to``, Eq. (14);
      3. features = Schur powers; matrices failing the doubling test
         (``doubling_error > DOUBLING_TOL``) are rejected and resampled.
    No rescaling by rho is applied, hence rho(A) <= ||J|| + eps <= 1 + eps.

    A fixed eps is obtained with ``eps_range=(eps, eps)``, ``no_eps_rate=0``.

    Parameters:
        d: dimension of the generated matrices (d_2 in Eq. (14)).
        pad_to: dimension d_1 >= d seen by the model, or None (= d).

    Returns:
        dict with
          "labels":   torch.long (N,), class index m - 1,
          "features": torch.float32 (N, D, D*D), D = pad_to or d,
          "targets":  torch.float32 (N, D), soft targets q_{m, eps},
          "eps":      np.ndarray (N,), perturbation magnitude ||eps E||_2,
          "rho":      np.ndarray (N,), spectral radius rho(A),
          "cond_S":   np.ndarray (N,), kappa_2(S).
    """
    D = d if pad_to is None else pad_to
    labels, features, targets, epss, rhos, conds = [], [], [], [], [], []

    for max_block_size in range(1, d + 1):
        print(
            f"Generating class with d={d}, max_block_size={max_block_size}...",
            end="",
            flush=True,
        )
        accepted = 0
        while accepted < matrices_per_class:
            eps = sample_eps(eps_range, no_eps_rate)
            A, rho, cond_S = generate_matrix(d, max_block_size, eps)
            # rho-normalisation is disabled. Dividing by rho replaces J by
            # J / rho, which is not a Jordan matrix (superdiagonal 1 / rho);
            # writing J / rho = D J D^{-1}, D = diag(rho^i), the constraint
            # kappa(S) <= 200 d of Eq. (1) would only hold up to a factor
            # rho^(d-1). Without it, rho(A) <= ||J|| + eps <= 1 + eps_max.
            # if rho > 1:
            #     A /= rho
            #     eps /= rho
            #     rho = 1.0
            if D > d:
                M = np.zeros((D, D))
                M[:d, :d] = A
                A = M

            powers = per_power_features(A)
            if doubling_error(powers) <= DOUBLING_TOL:
                labels.append(max_block_size - 1)
                features.append(powers.reshape(D, D * D))
                targets.append(soft_target(max_block_size, eps, D))
                epss.append(eps)
                rhos.append(rho)
                conds.append(cond_S)
                accepted += 1
        print("Done.")

    return {
        "labels": torch.tensor(labels, dtype=torch.long),
        "features": torch.tensor(np.stack(features), dtype=torch.float32),
        "targets": torch.stack(targets),
        "eps": np.array(epss, dtype=float),
        "rho": np.array(rhos, dtype=float),
        "cond_S": np.array(conds, dtype=float),
    }


# ----------------------------------------------------------------------------
# Model (Sec. 3.2, Fig. 3, Table 1)
# ----------------------------------------------------------------------------
class MatrixEncoder(nn.Module):
    """Dimension-specific encoder E_d: R^{d^2 + 1} -> R^{d_latent}; MLP with
    three hidden layers of width 128 and ReLU activations. The input of token
    k is [vec(T^k); k/d], i.e. the power together with its normalised index
    (plan 2026-10-11_small_campaign_positional_encoding)."""

    def __init__(self, d, out_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d * d + 1, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, F_k):
        return self.net(F_k)


class JordanClassifier(nn.Module):
    """Dimension-specific classification head C_d: R^{d_latent} -> R^d; MLP
    with one hidden layer of width 128. Outputs logits."""

    def __init__(self, num_classes, in_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, num_classes)
        )

    def forward(self, h):
        return self.net(h)


class JordanTransformer(nn.Module):
    """Dimension-independent Transformer encoder (2 layers, 4 heads,
    feed-forward width 4 * dim). It has no positional encoding of its own; the
    power index k is given to the encoders E_d (see ``JordanNet.forward``)."""

    def __init__(self, dim, num_layers=2, num_heads=4):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=4 * dim,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers, enable_nested_tensor=False
        )

    def forward(self, Z, return_attention=False):
        """
        Parameters:
            Z: (B, L, dim) input sequence.
            return_attention: if True, also return the list of per-layer
                attention matrices (B, L, L), averaged over heads.
        """
        if not return_attention:
            return self.encoder(Z)

        # Manual pass: the attention weights are recomputed from each layer's
        # input (the layers are post-LN, so self_attn sees the raw input),
        # then the layer itself is applied unchanged.
        all_attentions = []
        x = Z
        for layer in self.encoder.layers:
            _, attn_weights = layer.self_attn(x, x, x, need_weights=True)
            all_attentions.append(attn_weights)
            x = layer(x)

        return x, all_attentions


class JordanNet(nn.Module):
    """
    Full model (Fig. 3): per-dimension encoders E_d, a shared LayerNorm,
    the shared Transformer, mean pooling and per-dimension heads C_d.

    Note: ``train_jordan_net`` never optimises ``self.norm``, so its affine
    parameters stay at gamma = 1, beta = 0 (parameter-free LayerNorm).
    """

    def __init__(self, encode_dim=32, num_heads=4):
        super().__init__()
        self.encode_dim = encode_dim

        self.supported_dimensions = set()

        self.encoders = nn.ModuleDict()
        self.norm = nn.LayerNorm(encode_dim)
        self.classifiers = nn.ModuleDict()
        self.transformer = JordanTransformer(
            encode_dim, num_layers=2, num_heads=num_heads
        )

    def add_dimension(self, d):
        """Add a new encoder E_d and head C_d for matrices of dimension d."""
        if d in self.supported_dimensions:
            raise ValueError(f"Dimension {d} is already supported.")
        self.supported_dimensions.add(d)
        self.encoders[str(d)] = MatrixEncoder(d, out_dim=self.encode_dim)
        self.classifiers[str(d)] = JordanClassifier(
            num_classes=d, in_dim=self.encode_dim
        )

    def forward(self, d, features, return_attention=False):
        """
        Parameters:
            d: matrix dimension (selects E_d and C_d).
            features: (B, d, d*d), flattened powers T^1, ..., T^d.

        Returns:
            logits (B, d); with ``return_attention`` also the per-layer
            attention matrices and the encoder outputs y_k (B, d, d_latent)
            before the LayerNorm.
        """
        # Append k/d, k = 1..d, as an extra input column: (B, d, d*d + 1).
        # Without it the model is a permutation-invariant function of the
        # set {T^1, ..., T^d} (encoders act per token, no PE, mean pooling).
        k = torch.arange(1, d + 1, dtype=features.dtype, device=features.device)
        k_col = (k / d).view(1, d, 1).expand(features.shape[0], d, 1)
        features = torch.cat([features, k_col], dim=-1)

        Z_e = self.encoders[str(d)](features)  # (B, d, d_latent)
        Z = self.norm(Z_e)

        if return_attention:
            Z, attn_weights = self.transformer(Z, return_attention=True)
        else:
            Z = self.transformer(Z)

        h = Z.mean(dim=1)  # mean pooling over the d tokens
        logits = self.classifiers[str(d)](h)

        if return_attention:
            return logits, attn_weights, Z_e
        return logits


def load_checkpoint(path):
    """
    Load a state dict onto the CPU.

    ``weights_only=False`` is required by the existing checkpoints, which were
    saved from DirectML tensors; only load trusted files.
    """
    return torch.load(path, map_location="cpu", weights_only=False)


def save_checkpoint(model, path):
    """Save the state dict of ``model`` with all tensors moved to the CPU, so
    the checkpoint does not depend on the training device."""
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


def load_model(path, dimensions, device="cpu"):
    """Build a JordanNet supporting ``dimensions``, load the state dict from
    ``path`` and move it to ``device`` in eval mode."""
    model = JordanNet(encode_dim=32)
    for d in dimensions:
        model.add_dimension(d)
    model.load_state_dict(load_checkpoint(path))
    model.to(device)
    model.eval()
    return model


# ----------------------------------------------------------------------------
# Training (Sec. 3.3)
# ----------------------------------------------------------------------------
def kl_loss(logits, target_dist, reduction="batchmean"):
    """
    KL divergence D_KL(q || q_hat), Eq. (13), with q_hat = softmax(logits).

    Parameters:
        logits: (B, C); target_dist: (B, C), rows sum to 1.
        reduction: "batchmean" (average over the batch) or "none" (elementwise;
            sum over the last dimension for per-sample values).
    """
    log_probs = torch.log_softmax(logits, dim=-1)
    return torch.nn.functional.kl_div(log_probs, target_dist, reduction=reduction)


def train_jordan_net(
    model,
    datasets,
    checkpoint_path,
    device,
    num_epochs=50,
    batch_size=64,
    lr=1e-3,
    patience=3,
    train_transformer=True,
    history_path=None,
):
    """
    Train ``model`` with Adam, cosine annealing (no restarts), an 80/20
    train/validation split and early stopping on the validation KL loss.

    Only the encoders and heads of the dimensions in ``datasets`` (and the
    Transformer if ``train_transformer``) are optimised. Within an epoch the
    dimensions are processed one after another.

    Parameters:
        datasets: dict d -> dataset returned by ``generate_dataset``.
        checkpoint_path: the best model (lowest validation loss) is saved here
            and loaded back at the end of training; the returned model is
            this best model.
        history_path: optional CSV with per-epoch losses and learning rate.
    """
    training_dimensions = list(datasets.keys())
    if not set(training_dimensions).issubset(model.supported_dimensions):
        raise ValueError(
            f"Model does not support all training dimensions. "
            f"Model supports: {model.supported_dimensions}, "
            f"Training dimensions: {training_dimensions}"
        )
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    if history_path is not None:
        os.makedirs(os.path.dirname(history_path), exist_ok=True)
        with open(history_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "lr"])

    train_loaders = {}
    val_loaders = {}
    for d in training_dimensions:
        features = datasets[d]["features"]
        targets = datasets[d]["targets"]

        # Split train/validation (80/20)
        n_samples = features.size(0)
        idx = torch.randperm(n_samples)
        train_idx = idx[: int(0.8 * n_samples)]
        val_idx = idx[int(0.8 * n_samples) :]

        train_loaders[d] = DataLoader(
            TensorDataset(features[train_idx], targets[train_idx]),
            batch_size=batch_size,
            shuffle=True,
        )
        val_loaders[d] = DataLoader(
            TensorDataset(features[val_idx], targets[val_idx]),
            batch_size=batch_size,
            shuffle=False,
        )

    model.to(device)

    parameters = []
    if train_transformer:
        parameters.extend(model.transformer.parameters())
    for d in training_dimensions:
        parameters.extend(model.encoders[str(d)].parameters())
        parameters.extend(model.classifiers[str(d)].parameters())

    optimizer = torch.optim.Adam(parameters, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    n_train = sum(len(train_loaders[d].dataset) for d in training_dimensions)
    n_val = sum(len(val_loaders[d].dataset) for d in training_dimensions)
    best_val_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        # ===== TRAIN =====
        model.train()
        train_loss = 0.0
        for d in training_dimensions:
            for batch_features, batch_dist in train_loaders[d]:
                batch_features = batch_features.to(device)
                batch_dist = batch_dist.to(device)

                optimizer.zero_grad()
                loss = kl_loss(model(d, batch_features), batch_dist)

                if loss.isnan():
                    print("NaN loss encountered, stopping training.")
                    return model

                loss.backward()
                optimizer.step()

                train_loss += loss.item() * batch_features.size(0)
        train_loss /= n_train

        # ===== VALIDATION =====
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for d in training_dimensions:
                for batch_features, batch_dist in val_loaders[d]:
                    batch_features = batch_features.to(device)
                    batch_dist = batch_dist.to(device)
                    loss = kl_loss(model(d, batch_features), batch_dist)
                    val_loss += loss.item() * batch_features.size(0)
        val_loss /= n_val

        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch+1}/{num_epochs}] | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"LR: {current_lr:.2e}"
        )
        if history_path is not None:
            with open(history_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch, train_loss, val_loss, current_lr])

        # ===== EARLY STOPPING =====
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            epochs_no_improve = 0
            save_checkpoint(model, checkpoint_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(
                    f"Early stopping triggered at epoch {epoch+1}. "
                    f"Best Val Loss: {best_val_loss:.6f}"
                )
                break

    model.load_state_dict(load_checkpoint(checkpoint_path))
    return model


# ----------------------------------------------------------------------------
# Evaluation (Sec. 4.1)
# ----------------------------------------------------------------------------
RESULT_COLUMNS = ["true_class", "pred_class", "kl_loss", "E_norm", "S_cond", "rad"]


def evaluate(
    model,
    d,
    device,
    matrices_per_class=10_000,
    pad_to=None,
    eps_range=(1e-8, 0.1),
    no_eps_rate=0.1,
    chunk_size=1000,
):
    """
    Evaluate ``model`` on freshly generated matrices of dimension d, optionally
    padded to ``pad_to`` (Eq. (14)). Data are generated in chunks of
    ``chunk_size`` matrices per class to bound memory.

    Returns:
        dict with lists keyed by ``RESULT_COLUMNS``: class indices (m - 1),
        predicted class indices (argmax of q_hat), per-sample KL divergence,
        eps, kappa(S) and rho(A).
    """
    model.eval()
    d_model = d if pad_to is None else pad_to
    results = {key: [] for key in RESULT_COLUMNS}

    for start in range(0, matrices_per_class, chunk_size):
        print(f"Testing: {d=}, {start=}")
        data = generate_dataset(
            d,
            min(chunk_size, matrices_per_class - start),
            eps_range=eps_range,
            no_eps_rate=no_eps_rate,
            pad_to=pad_to,
        )
        results["true_class"].extend(data["labels"].tolist())
        results["E_norm"].extend(data["eps"].tolist())
        results["S_cond"].extend(data["cond_S"].tolist())
        results["rad"].extend(data["rho"].tolist())

        loader = DataLoader(
            TensorDataset(data["features"], data["targets"]),
            batch_size=64,
            shuffle=False,
        )
        with torch.no_grad():
            for batch_features, batch_dists in loader:
                logits = model(d_model, batch_features.to(device))
                loss = kl_loss(logits, batch_dists.to(device), reduction="none")
                results["pred_class"].extend(
                    torch.argmax(logits, dim=-1).cpu().tolist()
                )
                results["kl_loss"].extend(loss.sum(dim=-1).cpu().tolist())

    return results


def save_results(results, path):
    """Write the output of ``evaluate`` to a CSV file at ``path``."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(RESULT_COLUMNS)
        writer.writerows(zip(*(results[key] for key in RESULT_COLUMNS)))
    return path
