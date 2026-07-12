"""
HQuGAN with Noise Injection for Network Intrusion Detection
Author: Mohamed Aziz Khitmi
Supervisor: Prof. Christiancarmine Esposito
Co-supervisor: Franco Cirillo
Università degli Studi di Salerno — A.Y. 2025/2026

Generator circuit: H → RY(π·ξ) → RZ(π·ξ·α) → QAOA(θ)
where ξ ~ Uniform(0,1)^n_qubits is sampled fresh each step.
Setting noise_scale=0 recovers the original deterministic generator.

Usage:
    python hqugan_noisy_generator.py                 # single run
    python hqugan_noisy_generator.py --ablation      # noise_scale sweep
    python hqugan_noisy_generator.py --final-runs    # both 0.15 and 0.50
"""

import argparse
import json
import os
import random
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import LabelEncoder, QuantileTransformer, StandardScaler

import pennylane as qml
from pennylane import numpy as pnp

print(f"PennyLane version: {qml.version()}")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Config:
    experiment_name: str = "hqugan_noisy"
    seed: int = 42
    n_qubits: int = 4
    n_layers: int = 3
    noise_scale: float = 0.15
    noise_rz_alpha: float = 0.5
    n_selected_features: int = 4
    n_pca_components: int = 4
    feature_range: Tuple[float, float] = (0.15, 0.85)
    encoding_reps: int = 2
    wzz: float = 1.0
    wz: float = 0.6
    wx: float = 1.0
    steps: int = 750
    disc_steps: int = 5
    lr_d: float = 0.01
    lr_g: float = 0.005
    init_scale_theta: float = 0.25
    init_scale_phi: float = 0.25
    clip_phi: float = 2.0
    clip_theta: float = 3.0
    lambda_gp: float = 10.0
    n_real_samples: int = 1000
    log_every: int = 25
    checkpoint_every: int = 100

    def to_dict(self):
        return asdict(self)


cfg = Config()
random.seed(cfg.seed)
np.random.seed(cfg.seed)
pnp.random.seed(cfg.seed)

dev = qml.device("default.qubit", wires=cfg.n_qubits)
print(f"Device: default.qubit | {cfg.n_qubits} qubits")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

NSL_KDD_COLUMNS = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes',
    'land','wrong_fragment','urgent','hot','num_failed_logins','logged_in',
    'num_compromised','root_shell','su_attempted','num_root','num_file_creations',
    'num_shells','num_access_files','num_outbound_cmds','is_host_login',
    'is_guest_login','count','srv_count','serror_rate','srv_serror_rate',
    'rerror_rate','srv_rerror_rate','same_srv_rate','diff_srv_rate',
    'srv_diff_host_rate','dst_host_count','dst_host_srv_count',
    'dst_host_same_srv_rate','dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate',
    'dst_host_serror_rate','dst_host_srv_serror_rate',
    'dst_host_rerror_rate','dst_host_srv_rerror_rate','label','difficulty'
]
CATEGORICAL_COLS = ['protocol_type', 'service', 'flag']
TOP_FEATURES = [
    'src_bytes','dst_bytes','count','srv_count',
    'serror_rate','srv_serror_rate','same_srv_rate',
    'dst_host_srv_count','dst_host_same_srv_rate','dst_host_serror_rate'
]


def load_nsl_kdd(train_path, test_path=None):
    print("Loading NSL-KDD...")
    train_df = pd.read_csv(train_path, header=None, names=NSL_KDD_COLUMNS)
    test_df = (pd.read_csv(test_path, header=None, names=NSL_KDD_COLUMNS)
               if test_path and os.path.exists(test_path) else None)

    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        train_df[col] = le.fit_transform(train_df[col].astype(str))
        if test_df is not None:
            test_df[col] = test_df[col].astype(str).apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else 0)

    train_df['binary_label'] = (train_df['label'] != 'normal').astype(int)
    if test_df is not None:
        test_df['binary_label'] = (test_df['label'] != 'normal').astype(int)

    selected = [f for f in TOP_FEATURES if f in train_df.columns][:cfg.n_selected_features]
    X_tr = train_df[selected].values.astype(np.float32)
    y_tr = train_df['binary_label'].values
    X_te = test_df[selected].values.astype(np.float32) if test_df is not None else None
    y_te = test_df['binary_label'].values if test_df is not None else None

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te) if X_te is not None else None

    pca = PCA(n_components=cfg.n_pca_components)
    X_tr = pca.fit_transform(X_tr)
    X_te = pca.transform(X_te) if X_te is not None else None

    qt = QuantileTransformer(n_quantiles=min(1000, len(X_tr)),
                             output_distribution='uniform',
                             random_state=cfg.seed)
    X_tr = qt.fit_transform(X_tr)
    X_te = qt.transform(X_te) if X_te is not None else None

    lo, hi = cfg.feature_range
    X_tr = X_tr * (hi - lo) + lo
    X_te = X_te * (hi - lo) + lo if X_te is not None else None

    print(f"  Train: {X_tr.shape} | Test: {X_te.shape if X_te is not None else 'N/A'}")
    print(f"  Normal: {(y_tr==0).sum()} | Attack: {(y_tr==1).sum()}")
    return X_tr, y_tr, X_te, y_te


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def _ring_pairs(n):
    return [(i, (i + 1) % n) for i in range(n)]


def encode_data(features):
    for rep in range(cfg.encoding_reps):
        for i in range(cfg.n_qubits):
            qml.RY(np.pi * features[i], wires=i)
            qml.RZ(np.pi * features[i] * 0.5, wires=i)
        if rep < cfg.encoding_reps - 1:
            for i, j in _ring_pairs(cfg.n_qubits):
                qml.CNOT(wires=[i, j])


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def noisy_generator_circuit(theta, xi):
    pairs = _ring_pairs(cfg.n_qubits)
    for i in range(cfg.n_qubits):
        qml.Hadamard(wires=i)
    if cfg.noise_scale > 0.0:
        for i in range(cfg.n_qubits):
            qml.RY(np.pi * cfg.noise_scale * float(xi[i]), wires=i)
            qml.RZ(np.pi * cfg.noise_scale * cfg.noise_rz_alpha * float(xi[i]), wires=i)
    for l in range(cfg.n_layers):
        gamma, beta = theta[l, 0], theta[l, 1]
        for i, j in pairs:
            qml.IsingZZ(2.0 * gamma * cfg.wzz, wires=[i, j])
        for i in range(cfg.n_qubits):
            qml.RZ(2.0 * gamma * cfg.wz, wires=i)
        for i in range(cfg.n_qubits):
            qml.RX(2.0 * beta * cfg.wx, wires=i)


def sample_noise():
    return np.random.uniform(0.0, 1.0, size=(cfg.n_qubits,))


# ---------------------------------------------------------------------------
# Discriminator
# ---------------------------------------------------------------------------

OPS = (
    [qml.PauliZ(i) for i in range(cfg.n_qubits)] +
    [qml.PauliX(i) for i in range(cfg.n_qubits)] +
    [qml.PauliZ(i) @ qml.PauliZ(j) for i, j in _ring_pairs(cfg.n_qubits)]
)
N_OPS = len(OPS)
print(f"Discriminator: {N_OPS} Pauli operators")


def _expval_disc(phi):
    return qml.expval(qml.Hamiltonian(phi, OPS))


# ---------------------------------------------------------------------------
# QNodes
# ---------------------------------------------------------------------------

@qml.qnode(dev, interface="autograd", diff_method="best")
def qnode_real(phi, features):
    encode_data(features)
    return _expval_disc(phi)


@qml.qnode(dev, interface="autograd", diff_method="best")
def qnode_fake(theta, phi, xi):
    noisy_generator_circuit(theta, xi)
    return _expval_disc(phi)


@qml.qnode(dev, interface="autograd", diff_method="best")
def fake_state_vector(theta, xi):
    noisy_generator_circuit(theta, xi)
    return qml.state()


@qml.qnode(dev, interface="autograd", diff_method="best")
def real_state_vector(features):
    encode_data(features)
    return qml.state()


@qml.qnode(dev, interface="autograd", diff_method="best")
def fake_probs(theta, xi):
    noisy_generator_circuit(theta, xi)
    return qml.probs(wires=range(cfg.n_qubits))


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def disc_loss(phi, theta, features, xi):
    gp = cfg.lambda_gp * (pnp.linalg.norm(phi) - 1.0) ** 2
    return (qnode_fake(theta, phi, xi) - qnode_real(phi, features)) + gp


def gen_loss(theta, phi, xi):
    return -qnode_fake(theta, phi, xi)


def state_fidelity(theta, xi, features):
    return float(pnp.abs(pnp.vdot(real_state_vector(features),
                                   fake_state_vector(theta, xi))) ** 2)


# ---------------------------------------------------------------------------
# Diversity metric
# ---------------------------------------------------------------------------

def sample_diversity(theta, n_samples=50):
    n_basis = 2 ** cfg.n_qubits
    all_probs = np.array([fake_probs(theta, sample_noise()) for _ in range(n_samples)])
    eps = 1e-12
    mean_entropy = (-(all_probs + eps) * np.log2(all_probs + eps)).sum(axis=1).mean()
    return {
        "mean_entropy":          float(mean_entropy),
        "max_entropy":           float(np.log2(n_basis)),
        "entropy_ratio":         float(mean_entropy / np.log2(n_basis)),
        "ground_state_prob_mean": float(all_probs[:, 0].mean()),
        "inter_sample_std":      float(all_probs.std(axis=0).mean()),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

class TrainingLog:
    def __init__(self):
        self.L_D = []; self.L_G = []
        self.E_real = []; self.E_fake = []
        self.fidelity = []; self.phi_norm = []
        self.diversity_steps = []; self.diversity_vals = []

    def record(self, ld, lg, er, ef, fid, pn):
        self.L_D.append(float(ld)); self.L_G.append(float(lg))
        self.E_real.append(float(er)); self.E_fake.append(float(ef))
        self.fidelity.append(float(fid)); self.phi_norm.append(float(pn))

    def record_diversity(self, step, div):
        self.diversity_steps.append(step)
        self.diversity_vals.append(div)

    def to_dict(self):
        return {k: getattr(self, k) for k in
                ['L_D','L_G','E_real','E_fake','fidelity','phi_norm',
                 'diversity_steps','diversity_vals']}


def train(X_train, y_train):
    rng = np.random.default_rng(cfg.seed)
    theta = pnp.array(rng.uniform(-cfg.init_scale_theta, cfg.init_scale_theta,
                                   (cfg.n_layers, 2)), requires_grad=True)
    phi = pnp.array(rng.uniform(-cfg.init_scale_phi, cfg.init_scale_phi,
                                 (N_OPS,)), requires_grad=True)
    print(f"Generator params: {theta.size}  |  Discriminator params: {phi.size}")

    opt_d = qml.GradientDescentOptimizer(stepsize=cfg.lr_d)
    opt_g = qml.GradientDescentOptimizer(stepsize=cfg.lr_g)

    log = TrainingLog()
    idx = np.arange(min(cfg.n_real_samples, len(X_train)))
    np.random.shuffle(idx)

    best_phi   = pnp.array(np.array(phi).copy(), requires_grad=False)
    best_theta = pnp.array(np.array(theta).copy(), requires_grad=False)
    best_sep, best_step = -np.inf, 0
    sep_window = []
    div = {}

    print(f"\nTraining {cfg.steps} steps  |  noise_scale={cfg.noise_scale}")
    print("-" * 70)
    t0 = time.time()

    for step in range(cfg.steps):
        features = pnp.array(X_train[idx[step % len(idx)]], requires_grad=False)
        xi = sample_noise()

        for _ in range(cfg.disc_steps):
            phi = opt_d.step(lambda ph: disc_loss(ph, theta, features, xi), phi)
            phi = pnp.clip(phi, -cfg.clip_phi, cfg.clip_phi)
            phi.requires_grad = True

        theta = opt_g.step(lambda th: gen_loss(th, phi, xi), theta)
        theta = pnp.clip(theta, -cfg.clip_theta, cfg.clip_theta)
        theta.requires_grad = True

        er  = float(qnode_real(phi, features))
        ef  = float(qnode_fake(theta, phi, xi))
        ld  = (ef - er) + cfg.lambda_gp * (pnp.linalg.norm(phi) - 1.0) ** 2
        fid = state_fidelity(theta, xi, features)
        log.record(ld, -ef, er, ef, fid, float(pnp.linalg.norm(phi)))

        sep = er - ef
        sep_window.append(sep)
        if len(sep_window) > 20:
            sep_window.pop(0)
        if float(np.mean(sep_window)) > best_sep and step >= 20:
            best_sep   = float(np.mean(sep_window))
            best_phi   = pnp.array(np.array(phi).copy(), requires_grad=False)
            best_theta = pnp.array(np.array(theta).copy(), requires_grad=False)
            best_step  = step

        if step % 100 == 0:
            div = sample_diversity(theta, n_samples=50)
            log.record_diversity(step, div)

        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            div_str = f"  entropy={div['entropy_ratio']:.2f}" if step % 100 == 0 else ""
            print(f"  step {step:4d} | L_D={float(ld):+.4f} | "
                  f"E_r={er:.3f} | E_f={ef:.3f} | sep={sep:+.3f} | "
                  f"t={time.time()-t0:.1f}s{div_str}")

        if cfg.checkpoint_every and step % cfg.checkpoint_every == 0 and step > 0:
            _save_checkpoint(step, theta, phi, log)

    print("-" * 70)
    print(f"Done in {time.time()-t0:.1f}s  |  best phi at step {best_step} "
          f"(sep={best_sep:.4f})")
    return theta, phi, log, best_theta, best_phi, best_step


def _save_checkpoint(step, theta, phi, log, dirpath="checkpoints"):
    os.makedirs(dirpath, exist_ok=True)
    with open(os.path.join(dirpath, f"ckpt_{step}.json"), "w") as f:
        json.dump({"step": step, "theta": np.array(theta).tolist(),
                   "phi": np.array(phi).tolist(), "config": cfg.to_dict(),
                   "log": log.to_dict()}, f, indent=2)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(phi, X_test, y_test, n_eval=2000):
    energies, labels = [], []
    for i in range(min(n_eval, len(X_test))):
        energies.append(float(qnode_real(phi, pnp.array(X_test[i], requires_grad=False))))
        labels.append(y_test[i])
    energies, labels = np.array(energies), np.array(labels)

    auc = max(roc_auc_score(labels, energies),
              roc_auc_score(labels, -energies))
    fpr, tpr, thresholds = roc_curve(labels, energies)
    preds = (energies >= thresholds[np.argmax(tpr - fpr)]).astype(int)

    return energies, labels, {
        "roc_auc":   auc,
        "accuracy":  accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall":    recall_score(labels, preds, zero_division=0),
    }, (fpr, tpr, auc)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_training(log, run_label, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    axes[0,0].plot(log.L_D, label="Discriminator", alpha=0.7)
    axes[0,0].plot(log.L_G, label="Generator", alpha=0.7)
    axes[0,0].set(xlabel="Step", ylabel="Loss", title="Training losses")
    axes[0,0].legend(); axes[0,0].grid(True, alpha=0.3)

    axes[0,1].plot(log.E_real, label="E_real", alpha=0.7)
    axes[0,1].plot(log.E_fake, label="E_fake", alpha=0.7)
    axes[0,1].set(xlabel="Step", ylabel="Energy", title="Discriminator energies")
    axes[0,1].legend(); axes[0,1].grid(True, alpha=0.3)

    axes[1,0].plot(log.fidelity, color="green", alpha=0.7)
    axes[1,0].set(xlabel="Step", ylabel="Fidelity",
                  title="Generator-real fidelity", ylim=(0, 1.05))
    axes[1,0].grid(True, alpha=0.3)

    if log.diversity_steps:
        ent = [d["entropy_ratio"] for d in log.diversity_vals]
        axes[1,1].plot(log.diversity_steps, ent, color="purple", marker="o", ms=5)
        axes[1,1].axhline(y=1.0, color="red", linestyle="--", alpha=0.5)
        axes[1,1].set(xlabel="Step", ylabel="Entropy ratio",
                      title="Sample diversity", ylim=(0, 1.1))
        axes[1,1].grid(True, alpha=0.3)

    plt.suptitle(f"HQuGAN training — {run_label}", fontsize=14)
    plt.tight_layout()
    p = os.path.join(out_dir, f"training_{run_label}.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {p}")


def plot_detection(energies, y_test, roc_data, run_label, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].hist(energies[y_test==0], bins=40, alpha=0.6,
                 label="Normal", color="steelblue", density=True)
    axes[0].hist(energies[y_test==1], bins=40, alpha=0.6,
                 label="Attack", color="tomato", density=True)
    axes[0].set(xlabel="Discriminator energy", ylabel="Density",
                title="Energy distribution by class")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    fpr, tpr, auc = roc_data
    axes[1].plot(fpr, tpr, "b-", lw=2, label=f"AUC = {auc:.3f}")
    axes[1].plot([0,1], [0,1], "k--", alpha=0.5)
    axes[1].set(xlabel="FPR", ylabel="TPR", title="ROC curve")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.suptitle(f"Detection performance — {run_label}", fontsize=14)
    plt.tight_layout()
    p = os.path.join(out_dir, f"detection_{run_label}.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {p}")


def plot_mode_collapse_check(theta, run_label, out_dir, n_samples=5):
    os.makedirs(out_dir, exist_ok=True)
    n_basis = 2 ** cfg.n_qubits
    xlabels = [f"|{bin(i)[2:].zfill(cfg.n_qubits)}⟩" for i in range(n_basis)]

    fig, axes = plt.subplots(1, n_samples, figsize=(4 * n_samples, 4), sharey=True)
    for s, ax in enumerate(axes):
        probs = np.array(fake_probs(theta, sample_noise()))
        ax.bar(range(n_basis), probs, alpha=0.75)
        ax.axhline(y=1.0/n_basis, color="red", linestyle="--", alpha=0.5,
                   label="Uniform" if s == 0 else "")
        ax.set_xticks(range(n_basis))
        ax.set_xticklabels(xlabels, rotation=55, ha="right", fontsize=8)
        ax.set_title(f"ξ draw #{s+1}", fontsize=10)
        ax.set_ylim(0, 1)
        if s == 0:
            ax.set_ylabel("Probability"); ax.legend(fontsize=8)

    fig.suptitle(f"Mode collapse check — {run_label}  (noise_scale={cfg.noise_scale})\n"
                 "Each panel = independent noise draw.", fontsize=12)
    plt.tight_layout()
    p = os.path.join(out_dir, f"mode_collapse_check_{run_label}.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {p}")


def plot_ablation(results, out_dir="results_ablation"):
    os.makedirs(out_dir, exist_ok=True)
    scales  = [r["noise_scale"]   for r in results]
    aucs    = [r["roc_auc"]       for r in results]
    entropy = [r["entropy_ratio"] for r in results]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()

    ln1 = ax1.plot(scales, aucs,    "o-",  color="#185FA5", lw=2, ms=7, label="ROC-AUC")
    ln2 = ax2.plot(scales, entropy, "s--", color="#1D9E75", lw=2, ms=7, label="Entropy ratio")

    for x, y in zip(scales, aucs):
        ax1.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                     xytext=(0, 10), ha="center", fontsize=8, color="#185FA5")
    for x, y in zip(scales, entropy):
        ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                     xytext=(0, -14), ha="center", fontsize=8, color="#1D9E75")

    ax1.axvline(x=0.15, color="gray", linestyle=":", alpha=0.6, lw=1.2)
    ax1.axvline(x=0.50, color="gray", linestyle=":", alpha=0.6, lw=1.2)
    ax1.text(0.15, 0.42, "diversity\noptimum", ha="center", fontsize=8, color="gray")
    ax1.text(0.50, 0.42, "AUC\noptimum",      ha="center", fontsize=8, color="gray")

    ax1.set_xlabel("noise_scale", fontsize=12)
    ax1.set_ylabel("ROC-AUC", color="#185FA5", fontsize=12)
    ax2.set_ylabel("Entropy ratio", color="#1D9E75", fontsize=12)
    ax1.tick_params(axis="y", labelcolor="#185FA5")
    ax2.tick_params(axis="y", labelcolor="#1D9E75")
    ax1.set_ylim(0.4, 1.0); ax2.set_ylim(0.4, 1.0)
    ax1.set_xticks(scales)
    ax1.set_title("Ablation: noise_scale vs ROC-AUC and sample diversity", fontsize=13)
    ax1.grid(True, alpha=0.3)
    ax1.legend(ln1 + ln2, [l.get_label() for l in ln1 + ln2],
               loc="upper left", fontsize=10)

    plt.tight_layout()
    p = os.path.join(out_dir, "ablation_noise_scale.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Saved: {p}")


# ---------------------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------------------

def run_ablation(X_train, y_train, X_test, y_test,
                 scales=(0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)):
    results = []
    original_scale, original_steps = cfg.noise_scale, cfg.steps
    cfg.steps = 300

    for scale in scales:
        cfg.noise_scale = scale
        random.seed(cfg.seed); np.random.seed(cfg.seed); pnp.random.seed(cfg.seed)
        print(f"\n{'='*60}\nABLATION: noise_scale = {scale}\n{'='*60}")

        theta, phi, log, best_theta, best_phi, _ = train(X_train, y_train)
        div = sample_diversity(theta, n_samples=100)
        _, _, metrics, _ = evaluate(best_phi, X_test, y_test)

        results.append({
            "noise_scale":       scale,
            "entropy_ratio":     round(div["entropy_ratio"], 3),
            "ground_state_prob": round(div["ground_state_prob_mean"], 3),
            "inter_sample_std":  round(div["inter_sample_std"], 4),
            "roc_auc":           round(metrics["roc_auc"], 4),
            "accuracy":          round(metrics["accuracy"], 4),
        })
        print(f"  entropy_ratio={div['entropy_ratio']:.3f}  "
              f"ROC-AUC={metrics['roc_auc']:.4f}")

    cfg.noise_scale, cfg.steps = original_scale, original_steps

    print("\n" + "="*70 + "\nABLATION RESULTS\n" + "="*70)
    print(f"{'noise_scale':>12} | {'entropy_ratio':>13} | {'ground_prob':>11} | "
          f"{'inter_std':>9} | {'ROC-AUC':>8} | {'accuracy':>8}")
    print("-"*70)
    for r in results:
        print(f"{r['noise_scale']:>12.2f} | {r['entropy_ratio']:>13.3f} | "
              f"{r['ground_state_prob']:>11.3f} | {r['inter_sample_std']:>9.4f} | "
              f"{r['roc_auc']:>8.4f} | {r['accuracy']:>8.4f}")

    with open("ablation_noise_scale.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved: ablation_noise_scale.json")
    plot_ablation(results)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation",    action="store_true")
    parser.add_argument("--final-runs",  action="store_true")
    parser.add_argument("--noise-scale", type=float, default=0.15)
    parser.add_argument("--steps",       type=int,   default=750)
    args = parser.parse_args()

    cfg.noise_scale = args.noise_scale
    cfg.steps       = args.steps

    data_dir   = os.path.join(os.path.dirname(__file__), "data")
    train_path = os.path.join(data_dir, "KDDTrain+.txt")
    test_path  = os.path.join(data_dir, "KDDTest+.txt")
    if not os.path.exists(train_path):
        train_path, test_path = "KDDTrain+.txt", "KDDTest+.txt"
    if not os.path.exists(train_path):
        raise FileNotFoundError("NSL-KDD not found. Expected at data/KDDTrain+.txt")

    X_train, y_train, X_test, y_test = load_nsl_kdd(train_path, test_path)

    if args.ablation:
        run_ablation(X_train, y_train, X_test, y_test)
        return

    if args.final_runs:
        summaries = {}
        for scale in [0.15, 0.50]:
            cfg.noise_scale = scale
            cfg.steps = args.steps
            random.seed(cfg.seed); np.random.seed(cfg.seed); pnp.random.seed(cfg.seed)
            label = f"final_s{scale:.2f}"
            print(f"\n{'='*70}\nFINAL RUN: noise_scale={scale}\n{'='*70}")

            theta, phi, log, best_theta, best_phi, best_step = train(X_train, y_train)
            div = sample_diversity(best_theta, n_samples=200)
            energies, labels, metrics, roc_data = evaluate(best_phi, X_test, y_test)

            print(f"\nBest phi at step {best_step}")
            for k, v in {**div, **metrics}.items():
                print(f"  {k}: {v:.4f}")

            out = f"results_{label}"
            plot_training(log, label, out)
            plot_detection(energies, labels, roc_data, label, out)
            plot_mode_collapse_check(best_theta, label, out)

            summaries[scale] = {"config": cfg.to_dict(), "best_step": best_step,
                                "diversity": div, "metrics": metrics}
            with open(os.path.join(out, "summary.json"), "w") as f:
                json.dump(summaries[scale], f, indent=2)

        print("\n" + "="*70 + "\nFINAL COMPARISON\n" + "="*70)
        print(f"{'Metric':<22} | {'noise_scale=0.15':>18} | {'noise_scale=0.50':>18}")
        print("-"*62)
        for m in ["roc_auc", "accuracy", "precision", "recall"]:
            print(f"{m:<22} | {summaries[0.15]['metrics'][m]:>18.4f} | "
                  f"{summaries[0.50]['metrics'][m]:>18.4f}")
        print(f"{'entropy_ratio':<22} | "
              f"{summaries[0.15]['diversity']['entropy_ratio']:>18.4f} | "
              f"{summaries[0.50]['diversity']['entropy_ratio']:>18.4f}")
        print(f"{'best_step':<22} | {summaries[0.15]['best_step']:>18} | "
              f"{summaries[0.50]['best_step']:>18}")
        print("="*70)

        with open("final_comparison.json", "w") as f:
            json.dump({str(k): v for k, v in summaries.items()}, f, indent=2)
        print("\nSaved: final_comparison.json\nDone.")
        return

    # Single run
    label = f"noisy_s{cfg.noise_scale:.2f}"
    theta, phi, log, best_theta, best_phi, best_step = train(X_train, y_train)
    div = sample_diversity(best_theta, n_samples=200)
    energies, labels, metrics, roc_data = evaluate(best_phi, X_test, y_test)

    print(f"\nBest phi at step {best_step}")
    for k, v in {**div, **metrics}.items():
        print(f"  {k}: {v:.4f}")

    out = f"results_{label}"
    plot_training(log, label, out)
    plot_detection(energies, labels, roc_data, label, out)
    plot_mode_collapse_check(best_theta, label, out)

    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"config": cfg.to_dict(), "best_step": best_step,
                   "diversity": div, "metrics": metrics}, f, indent=2)
    print("\nDone.")


if __name__ == "__main__":
    main()
