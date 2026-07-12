# HQuGAN for Network Intrusion Detection

**Hamiltonian Quantum Generative Adversarial Networks for Network Intrusion Detection**  
Master's Thesis — Mohamed Aziz Khitmi  
Università degli Studi di Salerno — A.A. 2025/2026  
Supervisor: Prof. Christiancarmine Esposito | Co-supervisor: Franco Cirillo

---

## Overview

This repository contains the implementation of a Hamiltonian Quantum GAN (HQuGAN) applied to unsupervised anomaly detection on the NSL-KDD network intrusion detection benchmark.

The system trains exclusively on **normal network traffic** and uses the adversarially trained Hamiltonian discriminator as an anomaly scorer at inference time — no labelled attack data is required during training.

This work extends the baseline HQuGAN proposed by Cirillo & Esposito (ICAART 2025) by:

1. **Diagnosing and fixing mode collapse** in the QAOA generator circuit through per-step noise injection
2. **Introducing a best-checkpoint selection strategy** based on smoothed discriminator energy separation
3. **Systematically characterising the diversity-detection trade-off** through a controlled ablation study over seven noise scale values

---

## Key Results

| Configuration | ROC-AUC | Recall | Precision | Entropy ratio |
|---|---|---|---|---|
| σ = 0.15 (diversity-optimised) | 0.708 | **1.000** | 0.557 | 0.874 |
| σ = 0.50 (detection-optimised) | **0.829** | 0.997 | 0.558 | 0.838 |

- Trained on normal traffic only — zero labelled attack examples used
- Mode collapse fully resolved: inter-sample std increased from 0.000 to 0.034
- Best-checkpoint strategy recovered +0.184 AUC over end-of-training checkpoint at no additional cost

---

## Architecture

```
NSL-KDD (41 features)
    → Standardisation + PCA (4 components) + Quantile normalisation → [0.15, 0.85]
    → Dense angle encoding (RY + RZ, 2 repetitions, ring entanglement)
    → QAOA Generator (3 layers, 6 parameters, + noise injection ξ ~ Uniform(0,1)⁴)
    → Hamiltonian Discriminator (12 Pauli observables: 4×Z + 4×X + 4×ZZ)
    → Energy score → anomaly classification
```

**Generator:** QAOA ansatz with 3 layers, IsingZZ couplings on ring topology, RX mixer.  
Noise injection through RY/RZ gates before variational layers makes the generator stochastic without adding trainable parameters.

**Discriminator:** Classical linear combination of 12 Pauli expectation values (Hamiltonian formulation). 12 trainable weights. At inference, low energy = anomalous connection.

**Training:** WGAN-GP objective. 5 discriminator steps per generator step. Best-checkpoint selection via smoothed energy gap tracking (window = 20 steps).

---

## Repository Structure

```
├── hqugan_noisy_generator.py   # Main implementation — final clean version
├── ablation_noise_scale.json   # Ablation study results across 7 sigma values
├── ablation_noise_scale.png    # Ablation plot: AUC and entropy ratio vs sigma
├── detection_final_s0.15.png   # Detection performance at sigma=0.15
├── detection_final_s0.50.png   # Detection performance at sigma=0.50
├── training_final_s0.15.png    # Training dynamics at sigma=0.15
├── training_final_s0.50.png    # Training dynamics at sigma=0.50
├── mode_collapse_check_final_s0.15.png  # Diversity diagnostic at sigma=0.15
├── mode_collapse_check_final_s0.50.png  # Diversity diagnostic at sigma=0.50
├── diversity_final_s0.15.png   # Sample diversity analysis at sigma=0.15
├── diversity_final_s0.50.png   # Sample diversity analysis at sigma=0.50
└── README.md
```

---

## Requirements

```
python >= 3.11
pennylane == 0.44.1
numpy
scikit-learn
matplotlib
```

Install dependencies:

```bash
pip install pennylane==0.44.1 numpy scikit-learn matplotlib
```

---

## Dataset

The [NSL-KDD dataset](https://www.unb.ca/cic/datasets/nsl.html) is not included in this repository. Download `KDDTrain+.txt` and `KDDTest+.txt` from the official source and place them in the working directory before running.

---

## Running the Code

```bash
python hqugan_noisy_generator.py
```

Key parameters you can modify at the top of the script:

| Parameter | Default | Description |
|---|---|---|
| `noise_scale` | 0.50 | Noise injection magnitude (σ). Set to 0 for deterministic baseline. |
| `n_epochs` | 750 | Training steps |
| `n_qubits` | 4 | Number of qubits |
| `n_layers` | 3 | QAOA circuit depth |
| `lr_disc` | 0.01 | Discriminator learning rate |
| `lr_gen` | 0.005 | Generator learning rate |
| `seed` | 42 | Random seed for reproducibility |

To reproduce the ablation study, run the script for each value of `noise_scale` in {0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50} with `n_epochs = 300`.

---

## Ablation Study Summary

The ablation reveals a **non-monotonic relationship** between noise scale and ROC-AUC:

| σ | Entropy ratio | ROC-AUC |
|---|---|---|
| 0.00 | 0.688 | 0.720 |
| 0.05 | 0.864 | 0.705 |
| 0.10 | 0.755 | 0.682 |
| 0.15 | 0.840 | 0.708 |
| 0.20 | 0.767 | 0.625 |
| 0.30 | 0.598 | 0.818 |
| 0.50 | 0.870 | **0.829** |

The dip at σ=0.20 reflects an intermediate regime where noise disrupts discriminator convergence without yet producing stable energy separation between real and generated states.

---

## Limitations

- All experiments run on a **noiseless classical statevector simulator** (`default.qubit` in PennyLane). Results do not account for real hardware noise.
- **4 qubits** → 16-dimensional Hilbert space. Precision ceiling (~0.557) is a scale constraint, not a model failure.
- **Single random seed** (42). Multiple seeds would strengthen statistical validity.
- Evaluated on **NSL-KDD only** — a 2001-era simulation environment.

---

## Citation

If you use this code, please cite:

```
@mastersthesis{khitmi2025hqugan,
  title={Hamiltonian Quantum Generative Adversarial Networks for Network Intrusion Detection},
  author={Khitmi, Mohamed Aziz},
  school={Università degli Studi di Salerno},
  year={2025}
}
```

This work builds on:

```
@inproceedings{cirillo2025,
  title={Intrusion Detection System Based on Quantum Generative Adversarial Network},
  author={Cirillo, Franco and Esposito, Christiancarmine},
  booktitle={Proceedings of the 17th International Conference on Agents and Artificial Intelligence (ICAART 2025)},
  pages={830--838},
  year={2025},
  organization={SCITEPRESS}
}
```

---

## License

MIT License — free to use and modify with attribution.
