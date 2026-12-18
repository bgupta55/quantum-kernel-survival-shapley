# Explainable Quantum-Kernel Survival Analysis (QK-Surv-Shapley)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-brightgreen.svg)](https://www.python.org/)
[![Qiskit: 2.x](https://img.shields.io/badge/Qiskit-2.x-613394.svg)](https://qiskit.org/)

Open-source, fully reproducible implementation of the explainable quantum-kernel survival analysis framework for breast cancer recurrence risk stratification.

This repository provides all software, datasets, execution scripts, raw and aggregated numerical results, hardware execution workflows, and figure generation routines. Every reported metric, figure, and statistical test is reproducible directly from the provided source code and result artifacts.

---

## Table of Contents

- [Overview & Framework Architecture](#overview--framework-architecture)
- [Theoretical & Methodological Summary](#theoretical--methodological-summary)
- [Repository Structure](#repository-structure)
- [Cohorts & Data Provenance](#cohorts--data-provenance)
- [Installation & Environment Setup](#installation--environment-setup)
- [Reproduction Guide](#reproduction-guide)
  - [1. Data Integrity Audit](#1-data-integrity-audit)
  - [2. Multi-Cohort Benchmark & Equivalence Pipeline](#2-multi-cohort-benchmark--equivalence-pipeline)
  - [3. Attribution Scaling & Z-Recursion Timing](#3-attribution-scaling--z-recursion-timing)
  - [4. Extended Revision Experiments](#4-extended-revision-experiments)
  - [5. Quantum Hardware Benchmark (IBM Quantum `ibm_fez`)](#5-quantum-hardware-benchmark-ibm-quantum-ibm_fez)
  - [6. Generating Publication Figures](#6-generating-publication-figures)
- [Claims-to-Artifacts Validation Map](#claims-to-artifacts-validation-map)
- [Hardware Protocols & Error Mitigation](#hardware-protocols--error-mitigation)
- [License](#license)

---

## Overview & Framework Architecture

Survival analysis in high-risk oncology demands both competitive discriminative performance and rigorous, local feature attributions. While quantum kernel methods embed patient covariates into high-dimensional Hilbert spaces via parameterized quantum circuits, evaluating non-linear kernel explanations has traditionally relied on sampling approximations (such as KernelSHAP) prone to stochastic variance and high computational overhead.

This framework introduces:
1. **Clinically Grounded Encoding:** Dimensionality reduction into Tumor-Aggressiveness Composites (TAC) alongside matched clinical feature sets.
2. **Quantum Kernel Survival Models:** Quantum Kernel Ridge Regression (QK-RR) and Quantum Support Vector Machines with $ZZ$-full, $ZZ$-linear, and $Z$ feature maps.
3. **Exact Interventional Shapley Attribution:** Closed-form exact Shapley attribution for non-linear quantum kernel models that satisfies the standard efficiency property to machine precision ($\le 1.8 \times 10^{-15}$).
4. **Dynamic Programming $Z$-Recursion:** An exact $O(|B| \cdot d^2 \cdot n)$ recursive algorithm for product-state quantum kernels, reducing explanation latency to $0.0805\text{ s}$ per patient for $d=13$ ($|B|=50$).
5. **Multi-Cohort Equivalence Testing:** Comprehensive statistical validation across 4 independent cohorts ($N = 5,765$ patients, $2,966$ events) using Nadeau–Bengio corrected cross-validation variance, Two One-Sided Tests (TOST, equivalence margin $\delta = 0.02$), and DerSimonian–Laird meta-analytic pooling with Hartung–Knapp standard errors.
6. **Real Quantum Hardware Validation:** Execution on the 156-qubit IBM Quantum Heron r2 processor (`ibm_fez`) with dynamical decoupling, readout error mitigation via non-negative least squares (NNLS), and depolarizing noise attenuation modeling.

---

## Theoretical & Methodological Summary

### 1. Quantum Kernel Formulation
Given clinical covariates $x \in \mathbb{R}^d$ scaled to $[-\pi, \pi]$ and scaled by bandwidth parameter $\beta > 0$:
$$\Phi(x) = U(x) |0^{\otimes d}\rangle$$
The statevector overlap fidelity defines the quantum kernel:
$$K(x, y) = |\langle \Phi(x) | \Phi(y) \rangle|^2 = |\langle 0^{\otimes d} | U^\dagger(x) U(y) | 0^{\otimes d} \rangle|^2$$

For $ZZ$-feature maps with $L$ repetitions:
$$U(x) = \prod_{l=1}^L \left( \exp\left( -i \sum_{(j,k) \in E} (\pi - \beta x_j)(\pi - \beta x_k) Z_j Z_k \right) \exp\left( -i \sum_{j=1}^d \beta x_j Z_j \right) H^{\otimes d} \right)$$

### 2. Exact Interventional Shapley Attribution & Efficiency
For a kernel survival model $f(x) = \sum_{i=1}^n \alpha_i K(x, z_i)$, the interventional value function over coalition $S \subseteq \{1, \dots, d\}$ with background dataset $B$ is:
$$v(S; x) = \frac{1}{|B|} \sum_{b \in B} f(x_S \sqcup b_{-S})$$
The exact Shapley attribution $\phi_j(x)$ for feature $j$ satisfies:
$$\phi_j(x) = \sum_{S \subseteq \{1,\dots,d\} \setminus \{j\}} \frac{|S|!(d - |S| - 1)!}{d!} \left[ v(S \cup \{j\}; x) - v(S; x) \right]$$

By the standard efficiency property of Shapley values, the attributions sum exactly to the model output centered at the baseline expected value:
$$\sum_{j=1}^d \phi_j(x) = f(x) - \mathbb{E}_{b \in B}[f(b)]$$
which is satisfied to floating-point precision ($\le 1.8 \times 10^{-15}$).

### 3. $O(|B| \cdot d^2 \cdot n)$ Product-State $Z$-Recursion
When using non-entangling $Z$-feature maps, $K(x, y) = \prod_{j=1}^d \cos^2(\beta(x_j - y_j))$. The exact attribution factorizes as:
$$\phi_j(x) = \frac{1}{|B|} \sum_{b \in B} \sum_{i=1}^n \alpha_i \cdot \Delta_j(x, b, z_i) \cdot \sum_{k=0}^{d-1} w(k) \cdot e_k(\Gamma_{-j}(x, b, z_i))$$
where $e_k$ are elementary symmetric polynomials computed via dynamic programming in $O(d^2)$ per background-anchor pair.

---

## Repository Structure

```
.
├── LICENSE                          # Apache 2.0 Open Source License
├── README.md                        # Master documentation and reproduction guide
├── requirements.txt                 # Exact environment dependencies
├── make_figures.py                  # Generates all publication-grade figures
│
├── data/                            # Processed, audit-verified clinical datasets
│   ├── wpbc_clean.csv               # Wisconsin Prognostic Breast Cancer (N=194, 46 events)
│   ├── metabric_clean.npz           # METABRIC clinical & genomic cohort (N=1,903, 1103 events)
│   └── rotterdam.csv                # Rotterdam breast cancer cohort (N=2,982, 1518 events)
│                                    # Note: GBSG2 (N=686, 299 events) is loaded via sksurv
│
├── src/                             # Core library modules
│   ├── common.py                    # Shared data loaders, kernel builders, survival models, stats
│   ├── fastqk.py                    # Fast vectorized statevector quantum kernel engine
│   ├── matched_runner.py            # Multi-cohort stratified cross-validation and hyperparameter tuner
│   ├── wpbc_common.py               # WPBC TAC composite computation and feature utilities
│   └── analysis_lib.py              # Nadeau-Bengio corrected tests and DerSimonian-Laird meta-pooling
│
├── experiments/                     # Primary benchmark experiment suite
│   ├── e00_audit.py                 # Dataset schema, summary stats, and event audit
│   ├── e01_equivalence.py           # Multi-cohort quantum vs classical kernel benchmark (TOST delta=0.02)
│   ├── e02_matched_features.py      # Matched-feature clinical benchmarking across cohorts
│   ├── e03_attribution_scaling.py   # Exact Shapley scaling vs coalition count & Z-recursion
│   ├── e04_qubits_vs_features.py    # Dimension scaling, feature lifting & ansatz capacity
│   ├── e05_noise_prop3.py           # Depolarizing noise simulation and error bounds
│   ├── e06_explanation_quality.py   # Attribution stability, deletion AOPC, insertion AOPC
│   ├── e07_synthetic_ground_truth.py# Ground truth nonlinear feature attribution recovery
│   ├── e08_kernel_geometry.py       # Kernel-Target Alignment (KTA) and Gram matrix spectrum
│   ├── e09_backend_sensitivity.py   # Survival loss sensitivity (Ridge vs IPCW vs SVM)
│   ├── e11_stratification.py        # Kaplan-Meier survival curves on risk quartiles
│   ├── run_pipeline.py              # End-to-end baseline, ablation, and OOF runner
│   ├── run_stats_shap.py            # Bootstrap CIs, permutation tests, exact Shapley vs KernelSHAP
│   ├── wpbc_noise.py                # Depolarizing noise ablation on WPBC
│   └── metabric_eval.py             # METABRIC genomic validation suite
│
├── revision_experiments/            # Extended major revision experiment suite
│   ├── P1A_run.py                   # Extended lower bandwidth edge sweep (beta down to 5e-6)
│   ├── P1A_analysis.py              # Statistical analysis for extended bandwidth sweep
│   ├── P1B_run.py                   # Polynomial kernel reference benchmark (Linear, Quadratic, QK)
│   ├── P1B_analysis.py              # Statistical analysis for polynomial kernel contrasts
│   ├── P1C_verify.py                # Automated cross-check of numerical tables against source artifacts
│   ├── P1D_zrec_timing.py           # Z-recursion per-patient vs per-background timing benchmark
│   ├── P1E_facts.py                 # Verification of clinical provenance and gate counts
│   ├── P1F_figS3.py                 # In-fold inner CV MSE vs bandwidth curves
│   ├── P2A_explain_tuned.py         # Explanation quality metrics under fully tuned hyperparameters
│   ├── P2A_analysis.py              # Explanation quality comparative analysis
│   ├── P2B_sampling_d11.py          # d=11 permutation sampling vs exact enumeration vs KernelSHAP
│   ├── P2B_pruning_metabric_d9.py   # Anchor pruning on d=9 raw METABRIC features
│   ├── P2C_P1F2_hardware.py         # Hardware attenuation and alpha propagation verification
│   ├── P2D_matched_ipcw.py          # Matched-feature IPCW censoring-adjusted kernel ridge
│   ├── P2D_analysis.py              # IPCW statistical contrast analysis
│   ├── e3_sweep.py                  # High-dimensional qubit lifting and circuit depth sweep
│   ├── e4_backend.py                # Kernel loss backend sensitivity analysis
│   ├── e4b_svm.py                   # Survival SVM kernel comparison
│   ├── e5_run.py                    # Multi-repetition stratified CV benchmark
│   ├── e12_analysis.py              # Comprehensive multi-cohort contrast summary generator
│   ├── r1_timing.py                 # Exact Shapley scaling benchmarks
│   ├── r4_explain.py                # Fixed-bandwidth explanation quality runner
│   ├── r5.py                        # Anchor pruning fidelity and speedup runner
│   ├── r5b_sampling.py              # Permutation sampling scaling runner
│   └── wpbc_infold.py               # In-fold feature selection validation
│
├── hardware/                        # Real IBM Quantum hardware execution
│   ├── run_quantum_hw.py            # Hardware runner on ibm_fez (156Q Heron r2, sanitized credentials)
│   ├── analyze_results.py           # Readout error mitigation, Gram reconstruction, attribution
│   ├── analysis_plan.md             # Hardware execution protocol and job definitions
│   └── raw_data/
│       ├── hardware_raw_counts.json # Exact measured bitstring counts from ibm_fez (1024-4096 shots)
│       └── hardware_summary.json    # Hardware execution metadata, backend calibrations, job IDs
│
├── results/                         # All raw, intermediate, and aggregated numerical outputs
│   ├── e00/ to e11/                 # Experiment-specific output JSON files
│   ├── rev7dec/                     # Multi-cohort CV and sensitivity JSON outputs
│   ├── wpbc_baseline/               # WPBC baseline model outputs, OOF risks, and Shapley arrays
│   ├── dev_items/                   # Revision raw JSON outputs and intermediate tables
│   ├── summary_tables/              # Exported CSV tables (hyperparameters, C-index, pruning, sampling)
│   └── hardware_summary.json        # Compiled hardware evaluation metrics
│
└── figures/                         # High-resolution vector PDF and PNG figures
    ├── F1_km_tac_split.{pdf,png}
    ├── F2_tac_distribution.{pdf,png}
    ├── F3_mi_comparison.{pdf,png}
    ├── F4_circuit_diagram.{pdf,png}
    ├── F5_gram_heatmap.{pdf,png}
    ├── F6_cindex_comparison.{pdf,png}
    ├── F7_kta.{pdf,png}
    ├── F8_shap_validation.{pdf,png}
    ├── F9_shap_xgb_summary.{pdf,png}
    ├── F10_quantum_shap_patients.{pdf,png}
    ├── F12_bandwidth_tuned.{pdf,png}
    ├── F13_metabric.{pdf,png}
    ├── F14_noise.{pdf,png}
    ├── Fig1_circuits.pdf
    ├── Fig2_scaling.pdf
    ├── Fig3_equivalence.pdf
    ├── Fig4_concentration.pdf
    ├── Fig5_explanations.pdf
    ├── Fig6_shotnoise.pdf
    ├── Fig7_hardware.pdf
    ├── Fig8_km.pdf
    ├── FigS1_hwcost.png
    ├── FigS2_patients.png
    ├── figS3_cvmse_vs_bandwidth.png
    └── graphical_abstract.{pdf,png}
```

---

## Cohorts & Data Provenance

| Cohort | Sample Size ($N$) | Events ($E$) | Event Rate | Median Follow-Up (months) | Primary Feature Representation |
|---|---|---|---|---|---|
| **WPBC** | 194 | 46 | 23.7% | 58.0 | 3D TAC Composite ($\log(1+\text{tumor size})$, $\log(1+\text{nodes})$, worst morphology $z$) / 6D Top-MI |
| **GBSG2** | 686 | 299 | 43.6% | 54.0 | 3D Composite (T-stage, $\log(1+\text{nodes})$, histological grade $z$) / 8D Matched |
| **METABRIC** | 1,903 | 1,103 | 58.0% | 196.6 | 3D Composite (MKI67 proliferation, age, treatment burden composite) / 9D Matched |
| **Rotterdam** | 2,982 | 1,518 | 50.9% | 106.6 | 3D Composite (tumor size $z$, $\log(1+\text{nodes})$, histological grade $z$) / 9D Matched |
| **Total** | **5,765** | **2,966** | **51.4%** | — | — |

- **WPBC:** Derived from UCI Machine Learning Repository (ID 16; Street, Mangasarian & Wolberg, 1995). 4 cases with missing nodal counts removed ($N=194$).
- **GBSG2:** German Breast Cancer Study Group 2 trial dataset loaded directly via `scikit-survival`.
- **METABRIC:** Molecular Taxonomy of Breast Cancer International Consortium dataset processed via DeepSurv standard format ($N=1,903$).
- **Rotterdam:** Rotterdam Breast Cancer Study dataset ($N=2,982$). Endpoint: recurrence (1,518 events); patients who died without recurrence are censored at last follow-up ($N=1,464$ censored).

---

## Installation & Environment Setup

### 1. Prerequisites
- Python 3.11 or 3.12
- Linux, macOS (Apple Silicon / Intel), or Windows (WSL2 recommended)

### 2. Setup Virtual Environment
```bash
git clone https://github.com/bgupta55/quantum-kernel-survival-shapley.git
cd quantum-kernel-survival-shapley

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Reproduction Guide

### 1. Data Integrity Audit
Verify data integrity, sample sizes, and event distributions across all four cohorts:
```bash
python3 experiments/e00_audit.py
```
*Output: `results/e00/audit_summary.json`*

---

### 2. Multi-Cohort Benchmark & Equivalence Pipeline
Run the stratified 5-fold cross-validated benchmark (10 repetitions, WPBC 20 repetitions) comparing quantum kernels ($ZZ$-full, $ZZ$-linear, $Z$) against classical baselines (Cox-PH, RBF-KRR, Survival SVM, Random Survival Forest, Gradient Boosting Survival, XGBoost Survival):
```bash
python3 experiments/e01_equivalence.py
python3 experiments/e02_matched_features.py
python3 experiments/e08_kernel_geometry.py
```
*Outputs: `results/e01/`, `results/e02/`, `results/e08/`*

---

### 3. Attribution Scaling & Z-Recursion Timing
Validate the exact Shapley scaling and benchmark the $O(|B| \cdot d^2 \cdot n)$ dynamic programming $Z$-recursion:
```bash
python3 experiments/e03_attribution_scaling.py
python3 revision_experiments/P1D_zrec_timing.py
```
*Outputs: `results/e03/attribution_scaling_summary.json`, `results/dev_items/P1D_zrec_timing.json`*

---

### 4. Extended Revision Experiments

#### Extended Lower Bandwidth Sweep ($\beta \in [5\times 10^{-6}, 4]$)
```bash
python3 revision_experiments/P1A_run.py
python3 revision_experiments/P1A_analysis.py
```
*Outputs: `results/dev_items/P1A_extended_beta.csv`, `results/dev_items/P1A_summary.json`*

#### Polynomial Reference Kernels (Linear vs Quadratic vs Quantum)
```bash
python3 revision_experiments/P1B_run.py
python3 revision_experiments/P1B_analysis.py
```
*Outputs: `results/dev_items/P1B_poly.csv`, `results/dev_items/P1B_summary.json`*

#### Fully Tuned Explanation Quality
```bash
python3 revision_experiments/P2A_explain_tuned.py
python3 revision_experiments/P2A_analysis.py
```
*Outputs: `results/dev_items/P2A_expl_tuned.json`*

#### High-Dimensional Scaling ($d=11$ Sampling & $d=9$ METABRIC Pruning)
```bash
python3 revision_experiments/P2B_sampling_d11.py
python3 revision_experiments/P2B_pruning_metabric_d9.py
```
*Outputs: `results/dev_items/P2B_sampling_d11.json`, `results/dev_items/P2B_pruning_metabric_d9.json`*

#### Matched-Feature IPCW Censoring-Adjusted Kernel Ridge
```bash
python3 revision_experiments/P2D_matched_ipcw.py
python3 revision_experiments/P2D_analysis.py
```
*Outputs: `results/dev_items/P2D_matched_ipcw.json`*

---

### 5. Quantum Hardware Benchmark (IBM Quantum `ibm_fez`)

#### Inspect Existing Raw Hardware Measurement Counts
All raw hardware execution data from `ibm_fez` (156Q Heron r2) are stored in `hardware/raw_data/`:
```bash
python3 hardware/analyze_results.py
python3 revision_experiments/P2C_P1F2_hardware.py
```
*Outputs: `results/hardware_summary.json`, `results/dev_items/P2C_alpha_propagation.json`*

#### (Optional) Submitting New Hardware Jobs
To submit new circuits to IBM Quantum, set your environment variables:
```bash
export IBM_QUANTUM_TOKEN="your_ibm_cloud_api_key"
export IBM_QUANTUM_INSTANCE="your_ibm_cloud_crn"
export IBM_QUANTUM_BACKEND="ibm_fez"

python3 hardware/run_quantum_hw.py
```

---

### 6. Generating Publication Figures
Regenerate all 14 publication figures (vector PDF and high-DPI PNG format):
```bash
python3 make_figures.py
```
*Outputs: `figures/F1_km_tac_split.{pdf,png}` through `figures/graphical_abstract.{pdf,png}`*

---

## Claims-to-Artifacts Validation Map

| Claim / Manuscript Milestone | Numerical Result | Source Code Runner | Result Artifact |
|---|---|---|---|
| **TAC Log-Rank Separation** | $p = 9.0 \times 10^{-5}$ | `experiments/run_pipeline.py` | `results/wpbc_baseline/tac_km.json` |
| **Exact Shapley Efficiency Property** | Max deviation $\le 1.8 \times 10^{-15}$ | `experiments/run_stats_shap.py` | `results/wpbc_baseline/shap_summary.json` |
| **$Z$-Recursion Speedup ($d=13$)** | $0.0805\text{ s}$ per patient ($|B|=50$) | `revision_experiments/P1D_zrec_timing.py` | `results/dev_items/P1D_zrec_timing.json` |
| **Multi-Cohort Equivalence (Pooled)** | $\Delta C = +0.0002$ ($95\%\text{ CI } [-0.0030, +0.0034]$) | `revision_experiments/P1A_analysis.py` | `results/dev_items/P1A_summary.json` |
| **Matched-Feature Equivalence (Pooled)** | $\Delta C = +0.0024$ ($95\%\text{ CI } [-0.0031, +0.0079]$) | `revision_experiments/P1A_analysis.py` | `results/dev_items/P1A_summary.json` |
| **Lower Bandwidth Boundary Check** | $0\%$ lower edge selection across 8 analyses | `revision_experiments/P1A_run.py` | `results/dev_items/P1A_extended_beta.csv` |
| **Polynomial Kernel Equivalence** | $ZZ$-full vs Quadratic $\Delta C \le 0.0038$, TOST $p < 0.001$ | `revision_experiments/P1B_analysis.py` | `results/dev_items/P1B_summary.json` |
| **$d=11$ Permutation Scaling** | Permutation sampling 1.2–6.0x slower than exact | `revision_experiments/P2B_sampling_d11.py` | `results/dev_items/P2B_sampling_d11.json` |
| **$d=9$ METABRIC Anchor Pruning** | Median error $0.25\text{ SD}$, Top-1 agreement $76\%$ | `revision_experiments/P2B_pruning_metabric_d9.py` | `results/dev_items/P2B_pruning_metabric_d9.json` |
| **Matched IPCW Equivalence** | Pooled $\Delta C = +0.0031$ ($95\%\text{ CI } [-0.0023, +0.0085]$) | `revision_experiments/P2D_analysis.py` | `results/dev_items/P2D_matched_ipcw.json` |
| **Hardware Attenuation Slopes** | $Z: 1.000$, $ZZ\text{-linear}: 0.928$, $ZZ\text{-full}: 0.807$ | `hardware/analyze_results.py` | `results/hardware_summary.json` |
| **Hardware Alpha Propagation** | Attenuation accounts for $79.4\%$ of $ZZ$-full attribution error | `revision_experiments/P2C_P1F2_hardware.py` | `results/dev_items/P2C_alpha_propagation.json` |

---

## Hardware Protocols & Error Mitigation

All quantum hardware evaluations were performed on **`ibm_fez`**, an IBM Quantum Heron r2 processor featuring 156 superconducting transmon qubits with heavy-hex topology.

### Error Mitigation & Calibration Pipeline
1. **Physical Layout Mapping:** Qubits `[110, 109, 118]` for $d=3$ (contiguous chain on `ibm_fez` with low two-qubit gate error rates).
2. **Dynamical Decoupling (DD):** $XY4$ pulse sequences inserted during idle qubit periods to suppress low-frequency dephasing.
3. **Readout Error Mitigation:** Measured $2^d \times 2^d$ assignment confusion matrix inverted using Non-Negative Least Squares (NNLS) to ensure physical probability distributions.
4. **Shot Budget:** 1,024 shots per kernel entry (compute-uncompute circuits), and 4,096 shots for identity/normalization and readout calibration circuits.

---

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.
