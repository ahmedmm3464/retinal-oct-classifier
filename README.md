# Retinal OCT Disease Classification Using Deep Neural Networks

**Alamein International University — Faculty of Computer Science & Engineering**  
**Course:** Neural Networks (`AIE231`) | **Track:** Image Classification (Supervised Deep Learning, TensorFlow/Keras)

> **Clinical Disclaimer:** This repository is an academic course project and clinical triage research prototype. It is **not** a certified medical diagnostic tool and must never replace clinical examination by a qualified ophthalmologist.

---

## 1. Problem Statement & Clinical Motivation

Ophthalmologists and retinal screening centers review thousands of cross-sectional Optical Coherence Tomography (OCT) B-scans to identify sight-threatening macular pathologies. This project implements a leak-free, modular TensorFlow/Keras pipeline that classifies each raw retinal OCT scan into four mutually exclusive clinical triage classes—**Choroidal Neovascularization (`CNV`)**, **Diabetic Macular Edema (`DME`)**, **Drusen (`DRUSEN`)**, and **Normal (`NORMAL`)**—along with calibrated Softmax probabilities.

Because prediction errors carry highly asymmetric clinical costs—missing urgent `CNV` or `DME` (false negative → `NORMAL`) risks irreversible central vision loss, whereas flagging a `NORMAL` scan only triggers a specialist review—and because the cleaned dataset exhibits a **4.35× class imbalance** (`CNV` 41.0% vs. `DRUSEN` 10.2%), we optimize and select models strictly on **Validation Macro-F1** with **Per-Class Recall** as a clinical safety guardrail rather than raw accuracy.

---

## 2. Dataset & Leak-Free Data Engineering

- **Dataset:** Retinal OCT Images — Kermany et al. (2018), *Cell* 172(5):1122–1131 ([DOI: 10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010))
- **Public Sources:** [Kaggle Mirror (CC BY-NC-SA 4.0)](https://www.kaggle.com/datasets/paultimothymooney/kermany2018) | [Mendeley Original (CC BY 4.0)](https://data.mendeley.com/datasets/rscbjbr9sj/2)
- **Cleaning (`src/data.py`):** Audited all `84,484` raw scans (0 corrupted), removed `466` MD5-identical files with conflicting class labels and `7,341` exact duplicates, leaving **`76,677` clean OCT scans**.
- **Leak-Free Patient Split (`data/splits.csv`):** Rebuilt the tiny 32-image original validation folder into a **70% / 15% / 15% Stratified Group Split** (`53,673` train / `11,502` val / `11,502` test, `seed=42`) grouped by `patient_id` with automated zero-overlap assertions (`check_no_patient_overlap`). The held-out test set is reserved exclusively for final evaluation.

![Class Distribution and Patient-Level Stratified Splits](report/figures/fig1_class_distribution.png)

![Representative Retinal OCT B-Scans per Class](report/figures/fig2_oct_samples_grid.png)

---

## 3. Model Architectures & Verified Parameter Counts

Every model's layer-by-layer parameter count was computed by hand (`Conv2D = (F×F×C_in + 1)×filters`, `Dense = inputs×units + units`, `BatchNorm = 4×channels`) and programmatically verified to match `model.summary()` 100% via [`src/technical_depth.py`](src/technical_depth.py), alongside a manual `tf.GradientTape` training step proving monotonic loss reduction on a real 32-image OCT batch.

![Neural Architectures and Verified Hand Parameter Counts](report/figures/fig3_model_architectures.png)

---

## 4. Validation Results Summary

All tuning and model selection decisions were made strictly on the **11,502-image validation split** (logged in [`experiments/experiment_log.csv`](experiments/experiment_log.csv)):

| Stage | Model | Best Validated Config | Total Params | Trainable Params | Val Acc | Val Bal. Acc | **Val Macro-F1** | CNV Rec | DME Rec | DRUSEN Rec | NORMAL Rec |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1 | Majority Class (`majority`) | Constant `CNV` | 0 | 0 | 0.4100 | 0.2500 | **0.1454** | 1.000 | 0.000 | 0.000 | 0.000 |
| Baseline 2 | Logistic Regression (`64×64`) | `lr=1e-4, bs=32, Adam` | 49,156 | 49,156 | 0.5267 | 0.3994 | **0.3960** | 0.625 | 0.164 | 0.127 | 0.682 |
| Model B | Frozen `ResNet-50` + Head | `lr=1e-3, bs=8, Adam` | 24,113,284 | 525,572 | 0.8790 | 0.8305 | **0.8263** | 0.886 | 0.866 | 0.615 | 0.955 |
| Model C | Fine-Tuned `ResNet-50` (`conv5_block3`) | `unfreeze=10, lr=5e-5, Adam` | 24,113,284 | 4,991,236 | 0.8998 | 0.8532 | **0.8569** | 0.926 | 0.836 | 0.694 | 0.957 |
| **Model A** | **Custom `SimpleCNN` (Best Single)** | **`lr=1e-3, bs=16, Adam`** | **110,276** | **110,276** | **0.9349** | **0.9120** | **0.9125** | **0.943** | **0.918** | **0.821** | **0.967** |
| **Model A** | **Custom `SimpleCNN` (3-Seed Mean ± Std)** | **`seeds 42/43/44, class_weights`** | **110,276** | **110,276** | **0.9207 ± 0.007** | **0.9155 ± 0.005** | **0.8966 ± 0.009** | **0.920** | **0.936** | **0.878** | **0.928** |

> **Key Scientific Finding:** Unfreezing `conv5_block3` (Model C) lifts `ResNet-50` by **`+3.92` Macro-F1 points** over Frozen `ResNet-50` (`0.8569` vs `0.8177` in the controlled ablation, `Val Acc = 89.98%`). Yet the lightweight 3-block `SimpleCNN` (`110,276` parameters — **218× smaller** than ResNet-50) **still wins overall** (`0.8966 ± 0.0091` 3-seed Macro-F1, `0.9893 ± 0.0013` ROC-AUC, up to `0.9125` Macro-F1) with far stronger minority `DRUSEN` recall (`87.8%` vs `69.4%`).

![Model Progression Comparison](report/figures/fig8_model_comparison_bar.png)

![Controlled Single-Factor Ablation Studies](report/figures/fig9_ablation_studies.png)

![One-Factor-at-a-Time Hyperparameter Sweeps](report/figures/fig5_hyperparameter_sweeps.png)

---

## 5. Repository Structure

```text
retinal-oct-classifier/
├── README.md                                  # Project overview, results, setup & reproducibility commands
├── requirements.txt                           # Pinned package dependencies
├── configs/                                   # Modular YAML configs (data, models, 4 ablations, 3-seed final, test eval)
├── data/
│   ├── download_data.py                       # Kaggle dataset download helper
│   ├── splits.csv                             # Leak-free 70/15/15 patient-level split table (76,677 scans)
│   └── README.md                              # Dataset provenance, cleaning counts & split details
├── notebooks/
│   ├── 01_eda.ipynb                           # Official Problem Formulation & EDA notebook (executed)
│   ├── 02_results.ipynb                       # Official Results, Technical Depth & Error Analysis notebook (executed)
│   └── 03_colab_gpu_remaining_runs.ipynb      # One-click Colab T4 GPU runner for ablations, Model C, 3-seeds & test eval
├── src/
│   ├── data.py                                # Loading, MD5 cleaning, patient-level splitting, scaling, augmentation
│   ├── models.py                              # Baselines (Majority, Logistic, MLP) & Models A, B, C
│   ├── train.py                               # Config-driven training entry point
│   ├── technical_depth.py                     # Hand parameter count verifier, architecture diagrams & tf.GradientTape step
│   ├── evaluate.py                            # Confusion matrix, per-class metrics, OvR ROC-AUC & Top-20 error grids
│   └── predict.py                             # Single-image raw inference, latency benchmark & disk size reporting
├── experiments/
│   ├── runner.py                              # One-factor-at-a-time hyperparameter sweep runner
│   ├── ablation_and_final_runner.py           # Controlled ablations, Model C warm-start & 3-seed .keras checkpoint saver
│   ├── experiment_log.csv                     # Unified experiment tracking log
│   └── plots/                                 # Saved training/validation learning curves
├── models/                                    # Saved .keras checkpoints + .meta.json sidecar preprocessing metadata
├── app/app.py                                 # Interactive Streamlit live clinical triage demo
├── tests/                                     # 46 automated pytest unit tests (CI via .github/workflows/tests.yml)
└── report/
    ├── figures/                               # High-DPI publication figures (Fig. 1 – Fig. 8)
    ├── technical_depth/                       # Verified hand parameter tables & GradientTape logs
    ├── AIE231_Technical_Report.md             # Full 10-section IEEE-style technical report (Markdown)
    ├── AIE231_Technical_Report.tex            # Ready-to-compile IEEEtran two-column LaTeX source
    └── AIE231_Presentation_Slides.md          # 10-minute 6-speaker presentation plan & live demo script
```

---

## 6. Exact Setup, Training, Evaluation & Demo Commands

### A. Install Dependencies & Verify Environment
```bash
pip install -r requirements.txt
python -m pytest tests/ -q
```

### B. Download Dataset & Verify Splits (if `data/raw/OCT2017` is not present locally)
```bash
# Requires KAGGLE_API_TOKEN environment variable
python data/download_data.py --config configs/data.yaml
# Optional: rebuild data/splits.csv from raw files
python src/data.py --config configs/data.yaml
```

### C. Verify Section 3.4 Hand Parameter Counts & Manual `tf.GradientTape` Step
```bash
python -m src.technical_depth
```

### D. Run Hyperparameter Tuning Sweeps
```bash
python -m experiments.runner --model simple_cnn --study learning-rate --environment local
python -m experiments.runner --model simple_cnn --study batch-size --environment local
python -m experiments.runner --model simple_cnn --study optimizer --environment local
python -m experiments.runner --model simple_cnn --study architecture --environment colab --require-gpu
```

### E. Run All 4 Controlled Ablations, Model C (`conv5_block3`), and 3-Seed Final Checkpoints
```bash
# Resumable on Colab T4 GPU (saves .keras + .meta.json into models/)
python -m experiments.ablation_and_final_runner --suite all --environment colab --require-gpu --resume
```

### F. Single Command to Reproduce Final Model Training & Held-Out Test Evaluation
```bash
python -m experiments.ablation_and_final_runner --suite final-3seeds --environment local --resume && python -m src.evaluate --models-config configs/test_evaluation_models.yaml --data-config configs/data.yaml --output-dir report/evaluation
```

### G. Run Single-Image Inference, Latency Benchmark & Live Streamlit Demo
```bash
# CLI single-image inference + latency & disk size benchmark
python -m src.predict --model models/logistic_regression_baseline.keras --image data/raw/OCT2017/test/CNV/CNV-1016042-1.jpeg --benchmark

# Launch interactive Streamlit live demo
streamlit run app/app.py
Live Link : https://retinal-oct-classifier-tc7rtkpirghquswep9yw9d.streamlit.app
```

---

## 7. Team Contributions

| Role | Member | University ID | Owned Work Package & Core Files |
|---|---|---|---|
| 1. Tech Lead | Ahmed Mohammed Elgamasy | `24102447` | Problem formulation, repository architecture, YAML configs, training integration, final 3-seed selection |
| 2. Data Engineer | Mohamed Medhat | `24100630` | `src/data.py`, `data/download_data.py`, MD5 cleaning, leak-free patient splits, imbalance & augmentation ablations |
| 3. Baseline & Analysis | Rana Kamal Ahmed | `24100545` | `notebooks/01_eda.ipynb`, Majority & Logistic Regression/MLP baselines, Model A (`SimpleCNN`) benchmarking |
| 4. Model Architect | Salah Saber | `24100102` | `src/models.py`, Models B & C (`ResNet-50`), hand parameter verification, architecture diagrams, `tf.GradientTape` step |
| 5. Experimentation | Ahmed Elsayed | `24100483` | `experiments/runner.py`, CSV logging, learning-curve plots, systematic LR/batch-size/optimizer sweeps |
| 6. Evaluation & Deploy | Eslam Safwat | `24100503` | `src/evaluate.py`, `src/predict.py`, `app/app.py` Streamlit demo, confusion matrix, OvR ROC-AUC & ≥20-sample error analysis |
