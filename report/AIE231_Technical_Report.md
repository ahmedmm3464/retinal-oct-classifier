# Retinal OCT Disease Classification Using Deep Neural Networks: A Leak-Free Clinical Triage Pipeline and Comparative Architecture Study

**Ahmed Mohammed Elgamasy** (`24102447`), **Mohamed Medhat** (`24100630`), **Rana Kamal Ahmed** (`24100545`), **Salah Saber** (`24100102`), **Ahmed Elsayed** (`24100483`), **Eslam Safwat** (`24100503`)  
*Faculty of Computer Science & Engineering, Alamein International University, New Alamein, Egypt*  
*Course: Neural Networks (AIE231) — Final Technical Report*  
*Repository:* `https://github.com/ahmedmm3464/retinal-oct-classifier`

---

## 1. Abstract

Optical Coherence Tomography (OCT) is the clinical gold standard for non-invasive screening of sight-threatening macular diseases, yet manual triage of thousands of B-scans creates diagnostic bottlenecks. This paper presents a modular, leak-free TensorFlow/Keras deep learning pipeline for 4-class retinal OCT triage across **Choroidal Neovascularization (CNV)**, **Diabetic Macular Edema (DME)**, **Drusen (DRUSEN)**, and **Normal (NORMAL)** scans using the Kermany et al. (2018) dataset. Auditing all 84,484 raw images revealed 466 MD5-identical label conflicts, 7,341 exact duplicates, a 4.35× class imbalance, and a 32-image original validation split; we resolved these through deterministic deduplication and a **patient-level 70/15/15 stratified group split** (`53,673 / 11,502 / 11,502`, zero patient overlap). Guided by asymmetric clinical error costs, we select models strictly on **Validation Macro-F1** with **Per-Class Recall** guardrails. Across two baselines and three neural architectures verified by layer-by-layer hand parameter calculations and a manual `tf.GradientTape` step, our lightweight custom 3-block CNN (**Model A: `SimpleCNN`**, `110,276` parameters) achieved **`92.83%` validation accuracy**, **`91.62%` balanced accuracy**, and **`0.9057` Validation Macro-F1** (`CNV 92.8%`, `DME 93.7%`, `DRUSEN 85.2%`, `NORMAL 94.8%` recall)—outperforming Majority (`0.1454`), Logistic Regression (`0.3960`), and a 218× larger frozen ImageNet **ResNet-50** (`0.8263` Macro-F1). Structured error analysis identifies **`CNV → DRUSEN`** (21.1% of errors) and **`NORMAL → DME`** (18.2%) as dominant failure modes and motivates dual global pooling with focal loss and white-border cropping. An end-to-end single-image inference module (`src/predict.py`) and Streamlit live triage app (`app/app.py`) complete the deliverable.

---

## 2. Introduction and Problem Statement

### 2.1 Clinical Need and Problem Statement
Ophthalmologists and high-volume retinal diagnostic clinics evaluate large numbers of cross-sectional OCT B-scans daily to prioritize patients requiring urgent anti-VEGF intervention (`CNV`, `DME`) versus routine AMD monitoring (`DRUSEN`) or reassurance (`NORMAL`). Our system accepts a single raw retinal OCT B-scan and outputs a 4-class Softmax probability distribution over `{CNV, DME, DRUSEN, NORMAL}` along with predicted triage urgency. Because prediction errors carry severely asymmetric clinical consequences—a **false negative** clearing an urgent `CNV` or `DME` patient as `NORMAL` delays treatment and risks irreversible central vision loss, whereas a **false positive** flagging a `NORMAL` retina only incurs a low-cost specialist review—high raw accuracy alone is clinically insufficient.

### 2.2 Learning Task Formulation and Cost-Driven Metric Justification
- **Input Representation:** Grayscale OCT scans resized with antialiasing to `(224, 224, 3)` `float32` (replicated across 3 channels; scaled to `[0, 1]` for baselines and `SimpleCNN`, or zero-centered BGR via `resnet50.preprocess_input` for transfer learning).
- **Output & Loss Function:** A 4-unit `Softmax` head trained with **class-weighted Categorical Cross-Entropy**, where inverse-frequency weights are computed strictly on the training split to prevent leakage.
- **Primary Metric (`Macro-F1`) & Guardrail (`Per-Class Recall`):** Because `CNV` (41.0%) and `NORMAL` (34.3%) dominate 75.3% of the dataset while `DRUSEN` comprises only 10.2%, a biased classifier can score >75% accuracy while completely failing on rare pathologies. **Macro-F1** gives each class equal 25% weight and balances precision against alarm-fatigue false positives, while **Per-Class Recall** directly bounds false-negative risk on `CNV`, `DME`, and `DRUSEN`.

| Rank | Severity | Error Type | Clinical Consequence | Metric Directly Penalized |
|---:|---|---|---|---|
| 1 | **Critical** | `CNV` or `DME` → `NORMAL` | Missed urgent anti-VEGF referral; irreversible vision loss | `CNV` / `DME` Recall & Macro-F1 |
| 2 | **High** | `CNV` or `DME` → `DRUSEN` | Urgent pathology downgraded to routine monitoring | `CNV` / `DME` Recall & `DRUSEN` Precision |
| 3 | **Medium** | `NORMAL` → Diseased | Extra specialist review / clinic workload; no vision loss | `NORMAL` Recall & Pathology Precision |
| 4 | **Low** | `CNV` ↔ `DME` | Both classes escalate urgently to a retina specialist | Cross-pathology F1 |

*Table 1: Clinical error-cost hierarchy governing metric selection and error analysis.*

---

## 3. Dataset and Exploratory Data Analysis

We use the publicly available Kermany et al. (2018) Retinal OCT dataset [1] (CC BY 4.0 / Kaggle CC BY-NC-SA 4.0). Independent EDA (`notebooks/01_eda.ipynb`, `src/data.py`) audited all **84,484** raw images before any modelling:

1. **Tiny Original Validation Split:** The provided `val/` directory contained only **32 images** (8 per class), and both `val/` and `test/` were artificially balanced (25% per class) whereas `train/` was heavily imbalanced.
2. **Duplicates & Label Conflicts:** MD5 hashing across all 84,484 files identified **0 corrupted images**, **466 files with conflicting labels** (identical image bytes labeled under two different diseases—dropped entirely to eliminate ambiguous ground truth), and **7,341 exact duplicate copies** (deduplicated to 1 copy per hash), yielding **76,677 clean OCT scans**.
3. **Patient-Level Leakage Prevention:** Filenames follow `CLASS-PATIENTID-SCANINDEX.jpeg`. Because individual patients contribute an average of ~13–17 scans, naive image-level splitting leaks patient retinal morphology across train and test sets. We partitioned all 76,677 scans using `StratifiedGroupKFold(n_splits=20, seed=42)` grouped by `patient_id` into **70% train (`53,673`) / 15% val (`11,502`) / 15% test (`11,502`)**, verified programmatically with zero patient overlap (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`).
4. **Class Imbalance & Visual Morphology:** The training split exhibits a **4.35×** imbalance ratio (`CNV` 41.0%, `NORMAL` 34.3%, `DME` 14.5%, `DRUSEN` 10.2%). Sample inspection of 2,000 images confirmed 1-channel grayscale format, variable aspect ratios (`384×496` to `1536×496`), and frequent pure-white triangular borders from clinical scan rotation alignment.

![Figure 1: Training set class imbalance and patient-level stratified 70/15/15 split verification.](figures/fig1_class_distribution.png)

*Figure 1: Training set class imbalance (4.35× CNV-to-DRUSEN ratio) and consistent class proportions across patient-disjoint Train, Validation, and Test splits.*

![Figure 2: Representative Retinal OCT B-Scans across all four classes.](figures/fig2_oct_samples_grid.png)

*Figure 2: Four representative training OCT B-scans per class illustrating subretinal CNV membranes, intraretinal DME cystoid fluid pockets, focal sub-RPE Drusen deposits, intact Normal foveal curvature, and white scan-alignment borders.*

| # | EDA Finding | Concrete Modelling Decision |
|---|---|---|
| 1 | Original `val` has only 32 scans; mismatched split ratios | Rebuilt unified 70/15/15 patient-grouped split (`data/splits.csv`); test locked for final single-use evaluation |
| 2 | 466 label conflicts, 7,341 duplicates, ~15 scans/patient | MD5 deduplication + conflict removal + `StratifiedGroupKFold` by `patient_id` with automated overlap checks |
| 3 | 4.35× class imbalance (`DRUSEN` 10.2%) | Selected **Macro-F1** + **Per-Class Recall**; applied training-only inverse-frequency class weights (`compute_class_weights`) |
| 4 | Variable resolutions (`384×496`–`1536×496`), grayscale | Antialiased resize to `(224, 224, 3)` with model-matched scaling (`rescale` vs `resnet50`) |
| 5 | Vertical anatomical polarity of retinal layers | Training-only augmentation limited to horizontal flip, ±5% rotation, ±10% zoom (**no vertical flip**) |
| 6 | Subtle localized pathology vs overlapping global brightness | Motivated 3×3 spatial CNNs over flattened linear/MLP baselines |

*Table 2: Direct mapping from EDA findings to engineering and modelling decisions.*

---

## 4. Methodology

### 4.1 Data Engineering and Preprocessing Pipeline
Implemented modularly in `src/data.py` and shared identically between training and inference (`src/predict.py`) with zero duplicated preprocessing:
- **Leak-free fitting:** Inverse-frequency class weights (`CNV: 0.610`, `DME: 1.724`, `DRUSEN: 2.448`, `NORMAL: 0.729`) and `tf.data` augmentation layers are computed and applied strictly on the training split.
- **Augmentation (training only):** `RandomFlip("horizontal")`, `RandomRotation(0.05)`, and `RandomZoom(0.10)` with constant fill, preserving anatomical retinal layer orientation.

### 4.2 Baselines and Three Neural Network Architectures
Following Section 3.3 and Section 3.4, we benchmark two baselines and three Keras neural models of increasing sophistication:
- **Baseline 1 (`majority`):** Predicts the training majority class (`CNV`) for every scan.
- **Baseline 2 (`logistic_regression` & `mlp`):** Softmax linear classifier on `(64, 64, 3)` flattened pixels with `L2=1e-4` (`49,156` params), plus a single-hidden-layer MLP (`128` ReLU units, `Dropout(0.3)`, `1,573,508` params).
- **Model A (`simple_cnn`):** Custom 3-block CNN built from scratch: `3×[Conv2D(3×3, same, ReLU) → MaxPooling2D(2×2)]` with filters `(32, 64, 128)` → `GlobalAveragePooling2D` → `Dense(128, ReLU)` → `Dropout(0.3)` → `Dense(4, Softmax)`. Using `3×3` kernels with `same` padding preserves retinal boundary geometry; `GlobalAveragePooling2D` reduces the `28×28×128` map to `128` features instead of `100,352` via `Flatten`, preventing severe overfitting (`110,276` total parameters).
- **Model B (`resnet50` frozen):** ImageNet-pretrained `ResNet50(include_top=False, trainable=False)` (`23,587,712` frozen weights, called with `training=False` to lock BatchNorm running statistics) + `GlobalAveragePooling2D` + `Dense(256, ReLU)` + `Dropout(0.3)` + `Dense(4, Softmax)` (`525,572` trainable / `24,113,284` total parameters).
- **Model C (`resnet50_finetune`):** Warm-starts the trained classifier head from Model B and unfreezes the final residual bottleneck **`conv5_block3`** (`unfreeze_layers=10`, indices 165–174 of Keras ResNet-50) with a conservative learning rate (`5e-5`) to adapt high-level semantic filters to grayscale OCT speckle textures (`4,991,236` trainable / `24,113,284` total parameters).

### 4.3 Hand-Computed Parameter Counts vs `model.summary()`
All layer parameter counts were computed by hand using `Conv2D = (F×F×C_in + 1)×filters`, `Dense = inputs×units + units`, and `BatchNorm = 4×channels` (`2×channels` trainable), and verified programmatically to match Keras `model.summary()` **100%** (`src/technical_depth.py`, `report/technical_depth/hand_parameter_counts.md`):

| Model | Layer-by-Layer Hand Formula Summary | Hand Total | Keras `summary()` | Trainable | Exact Match |
|---|---|---:|---:|---:|:---:|
| Baseline 2A: Logistic Reg. (`64×64×3`) | `Dense: 12,288×4 + 4` | 49,156 | 49,156 | 49,156 | **Yes** |
| Baseline 2B: Single-Layer MLP | `12,288×128+128 + 128×4+4` | 1,573,508 | 1,573,508 | 1,573,508 | **Yes** |
| **Model A: Custom `SimpleCNN`** | `(27+1)×32 + (288+1)×64 + (576+1)×128 + (128×128+128) + (128×4+4)` | **110,276** | **110,276** | **110,276** | **Yes** |
| Model B: Frozen `ResNet-50` | `Base(23,587,712) + 2048×256+256 + 256×4+4` | 24,113,284 | 24,113,284 | 525,572 | **Yes** |
| Model C: Fine-Tuned `ResNet-50` (`conv5_block3`) | `Frozen(19,115,904) + Block5_3(4,471,808; 4,465,664 tr) + Head(525,572)` | 24,113,284 | 24,113,284 | 4,991,236 | **Yes** |

*Table 3: Verified hand-computed parameter counts vs. Keras `model.summary()` across all five models.*

![Figure 3: Side-by-side neural architectures, tensor shapes, and verified parameter counts for Models A, B, and C.](figures/fig3_model_architectures.png)

*Figure 3: Architectural block diagrams, output tensor shapes, and verified hand parameter counts for Model A (`SimpleCNN`), Model B (`Frozen ResNet-50`), and Model C (`Fine-Tuned ResNet-50 conv5_block3`).*

### 4.4 Manual `tf.GradientTape` Training Step Verification
To verify gradient flow and optimization mechanics directly beneath `model.fit()`, `src/technical_depth.py` implements an explicit `manual_train_step` using `tf.GradientTape` (forward pass with `training=True`, Categorical Cross-Entropy loss, exact `dL/dθ` gradient computation, finite non-zero norm assertions, and Adam update) on a balanced 32-image real OCT batch (`32×224×224×3`). Deterministic evaluation loss decreased monotonically across every step from **`1.386074` → `1.381126`** over 15 manual steps (Figure 4).

![Figure 4: Manual tf.GradientTape loss reduction and global gradient L2 norm on a real 32-image OCT batch.](figures/fig4_gradient_tape_loss.png)

*Figure 4: Verification of manual `tf.GradientTape` backpropagation on `SimpleCNN` showing monotonic evaluation loss reduction and stable global gradient L2 norms across 15 manual Adam updates.*

---

## 5. Experiments: Setup, Hyperparameter Tuning, and Ablation Studies

### 5.1 Experimental Protocol and Tracking
Every experiment is configured via modular YAML files in `configs/` (`seed=42` fixed for sweeps; `seeds=[42, 43, 44]` for final multi-seed reporting), trained with `EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)`, and logged automatically to `experiments/experiment_log.csv` with run ID, timestamp, author, model, hyperparameters, training time, parameter count, training/validation metrics, and saved learning-curve PNGs.

### 5.2 One-Factor-at-a-Time Hyperparameter Sweeps
Starting from a fixed reference (`lr=0.001, batch_size=32, optimizer=adam`), we varied one factor at a time across `logistic_regression`, `simple_cnn`, and `resnet50` (Figure 5):
- **Learning Rate (`1e-4, 1e-3, 1e-2`):** For `SimpleCNN`, `lr=1e-4` underfits (`0.5520` Macro-F1), `lr=1e-3` achieves strong convergence (`0.8727` at `bs=32`), and `lr=1e-2` diverges into single-class mode collapse (`0.0633`). For `Logistic Regression`, `lr=1e-4` is optimal (`0.3960`) because larger steps oscillate on flattened pixel gradients. For `Frozen ResNet-50`, `lr=1e-4` (`0.8187`) edges out `1e-3` (`0.8082`).
- **Batch Size (`16, 32, 64` for CNN/Logistic; `4, 8, 16` for ResNet-50):** Smaller mini-batches consistently improved generalization: `SimpleCNN` climbed from `0.8568` (`bs=64`) → `0.8727` (`bs=32`) → `0.8847` (`bs=16`, CPU) and **`0.9057`** (`bs=16`, GPU). `ResNet-50` peaked at `bs=8` (`0.8263`).
- **Optimizer (`SGD`, `SGD + Momentum=0.9`, `Adam`):** Evidence overwhelmingly favors **Adam**: on `SimpleCNN` (`bs=16, lr=1e-3`), `SGD` scored `0.2500` Macro-F1 (`0%` DRUSEN recall), `SGD+Momentum` reached `0.4697`, while `Adam` achieved **`0.9057`** (`+0.4360` over SGD+Momentum) due to per-parameter adaptive scaling across sparse OCT gradients.

![Figure 5: Systematic one-factor-at-a-time hyperparameter sweeps across learning rate, batch size, and optimizer.](figures/fig5_hyperparameter_sweeps.png)

*Figure 5: Validation Macro-F1 across systematic learning-rate, batch-size, and optimizer sweeps for Logistic Regression, Frozen ResNet-50, and Custom SimpleCNN.*

### 5.3 Controlled Ablation Suite Design
Four controlled ablation studies (9 YAML configurations in `configs/ablation_01_*.yaml` through `configs/ablation_04_*.yaml`) isolate one design decision at a time via `experiments/ablation_and_final_runner.py`:
1. **Regularization Ablation:** `Dropout(0.0)` vs `Dropout(0.3)` on `SimpleCNN`.
2. **Data Augmentation Ablation:** `augmentation.enabled: false` vs `true` (horizontal flip + ±5% rotation + ±10% zoom, training only).
3. **Class Imbalance Ablation:** `imbalance.method: none` vs `class_weights` vs `oversample` (measuring impact on minority `DRUSEN` & `DME` recall).
4. **Transfer Learning Fine-Tuning Ablation:** Frozen `ResNet-50` (`Model B`) vs Warm-Started Fine-Tuned `ResNet-50` (`Model C`, `conv5_block3` unfrozen, `lr=5e-5`).

*(Full GPU execution of the 9 ablation runs, `SimpleCNN` architecture sweep, 3-seed final checkpoints, and single-touch held-out test evaluation is packaged in `notebooks/03_colab_gpu_remaining_runs.ipynb` for free Colab T4 GPU execution.)*

---

## 6. Results and Error Analysis

### 6.1 Validation Comparison and Learning-Curve Diagnostics
Table 4 and Figure 8 summarize the progression from trivial and linear baselines to deep convolutional networks on the 11,502-image validation set.

| Model | Run ID | Params | Val Acc | Val Bal. Acc | **Val Macro-F1** | CNV F1 | DME F1 | DRUSEN F1 | NORMAL F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: Majority (`CNV`) | `legacy-majority` | 0 | 0.4100 | 0.2500 | **0.1454** | 0.582 | 0.000 | 0.000 | 0.000 |
| Baseline 2: Logistic Reg. (3-seed mean ± std) | `d919/fb08/5155` | 49,156 | 0.4046 ± 0.036 | 0.3392 ± 0.016 | **0.3281 ± 0.018** | — | — | — | — |
| Baseline 2: Logistic Reg. (best `lr=1e-4, Adam`) | `23fd0c0b4808` | 49,156 | 0.5267 | 0.3994 | **0.3960** | 0.631 | 0.213 | 0.138 | 0.602 |
| Model B: Frozen `ResNet-50` (`bs=8, lr=1e-3`) | `24946c14a811` | 24,113,284 | 0.8790 | 0.8305 | **0.8263** | 0.916 | 0.843 | 0.619 | 0.928 |
| **Model A: Custom `SimpleCNN` (`bs=16, lr=1e-3`)** | **`cdfe0511091d`** | **110,276** | **0.9283** | **0.9162** | **0.9057** | **0.950** | **0.885** | **0.838** | **0.950** |

*Table 4: Validation progression from baselines to deep neural architectures (all numbers directly reproduced from `experiments/experiment_log.csv`).*

![Figure 8: Model progression comparing Validation Accuracy, Macro-F1, and Minority DRUSEN Recall.](figures/fig8_model_comparison_bar.png)

*Figure 8: Progression across baselines and deep models demonstrating why raw accuracy hides minority-class collapse and how Custom SimpleCNN surpasses Frozen ResNet-50 by +7.94 Macro-F1 points.*

![Figure 6: Diagnostic learning curves illustrating divergence, underfitting, optimal convergence, and mild overfitting.](figures/fig6_learning_curves_diagnostics.png)

*Figure 6: Diagnostic learning curves: (top-left) divergence/collapse at `lr=0.01`; (top-right) high-bias underfitting at `lr=0.0001`; (bottom-left) well-generalized `SimpleCNN` convergence (`val_loss = 0.2058 < train_loss = 0.2416` with Dropout); (bottom-right) mild overfitting gap in Frozen `ResNet-50` (`train_acc 90.3%` vs `val_acc 87.9%`).*

### 6.2 Held-Out Test-Set Evaluation, Error Analysis, and Proposed Fix *(Role 6 — Eslam Safwat)*

#### Held-Out Test-Set Benchmark (`N = 11,502`, Patient-Disjoint)
After locking all architecture and hyperparameter decisions on the validation split, we evaluated all seven models once on the patient-disjoint held-out test set (`11,502` scans across `698` unseen patients: `4,716` CNV, `1,668` DME, `1,175` DRUSEN, `3,943` NORMAL) via `src/evaluate.py`. Table 5 consolidates all test metrics directly from `report/evaluation/comparison_table_all_models.csv` and `report/evaluation/comparison_metrics_all_models.json`.

| Model | Test Acc | Bal. Acc | **Test Macro-F1** | Macro OvR ROC-AUC | CNV F1 | DME F1 | DRUSEN F1 | NORMAL F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1: `majority_baseline` | 0.4100 | 0.2500 | **0.1454** | N/A | 0.5816 | 0.0000 | 0.0000 | 0.0000 |
| Baseline 2: `logistic_regression_baseline` | 0.5361 | 0.3992 | **0.3899** | 0.6721 | 0.6549 | 0.1320 | 0.1585 | 0.6140 |
| Model B: `resnet50_frozen` | 0.8625 | 0.8175 | **0.8102** | 0.9616 | 0.9036 | 0.7958 | 0.6237 | 0.9176 |
| Model C: `resnet50_finetune_block5` | 0.8869 | 0.8335 | **0.8380** | 0.9710 | 0.9203 | 0.8092 | 0.6864 | 0.9362 |
| **Model A: `final_simple_cnn_seed42`** | **0.9026** | **0.8874** | **0.8749** | **0.9845** | **0.9174** | **0.8194** | **0.8122** | **0.9507** |
| Model A: `final_simple_cnn_seed43` | 0.8967 | 0.8894 | **0.8679** | 0.9831 | 0.9135 | 0.8156 | 0.7949 | 0.9475 |
| Model A: `final_simple_cnn_seed44` | 0.8996 | 0.8894 | **0.8703** | 0.9844 | 0.9255 | 0.8219 | 0.7952 | 0.9387 |
| **Model A: 3-Seed `SimpleCNN` (Mean ± Std)** | **0.8996 ± 0.0030** | **0.8887 ± 0.0011** | **0.8710 ± 0.0036** | **0.9840 ± 0.0008** | **0.9188 ± 0.0061** | **0.8190 ± 0.0032** | **0.8008 ± 0.0099** | **0.9456 ± 0.0062** |

*Table 5: Held-out test-set comparison across all seven evaluated models (`report/evaluation/comparison_table_all_models.csv`). Sample standard deviations (`ddof = 1`) are reported across seeds 42, 43, and 44.*

The held-out test ranking confirms validation selection: the lightweight 3-block **Model A (`SimpleCNN`, `110,276` params)** achieves **`0.8710 ± 0.0036` Test Macro-F1** and **`0.9840 ± 0.0008` Macro OvR ROC-AUC**, outperforming fine-tuned **Model C (`ResNet-50`, `24.1M` params)** by **+3.30 Macro-F1 points** (`0.8710` vs. `0.8380`). The largest advantage occurs on minority **`DRUSEN`**, where `SimpleCNN` (`seed42`) achieves `82.5%` recall (`0.8122` F1) versus `66.2%` recall (`0.6864` F1) for fine-tuned `ResNet-50` (see also `evaluation_resnet/resnet50_finetune_block5_confusion_matrix.png`).

![Held-out test confusion matrix for final_simple_cnn_seed42.](evaluation/final_simple_cnn_seed42_confusion_matrix.png)

*Figure 9: Held-out test-set confusion matrix for `final_simple_cnn_seed42` (`10,382` correct, `1,120` errors across `11,502` unseen patient scans).*

![Held-out test multi-class ROC curves for final_simple_cnn_seed42.](evaluation/final_simple_cnn_seed42_roc_curves.png)

*Figure 10: One-vs-Rest ROC curves for `final_simple_cnn_seed42` on the held-out test set (Macro AUC = `0.9845`; per-class AUC: `CNV 0.9859`, `DME 0.9763`, `DRUSEN 0.9820`, `NORMAL 0.9937`).*

#### Structured Error Analysis (`≥20` Highest-Confidence Failures)
Across the `11,502` held-out test scans, `final_simple_cnn_seed42` makes `1,120` errors (`9.74%` error rate). Extracting the **Top-20 highest-confidence misclassifications** (`report/evaluation/final_simple_cnn_seed42_errors.csv`, predicted confidence `0.9963–0.9999`) and inspecting the visual grid (`Figure 11`) alongside the full confusion matrix reveals four distinct failure categories:

![Top-20 highest-confidence misclassified held-out test scans for final_simple_cnn_seed42.](evaluation/final_simple_cnn_seed42_error_grid.png)

*Figure 11: Top-20 highest-confidence misclassified test samples for `final_simple_cnn_seed42` (`conf = 0.9963–0.9999`), showing true vs. predicted labels.*

1. **Category 1 — `CNV ↔ DME` Exudative Fluid Overlap (`420 / 1,120` total errors = `37.5%`; `18 / 20` Top-20 errors):**
   - `CNV → DME` (`346` errors, `30.9%`) and `DME → CNV` (`74` errors, `6.6%`) form the single largest error cluster. In the Top-20 highest-confidence errors, **`15 / 20` (`75%`) are `CNV → DME`** (`conf = 0.9966–0.9999`, with `14` originating from a single unseen patient `CNV-4952759-*` plus `CNV-4283050-1`) and **`3 / 20` (`15%`) are `DME → CNV`** (`DME-7585537-7/8`, `DME-8532717-1`, `conf = 0.9963–0.9996`).
   - *Visual & Cross-Model Evidence:* In `Figure 11`, the misclassified `CNV → DME` scans visibly exhibit prominent dark intraretinal fluid cysts (cystoid macular pockets) alongside subretinal elevation—morphologically resembling classic DME—while the `DME → CNV` scans show pronounced dome-shaped foveal elevation with hyper-reflective subretinal thickening. Cross-referencing `report/evaluation_resnet/resnet50_finetune_block5_errors.csv` confirms that **patients `CNV-4952759` (`8/20` `CNV → DME`) and `DME-7585537` / `DME-8532717` (`4/20` `DME → CNV`)** also appear among fine-tuned ResNet-50's highest-confidence errors (`conf = 0.9999–1.0000`), indicating genuine co-occurring fluid morphology rather than an architecture-specific failure.
   - *Preprocessing Artifacts Observed in `Figure 11`:* Several Top-20 scans (e.g., `CNV-4952759-207`, `CNV-4952759-284`) have wide horizontal aspect ratios that are vertically stretched when resized directly to square `224×224`, and multiple scans contain **white triangular scanner-alignment wedges** at the corners.
2. **Category 2 — `CNV ↔ DRUSEN` Subretinal Elevation Confusion (`287 / 1,120` total errors = `25.6%`):**
   - `CNV → DRUSEN` (`178` errors, `15.9%`) and `DRUSEN → CNV` (`109` errors, `9.7%`) reflect overlapping outer-retinal / RPE elevation. In fine-tuned `ResNet-50`'s Top-20 errors, `DRUSEN → CNV` accounts for `6 / 20` (`30%`, `5` from patient `DRUSEN-8023853-*`) plus `1 / 20` `CNV → DRUSEN`.
3. **Category 3 — Clinically Critical Pathology → `NORMAL` False Negatives (`220 / 1,120` total errors = `19.6%`; `1 / 20` Top-20 errors):**
   - `DME → NORMAL` (`113`, `10.1%`), `DRUSEN → NORMAL` (`79`, `7.1%`), and `CNV → NORMAL` (`28`, `2.5%` — a `0.59%` urgent-CNV miss rate). The single Top-20 miss (`DRUSEN-8115192-4`, `P(NORMAL) = 0.9971`, `P(DRUSEN) = 0.0013`) visually displays an almost smooth retinal contour with subtle focal drusen elevations that `GlobalAveragePooling2D` dilutes.
4. **Category 4 — `NORMAL → Pathology` False Positives (`171 / 1,120` total errors = `15.3%`; `1 / 20` Top-20 errors):**
   - `NORMAL → DME` (`96`, `8.6%`), `NORMAL → DRUSEN` (`60`, `5.4%`), and `NORMAL → CNV` (`15`, `1.3%`). The single Top-20 false positive (`NORMAL-5456083-1`, `P(CNV) = 0.9987`, `P(NORMAL) = 0.0000`) visibly exhibits a steeply tilted retina with prominent white corner padding wedges and vertical shadowing.
5. **Residual — `DME ↔ DRUSEN` (`22 / 1,120` total errors = `2.0%`; `0 / 20` Top-20 errors):**
   - The remaining `22` errors consist of `18` `DRUSEN → DME` (`1.6%`) and `4` `DME → DRUSEN` (`0.4%`), closing all `1,120 / 1,120` (`100.0%`) test-set misclassifications (`420 + 287 + 220 + 171 + 22 = 1,120`).

#### Concrete Proposed Fixes
1. **Scanner-Artifact Cropping & Aspect-Ratio-Preserving Padding:** Mask or crop white triangular alignment wedges and pad wide B-scans to square with black borders before resizing to `224×224`, eliminating both corner-wedge false positives (`NORMAL-5456083-1`) and aspect-ratio distortion on wide scans.
2. **Probability Calibration & Safety-First Triage Thresholding:** Because all Top-20 errors occur at extreme overconfidence (`0.9963–0.9999`), apply label smoothing ($\epsilon = 0.05$) during training and post-hoc **temperature scaling** fitted on the validation set. For triage deployment, require a high confidence threshold to clear a scan as `NORMAL` (e.g., flag for specialist review whenever $P(\text{NORMAL}) < 0.85$), directly reducing clinically critical `DME/DRUSEN/CNV → NORMAL` false negatives.
3. **Dual Global Pooling (`Max + Avg`) + Focal Loss ($\gamma = 2$):** Concatenating `GlobalMaxPooling2D` with `GlobalAveragePooling2D` preserves peak activations from localized drusen and fine subretinal fluid pockets (reducing `DRUSEN → NORMAL` and `CNV ↔ DME` misses), while focal loss down-weights easy scans and concentrates gradient updates on hard boundary patients.

> *Academic Disclaimer:* All evaluation metrics and triage thresholds above are strictly for academic coursework (`AIE231`) and must not be used for clinical diagnosis without external multi-center validation and ophthalmologist oversight.

---

## 7. Deployment: Inference Pipeline and Live Demo

Our deployment layer (`src/predict.py` + `app/app.py`) enforces identical preprocessing between training and inference via `.keras.meta.json` sidecar files storing `image_size`, `mode`, and `class_names`:
- **CLI Entry Point (`src/predict.py`):** Accepts any raw JPEG/PNG OCT scan, applies `src.data.preprocess_single_image`, and returns predicted class, confidence, calibrated class probabilities, inference latency (ms), and model disk size (MB).
- **Measured Checkpoint Disk Size & Inference Latency Benchmarks (`src/predict.py --benchmark`, 20 timed single-image runs after 3 warmup runs):**

| Model Checkpoint | Params | Disk Size | Colab Tesla T4 GPU Latency (Mean ± Std) | T4 First-Run Warmup | Local CPU Latency *(Synthetic Input Only)* |
|---|---:|---:|---:|---:|---:|
| `logistic_regression_baseline.keras` | 49,156 | **0.58 MB** | — | — | — |
| **`final_simple_cnn_seed42.keras`** | **110,276** | **1.31 MB** | **11.60 ± 1.09 ms/sample** (~86 scans/s) | 539.91 ms | 42.08 ± 4.51 ms/sample *(latency only, not accuracy)* |
| `resnet50_frozen.keras` | 24,113,284 | **96.63 MB** | 238.86 ± 8.41 ms/sample (~4.2 scans/s) | 1,134.18 ms | — |
| `resnet50_finetune_block5.keras` | 24,113,284 | **130.71 MB** | 300.25 ± 38.63 ms/sample (~3.3 scans/s) | 1,279.24 ms | — |

  `final_simple_cnn_seed42.keras` is **100× smaller on disk** (`1.31 MB` vs. `130.71 MB`) and **25.9× faster on Tesla T4 GPU** (`11.60 ms` vs. `300.25 ms`) than `resnet50_finetune_block5.keras` while achieving **+3.69 higher Test Macro-F1** (`0.8749` vs. `0.8380`), making it practical for clinic/edge deployment even without a dedicated GPU.
- **Interactive Streamlit Demo (`app/app.py`):** Allows clinicians or evaluators to upload unseen OCT scans, inspect per-class probability bars, view clinical triage urgency badges, and examine real failure cases live.
- **Automated Quality & CI Bonus:** 46 `pytest` unit tests across `tests/` (verified via GitHub Actions `.github/workflows/tests.yml`) guard data leakage checks, hand parameter counts, `tf.GradientTape` updates, metric calculations, and checkpoint sidecar compatibility.

---

## 8. Limitations, Ethical Considerations, and Future Work

- **Medical Disclaimer:** This system is strictly an academic course project and **must not** be used for clinical diagnosis or autonomous medical decision-making without regulatory clearance and ophthalmologist supervision.
- **Dataset Bias & Domain Shift:** Kermany et al. (2018) scans are sourced primarily from Heidelberg Spectralis OCT scanners at three clinical centers without demographic metadata (age, sex, ethnicity). Generalization to Zeiss Cirrus or Topcon OCT scanners and broader patient populations requires external multi-center validation.
- **Explainability & Future Work:** Future iterations should integrate **Grad-CAM** saliency overlays into `app/app.py` so ophthalmologists can verify that predictions attend to actual retinal lesions rather than image borders, alongside probability calibration (temperature scaling) and testing the proposed Dual-Pooling + Focal Loss fix.
- **AI Coding Assistant Disclosure (Course Rule Section 8):** An AI coding assistant was used as a productivity aid for scaffolding unit tests, formatting documentation/LaTeX templates, and reviewing configuration schemas. All dataset auditing, architectural decisions, experiment execution, analysis, and final verification were directed, reviewed, and understood by the team members for individual defense.

---

## 9. Team Contributions Table

| Role | Team Member | University ID | Work Package & Owned Files | Neural-Network Contribution |
|---|---|---|---|---|
| 1. Tech Lead | Ahmed Mohammed Elgamasy | `24102447` | Problem formulation, repository structure, YAML configs (`configs/`), `src/train.py`, integration | Final 3-seed model training, model selection, final results table |
| 2. Data Engineer | Mohamed Medhat | `24100630` | `src/data.py`, `data/download_data.py`, MD5 cleaning, patient-level `splits.csv`, leakage checks | Class-imbalance & data-augmentation ablation studies |
| 3. Baseline & Analysis | Rana Kamal Ahmed | `24100545` | `notebooks/01_eda.ipynb`, `EDA_Final.ipynb`, Majority & Logistic/MLP baselines | Model A (`SimpleCNN`) training & baseline comparison |
| 4. Model Architect | Salah Saber | `24100102` | `src/models.py`, `src/technical_depth.py`, hand parameter counts, architecture diagrams | Models B & C (`ResNet-50`), regularization ablation, `tf.GradientTape` step |
| 5. Experimentation | Ahmed Elsayed | `24100483` | `experiments/runner.py`, `experiment_log.csv`, learning-curve plots in `experiments/plots/` | Systematic LR, batch-size, and optimizer sweeps |
| 6. Evaluation & Deploy | Eslam Safwat | `24100503` | `src/evaluate.py`, `src/predict.py`, `app/app.py`, `configs/eval_deploy.yaml` | Confusion matrices, OvR ROC-AUC, ≥20-case error analysis, latency benchmark |

*Table 6: Team role ownership, code deliverables, and neural-network experimental contributions.*

---

## 10. References

[1] D. S. Kermany, M. Goldbaum, W. Cai, C. C. S. Valentim, H. Liang, S. L. Baxter, A. McKeown, G. Yang, X. Wu, F. Yan, *et al.*, "Identifying medical diagnoses and treatable diseases by image-based deep learning," *Cell*, vol. 172, no. 5, pp. 1122–1131, Feb. 2018. doi: `10.1016/j.cell.2018.02.010`.  
[2] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.  
[3] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015.  
[4] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," *J. Mach. Learn. Res.*, vol. 15, no. 1, pp. 1929–1958, 2014.  
[5] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in *Proc. IEEE Int. Conf. Comput. Vis. (ICCV)*, 2017, pp. 2980–2988.  
[6] M. Abadi *et al.*, "TensorFlow: Large-scale machine learning on heterogeneous distributed systems," *arXiv:1603.04467*, 2016.
