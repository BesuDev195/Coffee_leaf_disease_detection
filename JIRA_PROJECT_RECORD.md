# 📋 Jira Agile Project Record
## Project: Robusta Coffee Leaf Disease Detection & Diagnosis AI System
**Project Key:** `COFFEE` | **Methodology:** Scrum (2-Week Iterative Sprints) | **Project Category:** Computer Vision / Agronomic AI

---

### 📊 1. Project Overview & Sprint Summary

| Sprint | Goal | Story Points | Status |
| :--- | :--- | :---: | :---: |
| **Sprint 1** | Data Pipeline, Normalization, Rotation Augmentation & RoCoLe Ingestion | 21 | **CLOSED / DONE** |
| **Sprint 2** | Model Architecture (MobileNetV2), Regularized Head & Kaggle Training | 26 | **CLOSED / DONE** |
| **Sprint 3** | Dual Confusion Matrix Evaluation, Label Smoothing & Checkpointing | 18 | **CLOSED / DONE** |
| **Sprint 4** | Interactive Web Application, Prescription Engine & High-Contrast UI | 24 | **CLOSED / DONE** |
| **Sprint 5** | Optical Quality Diagnostics, Bug Remediation & Production Deployment | 15 | **CLOSED / DONE** |
| **Total** | | **104 SP** | **100% COMPLETE** |

---

### 🗂️ 2. Epic Breakdown

* **EPIC-1: Data Engineering & Ground Truth Curation** (`COFFEE-E1`)
* **EPIC-2: Deep Learning Model Training & Optimization** (`COFFEE-E2`)
* **EPIC-3: Model Evaluation, Error Analysis & Validation** (`COFFEE-E3`)
* **EPIC-4: Agronomic User Interface & Diagnostics Portal** (`COFFEE-E4`)
* **EPIC-5: API, Documentation & Deployment Packaging** (`COFFEE-E5`)

---

### 📌 3. User Stories, Tasks & Acceptance Criteria

#### Sprint 1: Data Engineering & Ground Truth Curation
| Issue Key | Type | Summary | Story Points | Status | Resolution |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `COFFEE-101` | Story | Standardize multi-format field photos to 224x224 RGB JPEG | 5 | **DONE** | Created `process_custom_data.py` with Lanczos resampling and EXIF upright orientation. |
| `COFFEE-102` | Story | Multi-angle rotation augmentation (0°, 90°, 180°, 270°) | 5 | **DONE** | Augmented 132 field photos to 528 verified images (232 Healthy, 296 Rust). |
| `COFFEE-103` | Task | Purge duplicate image entries between Rust and Mites | 3 | **DONE** | MD5 hash deduplication executed; purged 74 redundant files; saved to `dataset_custom.zip`. |
| `COFFEE-104` | Story | Ingest RoCoLe dataset with path filtering on Kaggle | 8 | **DONE** | Implemented recursive `os.walk` auto-scanner excluding double-counted paths. |

**Acceptance Criteria for `COFFEE-101` to `COFFEE-104`:**
- [x] All images resized to exact $224 \times 224 \times 3$ resolution.
- [x] Duplicate images identified via cryptographic hash and eliminated.
- [x] Combined dataset documented in `info.md` (1,023 healthy, 898 rust, 167 mites).

---

#### Sprint 2: Model Architecture & Two-Stage Training
| Issue Key | Type | Summary | Story Points | Status | Resolution |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `COFFEE-201` | Story | Transfer learning backbone selection & integration | 8 | **DONE** | Selected MobileNetV2 pre-trained on ImageNet for edge latency efficiency. |
| `COFFEE-202` | Story | Build custom regularized classification head | 5 | **DONE** | GAP ➔ BN ➔ Dense(256, L2) ➔ BN ➔ Dropout(0.35) ➔ Dense(128, L2) ➔ Dropout(0.25) ➔ Softmax(3). |
| `COFFEE-203` | Task | Mitigate minority class imbalance for Red Spider Mites | 5 | **DONE** | Applied square-root class weight formula: $w_c = \sqrt{N / (3 \times N_c)}$. |
| `COFFEE-204` | Story | Stage 1 (Frozen Backbone) & Stage 2 (Fine-Tuning) | 8 | **DONE** | Stage 1 (lr=$10^{-3}$, 15 epochs) + Stage 2 (unfreezing top 50 layers, lr=$5 \times 10^{-5}$). |

**Acceptance Criteria for `COFFEE-201` to `COFFEE-204`:**
- [x] Backbone weights frozen in Stage 1 to preserve low-level features.
- [x] Model checkpoints saved automatically via `ModelCheckpoint` monitoring `val_loss`.
- [x] Training pipeline uses `tf.data.AUTOTUNE` and mixed-precision stability.

---

#### Sprint 3: Evaluation, Metrics & Model Validation
| Issue Key | Type | Summary | Story Points | Status | Resolution |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `COFFEE-301` | Story | Generate dual confusion matrix (Counts & Row-Normalized Recall) | 5 | **DONE** | Created side-by-side Seaborn heatmap with zero-division safeguard. |
| `COFFEE-302` | Story | Classification report on unseen stratified test set | 5 | **DONE** | Precision, Recall, and F1-score evaluated on 15% stratified test holdout. |
| `COFFEE-303` | Task | Implement Label Smoothing cross-entropy loss | 5 | **DONE** | `CategoricalCrossentropy(label_smoothing=0.1)` applied to stabilize boundary loss. |
| `COFFEE-304` | Task | Export model weights and class index mapping | 3 | **DONE** | Exported `coffee_disease_model.keras` (16.2 MB) and `class_indices.json`. |

**Acceptance Criteria for `COFFEE-301` to `COFFEE-304`:**
- [x] Test evaluation executed without data leakage (`is_training=False`).
- [x] Confusion matrix plots saved to disk at 300 DPI (`confusion_matrix.png`).
- [x] Model size strictly under 50 MB for rapid edge deployment.

---

#### Sprint 4: Web Application & Agronomic Prescription Engine
| Issue Key | Type | Summary | Story Points | Status | Resolution |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `COFFEE-401` | Story | Build Streamlit multi-file diagnostic dashboard | 8 | **DONE** | Implemented `app.py` with multi-image drag-and-drop file uploader. |
| `COFFEE-402` | Story | Design high-contrast, theme-resilient agronomic prescription cards | 8 | **DONE** | Built 3-tier card (Immediate, Cultural, Monitoring) with theme-adaptive inline styles. |
| `COFFEE-403` | Story | Implement Low-Confidence Safety Alert (< 60%) | 3 | **DONE** | Flags borderline field photos to prevent erroneous chemical applications. |
| `COFFEE-404` | Task | Export Official Diagnostic Field Report | 5 | **DONE** | Added one-click report downloader generating timestamped inspection `.txt`. |

**Acceptance Criteria for `COFFEE-401` to `COFFEE-404`:**
- [x] UI fully readable across Light and Dark system browser themes.
- [x] Fallback Demo Mode active when weights are absent.
- [x] Field prescriptions verified by Robusta IPM agronomic recommendations.

---

#### Sprint 5: Quality Assessment, Bug Remediation & Deployment
| Issue Key | Type | Summary | Story Points | Status | Resolution |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `COFFEE-501` | Defect | Diagnose and resolve double-preprocessing bug in `app.py` | 5 | **DONE** | Removed redundant `(img / 127.5) - 1.0` in `app.py`; predictions restored to 90–99.5%. |
| `COFFEE-502` | Story | Integrate optical image quality & focus assessment | 3 | **DONE** | Added resolution check and gradient variance sharpness scoring. |
| `COFFEE-503` | Story | Replace generic imagery with user coffee leaf specimen | 2 | **DONE** | Linked `assets/coffee_leaf_sidebar.jpg` in sidebar. |
| `COFFEE-504` | Task | Document deployment runbooks and REST API specifications | 5 | **DONE** | Published `README.md` and `API_DOCUMENTATION.md`. |

---

### 🎯 4. Definition of Done (DoD) Checklist

- [x] **Code Complete:** All Python scripts (`app.py`, `generate_notebook.py`, `process_custom_data.py`) syntax-validated with 0 lint errors.
- [x] **Model Verified:** `coffee_disease_model.keras` loads in under 2 seconds; passes end-to-end inference tests.
- [x] **Traceability:** Every user story maps to committed code and reproducible notebook cells.
- [x] **Documentation Delivered:** `README.md`, `info.md`, `API_DOCUMENTATION.md`, and `JIRA_PROJECT_RECORD.md`.
