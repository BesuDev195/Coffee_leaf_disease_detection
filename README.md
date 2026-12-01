# 🍃 Robusta Coffee Leaf Disease Diagnosis AI System

An operational Computer Vision and agronomic surveillance system for diagnosing foliar diseases and pests in **Robusta Coffee (*Coffea canephora*)** leaves using Transfer Learning with **MobileNetV2**.
## 👥 strimlit.app(app.py)
- **Frontend & Streamlit UI Integration (`app.py`), QA & Documentation:**
---
[https://www.kaggle.com/code/hyq3rfly/rocole]

## 🎯 Target Pathology Classes

| Class ID | Target Label | Pathogen / Agent | Description |
|:---:|:---|:---|:---|
| **0** | `healthy` | None | Clean, symptom-free Robusta leaf tissue |
| **1** | `mites` | *Oligonychus coffeae* | Red Spider Mite infestation causing bronze stippling |
| **2** | `rust` | *Hemileia vastatrix* | Coffee Leaf Rust (all severity levels 1–4 merged) |

---

## 📁 Project Structure

```
Coffee_leaf_disease_detection/
├── app.py                         # Enterprise Streamlit foliar diagnosis web application
├── coffee_disease_model.keras     # Trained MobileNetV2 deep learning weights (16.2 MB)
├── class_indices.json             # Class-to-index mapping (healthy, mites, rust)
├── assets/                        # UI assets (botanical coffee leaf photo)
├── test_samples/                  # Ready-to-test verified leaf photos (healthy, rust, mites)
├── API_DOCUMENTATION.md           # Full REST API specification (endpoints, schemas, curl/python)
├── JIRA_PROJECT_RECORD.md         # Scrum Agile backlog (Epics, User Stories, Acceptance Criteria)
├── info.md                        # Dataset distribution, class imbalance & math formulas
├── generate_notebook.py           # Standalone Python script to generate the training notebook
├── process_custom_data.py         # Standardizes, resizes (224x224), labels & rotates raw photos
├── README.md                      # Comprehensive documentation and setup guide
├── requirements.txt               # Pinned local dependencies
├── dataset_custom/                # Processed custom dataset (224x224 JPEGs + annotations.csv)
└── rocole_coffee_disease_cnn.ipynb # Complete 2-stage training notebook
```

---

## 🚀 Step 1: Environment Setup

Activate your existing Python virtual environment and install the required dependencies:

### On Windows (PowerShell / Command Prompt):
```powershell
# PowerShell
.\venv\Scripts\Activate.ps1

# Command Prompt (cmd)
.\venv\Scripts\activate.bat

# Install dependencies
pip install -r requirements.txt
```

### On macOS / Linux (bash / zsh):
```bash
source venv/bin/activate
pip install -r requirements.txt
```

> **Note**: Cloud platforms like Kaggle already have TensorFlow, NumPy, Pandas, Matplotlib, Seaborn, and Scikit-Learn preinstalled.

---

## 📓 Step 2: Generate the Training Notebook

Run the standalone generator script to create the Jupyter notebook:

```bash
python generate_notebook.py
```

This creates `rocole_coffee_disease_cnn.ipynb` containing all alternating markdown explanations and executable code cells.

---

## 🗂️ Step 3: Dataset Ingestion & Organization



The system combines two image sources to create a unified Robusta coffee leaf disease dataset.

### 3.1 Dataset Sources

**Source A: RoCoLe Dataset**

- Source: [RoCoLe Dataset on Kaggle](https://www.kaggle.com/code/hyq3rfly/rocole)
- Contains expert-labeled Robusta coffee leaf images.
- Includes healthy leaves, different coffee rust severity levels, and red spider mite infestation.
- All rust severity levels (1–4) are mapped into a single `rust` classification category.

**Source B: Custom Field Dataset**

- Original photographs collected from Robusta coffee fields.
- Organized into `healthy`, `mites`, and `rust` categories.
- Expanded through image preprocessing and augmentation.
- Converted into standardized RGB JPEG images.

### 3.2 Combined Dataset Distribution

The combined dataset contains 2,088 images across three target classes.

| Disease Class | RoCoLe Images | Custom Augmented Images | Total Images | Distribution |
|---|---:|---:|---:|---:|
| Healthy | 791 | 232 | **1,023** | 49.0% |
| Mites | 167 | 0 | **167** | 8.0% |
| Rust | 602 | 296 | **898** | 43.0% |
| **Total** | **1,560** | **528** | **2,088** | **100%** |

### 3.3 Dataset Distribution Visualization

| Class | Distribution |
|---|---|
| Healthy | ████████████████████████ 49.0% |
| Rust | █████████████████████ 43.0% |
| Mites | ████ 8.0% |

### 3.4 Custom Dataset Composition

The custom dataset is generated from original field photographs.

| Class | Original Images | Augmented Images |
|---|---:|---:|
| Healthy | 58 | 232 |
| Rust | 74 | 296 |
| Mites | 0 | 0 |
| **Total** | **132** | **528** |

The augmented images provide additional visual variations, but they are derived from the original photographs and do not represent independent biological samples.

### 3.5 Mites Dataset Handling

The Mites class contains 167 authentic RoCoLe images.

Placeholder or duplicate images in `raw_ds/mites/` are excluded from the combined dataset to avoid misleading duplicate samples and conflicting labels.

The resulting dataset retains the original 167 Mites images.

### 3.6 Custom Dataset Preprocessing

Run the following command to process custom field photographs:

```bash
python process_custom_data.py \
    --input_dir raw_ds \
    --output_dir dataset_custom \
    --size 224
```

The preprocessing pipeline performs:

1. Multi-degree image rotations.
2. Image format standardization.
3. EXIF orientation correction.
4. RGB conversion.
5. Resizing to 224 × 224 pixels.
6. Annotation generation.
7. Duplicate detection.

### 3.7 Dataset Quality Control

Before model training, the dataset should be checked for:

- Duplicate images and placeholder files.
- Incorrect class labels.
- Corrupted image files.
- Missing annotations.
- Inconsistent image dimensions.
- Data leakage between training, validation, and test sets.

**Important:** Original images should be split into training, validation, and test sets before augmentation. All augmented versions of an original photograph must remain in the same split.

### 3.8 Class Imbalance Analysis

The dataset is imbalanced because Mites represents only 8% of the total images.

To address this challenge, the training pipeline incorporates:

1. **Inverse Class Weighting:** Gives greater loss importance to errors involving minority classes.
2. **Dynamic Data Augmentation:** Introduces variations in image orientation, scale, and contrast.
3. **Stratified Splitting:** Maintains approximately consistent class distributions across dataset subsets.
4. **Minority-Sensitive Evaluation:** Uses per-class precision, recall, F1-score, and confusion matrices.

These techniques aim to improve recognition across all three classes rather than relying only on overall accuracy.

### 3.9 Dataset Splitting

The proposed dataset splitting strategy is:

| Subset | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |
| **Total** | **100%** |

The actual number of images in each subset depends on the splitting implementation and rounding.

Stratification is used to maintain class representation across the three subsets ( halthy,mits and rust).

### 3.10 Dataset Preparation Objective

The main objective of dataset integration is to provide a diverse and consistently labeled collection of Robusta coffee leaf images.

Combining RoCoLe and custom field photographs helps expose the MobileNetV2 model to different leaf appearances and environmental conditions.

The resulting dataset supports the three-class classification task:

- Healthy
- Mites
- Rust


## 🏋️ Step 4: Model Training Options

### Option A: Cloud GPU Training on Kaggle (Recommended — Free GPU)

1. Open [Kaggle](https://www.kaggle.com/) and click **"+ New Notebook"**.
2. **Enable GPU Accelerator**:
   - In the right-hand panel under **Notebook Options** ➔ **Accelerator**, select **GPU T4 x2** or **GPU P100**.
3. **Attach RoCoLe Dataset**:
   - Click **"+ Add Data"** in the top right.
   - Search for **"RoCoLe"** and click **Add**.
4. **Attach Custom Photos (Optional)**:
   - Click **"+ Add Data"** ➔ **"Upload a Dataset"** to upload your zipped `dataset_custom/` as a private dataset.
5. **Upload the Notebook**:
   - In the Kaggle notebook menu, go to **File** ➔ **Upload Notebook** and select `rocole_coffee_disease_cnn.ipynb`.
6. **Run Training**:
   - Click **"Run All"**.
   - Training runs Stage 1 (frozen backbone) followed by Stage 2 (fine-tuning top layers).
7. **Download Outputs**:
   - Once execution finishes, inspect the **Output** panel (`/kaggle/working/`).
   - Download the following files:
     - `coffee_disease_model.keras`
     - `class_indices.json`
     - `training_curves.png`
     - `confusion_matrix.png`

---

### Option B: Local Training in VS Code / Jupyter

1. Place the RoCoLe dataset and/or `dataset_custom/` in the same directory as the notebook.
2. Launch VS Code or Jupyter Notebook:
   ```bash
   jupyter notebook rocole_coffee_disease_cnn.ipynb
   ```
3. Select your virtual environment kernel.
4. Execute all cells from top to bottom.
5. The model checkpoint `coffee_disease_model.keras` and `class_indices.json` will be saved directly to your project folder.

---

## 💻 Step 5: Launch the Streamlit Web App

1. Ensure the downloaded model weights and index files are placed in the same folder as `app.py`:
   ```
   coffee/
   ├── app.py
   ├── class_indices.json
   └── coffee_disease_model.keras
   ```
2. Start the local Streamlit server:
   ```bash
   streamlit run app.py
   ```
3. Open your browser at `http://localhost:8501`.

### App Features:
- **Instant Diagnosis**: Drag and drop single or multiple leaf photos.
- **Classification & Probabilities**: Colored badges (🟢 Healthy, 🔴 Rust, 🟠 Mites) with full probability breakdowns.
- **Agronomic Prescriptions**: Immediate remedial action, canopy management, and scouting protocols.
- **Low-Confidence Alert**: Warns when confidence is below 60% to prevent misdiagnosis in ambiguous field conditions.
- **Demo Mode**: If `coffee_disease_model.keras` is not yet downloaded, the app launches in Demo Mode with simulated predictions.

---

## 🛠️ Troubleshooting Guide

### 1. "Demo Mode Active" Banner in Streamlit
- **Cause**: `app.py` cannot locate `coffee_disease_model.keras` in the working directory.
- **Fix**: Verify that `coffee_disease_model.keras` is in the exact same folder from which you ran `streamlit run app.py`.

### 2. "No GPU detected. Running on CPU" in Notebook
- **Cause**: On Kaggle, the notebook accelerator is set to "None".
- **Fix**: Open the right sidebar in Kaggle ➔ **Settings** ➔ **Accelerator** ➔ Choose **GPU T4 x2** or **P100**, and restart the session.

### 3. RoCoLe Auto-Scan Error: "RoCoLe dataset was not detected"
- **Cause**: The RoCoLe dataset was not attached or placed under a different directory name.
- **Fix**: On Kaggle, click **"+ Add Data"**, search for RoCoLe, and add it. Locally, ensure the folder containing the images and CSV is inside the project workspace.

### 4. Class Order Mismatch
- **Cause**: Hardcoded index ordering differing between training and inference.
- **Fix**: `app.py` reads `class_indices.json` generated directly during the notebook's export step. Always copy both `coffee_disease_model.keras` and `class_indices.json` together.

- 
---

## 📈 Future Improvements

- Expand the dataset with additional Robusta coffee leaf disease samples.
- Improve model accuracy through advanced transfer learning techniques.
- Introduce real-time camera-based disease detection.
- Develop support for additional coffee leaf diseases and pests.
- Optimize model performance for mobile and low-resource devices.
- Integrate disease severity estimation and treatment recommendations.

## 🔬 Research & Development

This project demonstrates the application of deep learning and computer vision in agricultural disease diagnosis. It combines MobileNetV2 transfer learning, image preprocessing, and an interactive Streamlit application to support automated Robusta coffee leaf disease identification.


