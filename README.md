# GROUP22_CENG313 — BirdCLEF 2025 Acoustic Species Identification

## Project Information
* **Course:** CENG313 — Introduction to Data Science (Gazi University, Fall 2026)
* **Competition:** [BirdCLEF 2025 (Kaggle)](https://www.kaggle.com/competitions/birdclef-2025)
* **Competition Status:** Competition closed — evaluated on a held-out split.
* **Student Name:** Mehmet Emin Arık
* **Student ID:** 24118080092
* **GitHub Username:** `emnark`
* **Kaggle Profile:** https://www.kaggle.com/emnark

## Project Overview
This project addresses multi-class acoustic wildlife species identification using field audio recordings and geographical metadata collected around the El Silencio reserve in Colombia. The dataset (`train.csv`) contains 28,564 recordings across 206 species, evaluated with Macro-averaged One-vs-Rest ROC-AUC.

## Repository Structure
```text
GROUP22_CENG313/
├── README.md                          # Project documentation, setup, logs, and results
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Excludes raw data, audio files, caches, and checkpoints
├── assignment1_eda_baseline.ipynb     # Assignment 1: EDA and metadata baseline
├── assignment2_solution.ipynb         # Assignment 2: Multimodal acoustic + metadata solution
├── src/
│   ├── __init__.py
│   ├── data.py                        # Data loading, feature engineering, audio & spectrogram pipeline
│   ├── models.py                      # Baseline RF, 5-fold LightGBM, EfficientNet-B0 CNN, multimodal fusion
│   └── utils.py                       # Macro ROC-AUC, evaluation reports, and diagnostic plots
└── submissions/                       # Saved evaluation tables and result figures
```

## How to Download Data & Run the Notebooks
Raw datasets and `.ogg` audio recordings are excluded from the repository due to Kaggle rules and file size limits. Both notebooks are designed to run directly in Google Colab (T4 GPU recommended for Assignment 2).

1. Clone the repository and install dependencies:
   ```bash
   git clone https://github.com/ceng313-2026/GROUP22_CENG313.git
   cd GROUP22_CENG313
   pip install -r requirements.txt
   ```
2. Provide your Kaggle API credentials (`KAGGLE_USERNAME` and `KAGGLE_KEY`) in the setup cell of the notebook (do not commit real API keys).
3. Run the notebooks top-to-bottom (**Restart & Run All**):
   * `assignment1_eda_baseline.ipynb`: Exploratory Data Analysis and baseline Random Forest (`tag: assignment1`).
   * `assignment2_solution.ipynb`: Feature engineering, classical acoustic features, 2D CNN (`EfficientNet-B0`) on log-Mel spectrograms, multimodal fusion, and error analysis.

## Approach & Evaluation Results
All models are evaluated on the exact same stratified 20% held-out validation split (`top_n=5`, `random_state=42`, `764` validation recordings) using **Macro ROC-AUC**.

### Assignment 1 — EDA & Baseline (`tag: assignment1`)
* Analyzed class imbalance, audio quality ratings, and 32 kHz 128-bin log-Mel spectrograms.
* Trained a metadata-only `RandomForestClassifier` (`n_estimators=100`) on `latitude`, `longitude`, and `rating`.
* **Held-out Macro ROC-AUC:** `0.7599`

### Assignment 2 — Proposed Multimodal Solution
* **Metadata Feature Engineering:** Haversine distance to El Silencio, trigonometric coordinate encodings, rating indicators, vocalization annotations, collection encoding, and recordist frequency with 5-fold Stratified CV LightGBM.
* **Acoustic Feature Pipeline:** 54 summary features (MFCC mean/std, spectral centroid, bandwidth, rolloff, flatness, ZCR, RMS, chroma) extracted from 5-second 32 kHz audio clips.
* **Deep Learning (2D CNN):** Pretrained `EfficientNet-B0` (`timm`) trained on `128 x 313` log-Mel spectrograms with SpecAugment, Mixup, class-weighted cross-entropy, AdamW, and CosineAnnealingLR.
* **Multimodal Fusion:** Late probability fusion combining `EfficientNet-B0` spectrogram predictions (`0.80`) with `Acoustic + Metadata LightGBM` predictions (`0.20`). Fixed `70/30` fusion also achieves `0.9918` Macro ROC-AUC.

| Model | Modality | Macro ROC-AUC | Macro F1 | Accuracy | Log-Loss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 0. Assignment 1 Baseline (RF) | Raw Metadata | `0.7599` | `0.4766` | `0.4751` | `2.3359` |
| 1. LightGBM (5-Fold CV) | Engineered Metadata | `0.8057` | `0.4998` | `0.4974` | `1.1893` |
| 2A. LightGBM (5-Fold CV) | Classical Acoustic | `0.9448` | `0.7720` | `0.7683` | `0.6231` |
| 2B. LightGBM (5-Fold CV) | Acoustic + Metadata | `0.9625` | `0.8217` | `0.8181` | `0.5056` |
| 3. EfficientNet-B0 2D CNN | Log-Mel Spectrograms | `0.9895` | `0.9202` | `0.9202` | `0.2457` |
| **4. Proposed Multimodal Fusion** | **Spectrograms + Acoustic + Metadata** | **`0.9920`** | **`0.9220`** | **`0.9215`** | **`0.2424`** |

### Saved Evaluation Artifacts
* Evaluation summary table: `submissions/assignment2_results.csv`
* Model comparison chart: `submissions/model_comparison.png`
* Per-class ROC curves: `submissions/roc_curves.png`
* Normalized confusion matrix: `submissions/confusion_matrix.png`
* Misclassified spectrogram error analysis: `submissions/error_spectrograms.png`

## Progress Logs & Evaluation History
* **Nov 2026:** Completed dataset EDA, audio spectrogram inspection, and metadata baseline (`0.7599` Macro ROC-AUC). Tagged `assignment1`.
* **Dec 2026:** Built modular acoustic & spectrogram pipeline in `src/data.py`, added 5-fold LightGBM, `EfficientNet-B0` 2D CNN with SpecAugment/Mixup, and multimodal fusion in `src/models.py` and `src/utils.py`.
* **Dec 2026 (Final):** Evaluated all 6 modeling stages on the exact 764-sample held-out split on Google Colab T4 GPU, improving Macro ROC-AUC from `0.7599` to **`0.9920`** (`+0.2321`) and Accuracy from `47.5%` to **`92.2%`**.
* **Kaggle Submission History:** Competition closed to new leaderboard submissions; all iterations are benchmarked on the fixed 20% stratified held-out split (`submissions/assignment2_results.csv`).
