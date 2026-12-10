# Cross-Dataset Performance Evaluation of Wrist Pulse Signals Using HABC-FFNN

Evaluation results, trained model weights, extracted window features, and visualization figures for Atrial Fibrillation (AF) vs. non-AF classification on PPG / wrist pulse signals using a Hybrid Artificial Bee Colony Feedforward Neural Network (**HABC-FFNN**) and baseline models on the MIMIC PERform datasets.

## Repository Contents

```text
├── HABC_FFNN.ipynb
├── HABC_FFNN_results/
│   ├── figures/
│   │   ├── fig1_ppg_extraction.png
│   │   ├── fig2_training_curves.png
│   │   ├── fig3_results.png
│   │   └── fig4_extra_recordings.png
│   ├── cv_metrics_per_fold.csv
│   ├── cv_results_patient_level.csv
│   ├── cv_results_window_level.csv
│   ├── cv_window_predictions.csv
│   ├── extra_recordings_predictions.csv
│   ├── features_all_windows.csv
│   └── habc_ffnn_final_model.npz
├── .gitignore
└── README.md
```

## Notebook & Pipeline (`HABC_FFNN.ipynb`)

`HABC_FFNN.ipynb` implements the end-to-end AF detection pipeline on PPG signals:
1. **PPG extraction & pre-processing:** Bandpass filtering (0.5–8.0 Hz at 125 Hz), 30-second window segmentation, and signal quality checks.
2. **Feature extraction:** Computes 34 hand-crafted rhythm, morphology, statistical, and spectral features per 30-second window.
3. **Model training & evaluation:** Runs 5-fold subject-wise cross-validation (×3 repeats, 15 rounds) comparing `HABC-FFNN` (ABC feature selection → ABC weight initialization → back-propagation fine-tuning) against 5 baseline models.
4. **Final model & extra recordings:** Trains the final model on all 35 labelled patients (selecting 11 features and 32 hidden neurons), saves `habc_ffnn_final_model.npz`, and evaluates on 400 unlabelled clinical recordings (`train_all` / `test_all`).

### Dependencies
- Python 3
- `numpy`, `pandas`, `matplotlib`, `scipy`, `scikit-learn`

Set `DATA_FOLDER` at the top of `HABC_FFNN.ipynb` to your local (or Google Drive) folder containing the MIMIC PERform CSV/ZIP datasets before running.

## Cross-Validation Results

### Window-Level Metrics (`cv_results_window_level.csv`)

| Model | Accuracy (%) | Sensitivity (%) | Specificity (%) | Precision (%) | F1 (%) | AUC (%) |
| --- | --- | --- | --- | --- | --- | --- |
| SVM (RBF) | 92.0 ± 6.9 | 97.6 ± 2.5 | 85.1 ± 16.3 | 90.1 ± 10.7 | 93.3 ± 5.6 | 95.5 ± 6.1 |
| Random Forest | 93.1 ± 7.0 | 98.8 ± 1.1 | 86.1 ± 16.2 | 90.8 ± 10.4 | 94.3 ± 5.6 | 97.9 ± 3.0 |
| FFNN (BP) | 90.2 ± 9.5 | 92.1 ± 12.9 | 87.0 ± 16.0 | 90.5 ± 12.0 | 90.8 ± 10.7 | 95.6 ± 6.6 |
| ABC-FS + FFNN (BP) | 91.0 ± 8.2 | 93.8 ± 9.4 | 87.2 ± 15.2 | 91.1 ± 10.2 | 92.0 ± 7.6 | 96.9 ± 4.2 |
| ABC-FFNN (ABC only) | 91.0 ± 7.9 | 93.3 ± 10.5 | 88.2 ± 14.4 | 91.7 ± 10.0 | 91.8 ± 7.7 | 97.0 ± 3.6 |
| **HABC-FFNN (proposed)** | **91.2 ± 7.9** | **94.8 ± 8.6** | **86.8 ± 15.5** | **90.9 ± 10.4** | **92.3 ± 7.0** | **97.1 ± 4.1** |

### Patient-Level Metrics (`cv_results_patient_level.csv`)

| Model | Accuracy (%) | Sensitivity (%) | Specificity (%) |
| --- | --- | --- | --- |
| SVM (RBF) | 94.29 | 100.00 | 87.50 |
| Random Forest | 94.29 | 100.00 | 87.50 |
| FFNN (BP) | 92.38 | 96.49 | 87.50 |
| ABC-FS + FFNN (BP) | 92.38 | 96.49 | 87.50 |
| ABC-FFNN (ABC only) | 91.43 | 94.74 | 87.50 |
| **HABC-FFNN (proposed)** | **92.38** | **96.49** | **87.50** |

## Figures

- `HABC_FFNN_results/figures/fig1_ppg_extraction.png` — PPG signal extraction
- `HABC_FFNN_results/figures/fig2_training_curves.png` — Training curves
- `HABC_FFNN_results/figures/fig3_results.png` — Cross-validation comparison results
- `HABC_FFNN_results/figures/fig4_extra_recordings.png` — Evaluation on extra recordings (`extra_recordings_predictions.csv`, 400 recordings)

## Dataset Attribution & Local Setup

The raw MIMIC PERform CSV datasets (`mimic_perform_af_csv`, `mimic_perform_non_af_csv`, `mimic_perform_train_all_csv`, `mimic_perform_test_all_csv`, ~1.91 GB total) are excluded via `.gitignore` to keep the repository lightweight.

These datasets are derived from the **MIMIC-III Waveform Database** (licensed under **ODbL 1.0**) with AF / non-AF annotations reproduced under **CC BY 4.0**:

- Moody, B., Moody, G., Villarroel, M., Clifford, G. D., & Silva, I. (2020). *MIMIC-III Waveform Database (version 1.0)*. PhysioNet. https://doi.org/10.13026/c2607m
- Johnson, A. E. W., Pollard, T. J., Shen, L., et al. (2016). *MIMIC-III, a freely accessible critical care database*. Scientific Data, 3, 160035. https://doi.org/10.1038/sdata.2016.35
- Bashar, Syed Khairul (2020). *Atrial Fibrillation annotations of electrocardiogram from MIMIC III matched subset*. figshare. https://doi.org/10.6084/m9.figshare.12149091.v1
- Bashar, S. K., Ding, E., Walkey, A. J., McManus, D. D., & Chon, K. H. (2019). *Noise Detection in Electrocardiogram Signals for Intensive Care Unit Patients*. IEEE Access, 7, 88357–88368. https://doi.org/10.1109/ACCESS.2019.2926199
