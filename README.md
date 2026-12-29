# Time-Frequency Based Suspicious Activity Detection for Anti-Money Laundering (AML)

A Python desktop application (Tkinter) that tests whether Fast Fourier Transform (FFT) features improve suspicious-transaction detection with a Random Forest classifier. It is a B.Tech major project and an academic prototype based on a published time-frequency approach to AML.

## 1. Overview and problem statement

Rule-based AML monitoring systems generate many false alerts. This project compares Random Forest models trained on raw transaction attributes, on FFT features, and on both together, using identical model settings and one fixed train/test split. The desktop app (`SuspiciousMoneyLaunderingDetection.py`) handles data loading, preprocessing, model evaluation, comparison and prediction on unseen records.

## 2. Dataset and feature pipeline

- **Data:** `MoneyLaunderingdata.csv`, 2,001 records. Columns: `step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFlaggedFraud` and the target `Label`.
- **Class balance:** 1,001 normal and 1,000 suspicious records, which suggests a synthetic or curated dataset.
- **Preprocessing:** missing values filled with 0; `type`, `nameOrig` and `nameDest` label-encoded; stratified 80/20 train/test split with a fixed seed (`random_state=42`).
- **FFT features:** `scipy.fft.fft` is applied row by row to each record's feature vector and the real part is kept. This transforms the columns of a single record. It is not computed over a customer's transactions across time.
- **Three configurations**, all with the same `RandomForestClassifier(random_state=42)`:
  1. Raw transaction features
  2. FFT features only
  3. Raw + FFT features

## 3. Results

Metrics come from the confusion matrix on the held-out test set (precision, recall, false positive rate, macro F1).

**Fixed split (seed 42, 401 test records)**

| Configuration | Macro F1 | Recall | False positive rate |
|---|---:|---:|---:|
| Raw transaction features | 99.25% | 99.0% | 0.50% |
| FFT features only | 96.76% | 95.0% | 1.49% |
| Raw + FFT features | 99.50% | 99.0% | 0.00% |

**Average of 20 different stratified splits (seeds 0 to 19)**

| Configuration | Macro F1 (mean ± std) | Recall | False positive rate |
|---|---:|---:|---:|
| Raw transaction features | 99.34% ± 0.40 | 98.85% | 0.17% |
| FFT features only | 94.89% ± 0.95 | 93.90% | 4.13% |
| Raw + FFT features | 99.39% ± 0.38 | 98.97% | 0.20% |

**Conclusion:** on this dataset, raw transaction features already separate the classes almost perfectly. FFT features alone perform worse, and adding them to the raw features changes macro F1 by about 0.05 points, which is within the split-to-split variation. The dataset is small and easy, so it cannot show a benefit from time-frequency features.

## 4. Application workflow

The GUI runs these steps in order:
1. **Upload** the dataset and plot class counts (0 = normal, 1 = money laundering).
2. **Preprocess** (missing values, label encoding, fixed train/test split).
3. **Run Random Forest with Transaction** features.
4. **Run with Time Frequency** (FFT features only).
5. **Run with Transaction & Time Frequency** (raw + FFT features).
6. **Comparison Graph:** macro F1 for every model that has been run.
7. **Predict** on `testData.csv`: each record is labelled NORMAL or MONEY-LAUNDERING, using the model with the best macro F1.

## 5. Repository structure

```
.
├── SuspiciousMoneyLaunderingDetection.py   # Tkinter app and model pipeline
├── MoneyLaunderingdata.csv                 # 2,001-record training/evaluation data
├── testData.csv                            # unseen records for prediction
├── run.bat                                 # Windows launcher
├── README.md
└── R.HEMANTH (22R01A67B4)final.pdf         # project report
```

## 6. How to run locally

```bash
pip install numpy pandas scikit-learn scipy matplotlib seaborn
python SuspiciousMoneyLaunderingDetection.py
```
On Windows you can also double-click `run.bat`.

## 7. Limitations

- **Small, easy dataset:** 2,001 balanced records. The results do not show how the method behaves on large, imbalanced, real banking data.
- **Single dataset, no external validation:** no cross-validation is built into the app, so the 20-split averages above come from a separate script.
- **Not a true time-frequency analysis:** the FFT runs across the columns of one record, not across a time series of an account's transactions.
- **Label-encoded identifiers:** `nameOrig` and `nameDest` are encoded as integers and may let the model memorise accounts instead of learning behaviour.
- **No hyperparameter tuning or AUC.**
- **Published figures are not from this project:** the project report quotes a 14.9% false positive rate and a 74.06% F-score from the original research paper. They are not results of this implementation.

## 8. Future work

- Compute features over per-account time windows so the FFT represents real transaction history.
- Evaluate on large, imbalanced, multi-bank datasets; report AUC, precision-recall curves and cross-validated metrics.
- Drop identifier columns and test whether performance holds.
- Try STFT or wavelet transforms and other classifiers (gradient boosting).
- Add model persistence and a batch-scoring command-line mode.
