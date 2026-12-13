# ECG Heartbeat Arrhythmia Classification

A machine learning classification project built in Python to detect cardiac arrhythmias from electrocardiogram (ECG) heartbeat waveforms using the MIT-BIH Arrhythmia dataset.

## Overview
- **Dataset:** MIT-BIH Arrhythmia (`mitbih_train.csv` with 87,554 beats and `mitbih_test.csv` with 21,892 beats), where each sample consists of 187 normalized voltage time steps and 1 diagnostic label (`0.0`–`4.0`).
- **Key Challenge:** Severe class imbalance—Normal beats (Class `0`) account for ~82.8% of the data, while rare arrhythmias like Class `3` make up less than 1%.
- **Tools Used:** Python, NumPy, Pandas, Matplotlib, Scikit-Learn.

## Workflow & Results
1. **Exploratory Data Analysis:** Checked class distributions and visualized normal vs. arrhythmia ECG waveforms to inspect morphological differences.
2. **Baseline vs. Non-Linear Models:** Benchmarked Logistic Regression against K-Nearest Neighbors (`k=5`) and Random Forest.
3. **Class Imbalance Handling:** Applied `class_weight="balanced"` to Random Forest to reduce false negatives on minority arrhythmia classes.

| Model | Overall Accuracy | Class 1 Recall | Class 2 Recall | Class 3 Recall | Macro F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | 91% | 0.38 | 0.33 | 0.31 | 0.65 |
| K-Nearest Neighbors (`k=5`) | 97% | — | — | — | — |
| Random Forest (`n_estimators=100`) | 97% | 0.60 | 0.88 | 0.63 | 0.87 |
| **Random Forest (`class_weight="balanced"`)** | **98%** | **0.74** | **0.94** | **0.70** | **0.89** |

## Key Takeaways
- Overall accuracy can be misleading on imbalanced biomedical datasets; **Recall** and **Confusion Matrices** are essential to ensure rare arrhythmias are not misclassified as normal beats.
- Using `class_weight="balanced"` significantly boosted minority-class sensitivity without sacrificing overall precision.
