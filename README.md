# 🧠 Brain Age Prediction from MRI

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Codieye/brain-age-prediction/blob/main/brainAge.ipynb)

> Predicting chronological age from MRI-derived brain measures using supervised ML regression. Brain age gap (PAD) as a clinical biomarker for neurodegeneration.

---

## 📋 Project Overview

This project implements a **brain age prediction** pipeline from structural MRI features, with clinical validation on an Alzheimer's disease cohort.

- **Dataset**: 3,356 MRI scans from 10 multi-site studies (2,662 subjects)
- **Features**: 342 morphometric measures derived via FreeSurfer
  - 148 gray matter regional volumes
  - 148 cortical thickness measurements
  - 46 subcortical volumes
- **Task**: Age regression (10–90 years)

---

## 🤖 Models Implemented

| Model | MAE (years) | Std |
|-------|-------------|-----|
| K-Nearest Neighbors (K=15) | 6.35 | 5.09 |
| Linear Regression | 5.59 | 4.46 |
| Gaussian Process Regression (RBF) | **4.73** | **4.24** |
| **Stacking Ensemble (RF meta-model)** | **4.68** | **4.06** |

All models use stratified train/test split (80/20) by subject and age bin.

---

## 🔬 Clinical Validation — Alzheimer's Disease

The brain age gap (PAD = Predicted Age − Chronological Age) was evaluated on the **COMAJ** Alzheimer cohort (N=44).

| Group | Mean PAD | Std |
|-------|----------|-----|
| Healthy controls | −1.96 | 4.58 |
| Alzheimer's patients | +5.35 | 7.42 |

**Mann-Whitney U test**: p = 6×10⁻⁶ → highly significant age over-estimation in Alzheimer patients.

---

## ⚙️ Pipeline

```python
# Train/test split stratified by subject and age
classes = np.digitize(df_nd.age, bins=range(10, 90, 5))
id_sub_train, id_sub_test = train_test_split(
    df_nd.id_sub, test_size=0.2, stratify=classes
)

# GPR model
gpr = Pipeline([
    ('scaler', StandardScaler()),
    ('gpr', GaussianProcessRegressor(kernel=RBF(length_scale=5)))
])

# Stacking ensemble
X_meta = np.array([preds_knn, preds_linreg, preds_gpr]).T
rf_stack = RandomForestRegressor(
    criterion='absolute_error', min_samples_leaf=5, n_estimators=200
)
```

---

## 📦 Dependencies

```
scikit-learn
numpy
pandas
matplotlib
seaborn
scipy
```

---

## 🏫 Context

Practical work for the **Ingénierie Médicale et Santé** program at **JUNIA** (Hauts-de-France).  
Developed by **Cheikhou Ousmane Dieye** — [LinkedIn](https://www.linkedin.com/in/codieye) · [GitHub](https://github.com/Codieye)
