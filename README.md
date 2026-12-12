# Gaussian Naive Bayes Classification: From Scratch vs. Scikit-Learn

**Author:** MOUAD OUMOUS  
**Website:** w3developers.medium.com  

---

## Project Overview

This project implements the **Gaussian Naive Bayes** classification algorithm completely **from scratch** using Python and NumPy, and benchmarks it against `scikit-learn`'s built-in `GaussianNB` model across **two cancer classification datasets**.

The goal is to demonstrate the mathematical foundations of Bayesian probability, log-likelihood summation, and variance smoothing, while verifying that the custom NumPy implementation matches production-grade `scikit-learn` predictions.

---

## Datasets Evaluated

1. **Breast Cancer Wisconsin (Diagnostic) Dataset (`breast_cancer_data.csv`):**
   - **Task:** Binary classification (`Malignant` vs. `Benign`).
   - **Features:** 30 continuous cell nucleus measurements (mean, standard error, and worst values for radius, texture, perimeter, area, smoothness, etc.).
   - **Preprocessing:** Removed non-predictive identifiers (`id`) and empty columns (`Unnamed: 32`), mapped target labels (`M` -> `1`, `B` -> `0`), and applied an 80/20 stratified train-test split.

2. **Secondary Cancer Classification Dataset:**
   - **Task:** Binary/multi-class cancer diagnosis based on continuous clinical and diagnostic features.
   - **Preprocessing:** Cleaned missing values, standardized target encoding, and evaluated using identical stratified train-test splits for fair model comparison.

---

## Mathematical Formulation (From Scratch)

For each class $c$ and feature $j$, Gaussian Naive Bayes models the feature likelihood as a Normal (Gaussian) distribution parameterized by class mean $\mu_{c,j}$ and variance $\sigma_{c,j}^2$:

$$P(x_j \mid c) = \frac{1}{\sqrt{2\pi \sigma_{c,j}^2}} \exp\left( -\frac{(x_j - \mu_{c,j})^2}{2\sigma_{c,j}^2} \right)$$

To prevent numerical underflow when multiplying small probabilities across many features, log-probabilities are summed across all features (`axis=1`) and combined with the log class prior $\ln P(c)$:

$$\ln P(c \mid x) \propto \ln P(c) + \sum_{j=1}^{m} \left[ -\frac{1}{2}\ln\left(2\pi (\sigma_{c,j}^2 + \epsilon)\right) - \frac{(x_j - \mu_{c,j})^2}{2(\sigma_{c,j}^2 + \epsilon)} \right]$$

where $\epsilon$ (`var_smoothing = 1e-9`) prevents division-by-zero errors on zero-variance features.


---

## Implementation Highlights

### 1. Custom From-Scratch Model (`GaussianNBScratch`)
- **`fit(X, y)`:** Computes class priors $P(c)$, per-class feature means $\mu_{c,j}$, and per-class feature variances $\sigma_{c,j}^2$ using vectorized NumPy operations.
- **`_log_pdf(X)`:** Computes element-wise Gaussian log-likelihoods and sums them across features (`np.sum(..., axis=1)`).
- **`predict(X)`:** Selects the class with the maximum log-posterior score via `np.argmax(..., axis=1)`.
- **`predict_proba(X)`:** Applies the numerically stable Log-Sum-Exp trick to convert log-posteriors into calibrated class probabilities.

### 2. Scikit-Learn Baseline (`sklearn.naive_bayes.GaussianNB`)
- Trained and evaluated on the exact same `X_train`, `X_test`, `y_train`, and `y_test` splits.
- Compared side-by-side against the custom implementation across **Accuracy**, **ROC-AUC**, **Confusion Matrix**, and **Precision / Recall / F1-Score**.

---

## Getting Started

### Installation
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

### Quick Usage Example
```python
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report

# Scikit-Learn GaussianNB
sk_model = GaussianNB()
sk_model.fit(X_train, y_train)
sk_preds = sk_model.predict(X_test)

# Custom From-Scratch GaussianNB
scratch_model = GaussianNBScratch()
scratch_model.fit(X_train.to_numpy(), y_train.to_numpy())
scratch_preds = scratch_model.predict(X_test.to_numpy())

print(f"Scratch Accuracy: {accuracy_score(y_test, scratch_preds):.4f}")
print(f"Sklearn Accuracy: {accuracy_score(y_test, sk_preds):.4f}")
```

---

## Key Takeaways

- **Zero Feature Scaling Required:** Because Gaussian Naive Bayes estimates each feature's mean and variance independently per class, it performs reliably without `StandardScaler`.
- **Exact Mathematical Parity:** Incorporating `var_smoothing` and summing log-PDF values across `axis=1` aligns the custom NumPy model's predictions with `scikit-learn`'s `GaussianNB`.
- **Fast & Interpretable:** Ideal as a fast probabilistic baseline for medical tabular datasets.

---
