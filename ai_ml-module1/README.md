# AI/ML Module 1: Logistic Regression vs SVM

DevSoc Crew AI/ML assignment, Module 1.

## What's in this folder

| File | What it is |
|---|---|
| `logreg_svm_assignment.ipynb` | The completed notebook: code, outputs and written analysis |

Colab link: https://colab.research.google.com/drive/11QuprWRVjcHH3YGDKNq1LKhgDcWbOi0v?usp=sharing

## What the notebook covers

- **Part 1 – Logistic regression from scratch:** sigmoid, cross-entropy loss and gradient in NumPy; compared against scikit-learn.
- **Part 2 – Losses:** hinge vs logistic vs 0-1 loss.
- **Part 3 – SVM margin and C:** margin width and support vectors as C changes.
- **Part 4 – One gradient template for SVM and LR:** the only difference is the per-point weight.
- **Part 5 – Metrics toolkit written by hand:** accuracy, precision, recall, F1, ROC-AUC, ECE.
- **Cases 1–8:** separable data, support vectors, kernels and gamma, probability calibration (Platt scaling), feature scaling and explainability, training time vs data size, class imbalance and thresholds, polynomial features and regularisation.
- **Part 6 – Final challenge:** choose a model for three datasets using cross-validation on the training part only, then test once.

## How to run

1. Open the notebook in Google Colab (or Jupyter).
2. Run all cells top to bottom (takes a few minutes).
3. Requires numpy, pandas, matplotlib, scipy and scikit-learn (all preinstalled on Colab).

Seeds are fixed, so results are reproducible; only the timings in Case 6 vary slightly by machine.

## Main takeaways

- LR and SVM differ mainly in the loss: hinge ignores points beyond the margin, logistic never fully does.
- AUC tells you about ranking; log-loss and ECE tell you about probabilities. Accuracy alone hides a lot.
- Scale features before an RBF SVM; choose hyperparameters with cross-validation, never on the test set.
- For imbalanced data, move the threshold using the real costs instead of trusting 0.5.
