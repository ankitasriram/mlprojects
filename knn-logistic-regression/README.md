# KNN and Logistic Regression from Scratch

Two classifiers implemented with NumPy, without scikit-learn.

## What I implemented
- **KNN:** Minkowski distance, majority voting, and distance-weighted voting
- **Logistic regression:** gradient descent, L2 regularization, and early stopping
- **Utilities:** train/test split, standardization, and accuracy

## Results
Logistic regression on the Pima Indians Diabetes dataset (576 training rows, 192 validation rows):

| Configuration | Train accuracy | Validation accuracy |
|---|---|---|
| Baseline (lr=0.1, 150 epochs, L2=0.01) | 0.7847 | 0.7083 |
| Tuned (lr=0.1, up to 5000 epochs, L2=0.0001) | 0.7951 | 0.7240 |

## How to run
```bash
pip install numpy pandas matplotlib tqdm
python knn.py
python lr.py
```
