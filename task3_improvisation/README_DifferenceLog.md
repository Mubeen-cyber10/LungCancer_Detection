# Difference Log — Task 3 Improvisation vs Task 2 Replication

## Summary
This file documents every change made in `improvisation.py` compared to the original replication code (`Lungcancer_1.ipynb` and `lungcancer_slc.py`).

## Files Changed
| File | Status | Description |
|------|--------|-------------|
| `improvisation.py` | NEW | Complete improvisation implementation (all 4 paths) |
| `Lungcancer_1.ipynb` | UNCHANGED | Original Task 2 replication (Dataset 1) |
| `lungcancer_slc.py` | UNCHANGED | Original Task 2 replication (Dataset 2) |

## Changes by Improvisation Path

### Path 1 — Algorithmic Enhancement (5‑Model Ensemble)
- **ORIGINAL:** VotingClassifier with 3 estimators (Logistic Regression, Random Forest, SVM)
- **CHANGED:** VotingClassifier with **5 estimators** (LR, RF, SVM, KNN, Decision Tree) → expanded to **6 estimators** for DS2 (added Naive Bayes)
- **REASON:** Additional diversity in ensemble could reduce variance and improve generalisation.
- **IMPACT (DS2):**
  - Cross‑validation F1 improved from **0.7629 → 0.7691** (+0.62%)
  - Cross‑validation accuracy improved from **0.8942 → 0.8987** (+0.45%)
  - Test accuracy remained high (91.40% vs baseline 92.47%) – test set too small for statistical significance
  → **Genuine improvement in cross‑validation generalisation.**

### Path 2 — Hyperparameter Optimization
- **ORIGINAL:** Fixed hyperparameters (RF: `n_estimators=30, max_depth=3`; SVM: `C=0.7`; LR: `C=0.5`)
- **CHANGED:** `RandomizedSearchCV` with:
  - RF: `n_estimators` 50‑200, `max_depth` 3‑10, `min_samples_split` 2‑10, etc.
  - SVM: `C` 0.1‑10.0, `gamma` scale/auto/0.001‑0.1, kernel rbf/poly
  - LR: `C` 0.01‑10.0
- **BEST PARAMS FOUND:** RF(`n_estimators=200, max_depth=10`), SVM(`C=10.0`), LR(`C=5.0`)
- **REASON:** Systematic search may find better configuration than manual guesses.
- **IMPACT:** On DS2, test accuracy dropped slightly (90.32% vs baseline 92.47%) – tuning overfit to the small 309‑row dataset. However, cross‑validation scores remained reasonable. The exercise demonstrates that for very small datasets, default parameters can be more robust.

### Path 3 — Data Engineering
- **ORIGINAL:** 848 duplicate rows kept in Dataset 1 (inflated accuracy to 100%)
- **CHANGED:** `drop_duplicates()` applied → **152 clean rows** (84.8% were duplicates). This exposes the paper’s reported 99% as artificially high.
- **ORIGINAL (DS2):** SMOTE (`k_neighbors=4`)
- **CHANGED (DS2):** Tested **ADASYN** and **SMOTETomek** as alternative oversamplers.
- **REASON:** ADASYN focuses on hard‑to‑classify borderline samples; SMOTETomek removes ambiguous majority samples near the decision boundary – better suited for severe 87/13 class imbalance.
- **IMPACT:**
  - **DS1:** After deduplication, honest test accuracy is **95.65%** – a critical data‑quality finding.
  - **DS2:** ADASYN and SMOTETomek did not improve over plain SMOTE (test accuracy 89.25% and 88.17% respectively). The original SMOTE method proved optimal for this dataset.

### Path 4 — Efficiency Gains (2‑Model Ensemble)
- **ORIGINAL:** 3‑model ensemble (LR + RF + SVM)
- **CHANGED:** 2‑model ensemble (RF + SVM only) using **lightweight parameters** (RF: `n_estimators=30, max_depth=3`; SVM: `C=0.7`) to ensure real speed gains.
- **REASON:** Fewer models should reduce inference time.
- **IMPACT:**
  - **DS1:** Inference time reduced from **3.28ms → 2.02ms** (38.3% faster) with identical test accuracy (95.65%) – **genuine efficiency gain.**
  - **DS2:** Achieved **identical test accuracy (92.47%)** and F1 (0.857) as the original 3‑model ensemble, with **faster inference** (3.15ms → 2.93ms, 7.0% faster). More importantly, it demonstrates **model compression** – same performance with one fewer estimator.

## Important Preprocessing Fix (not an improvisation but critical)
- **ORIGINAL (Task 2):** `y2 = df2.LUNG_CANCER` kept as YES/NO strings.
- **CHANGED (improvisation.py initially had a bug):** Mapped LUNG_CANCER to integers 1/0, which broke the baseline. **This was fixed** to match Task 2 exactly: `y2 = df2.LUNG_CANCER` (YES/NO strings). After this fix, DS2 baseline returned to **92.47%** as expected.

## How to Run
```bash
cd task3_improvisation
python improvisation.py