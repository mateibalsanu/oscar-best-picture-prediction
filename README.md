# Predicting Academy Award Best Picture Winners

**Project Advanced Math — Vrije Universiteit Brussel (VUB)**  
**Live Project Website:** [https://mateibalsanu.github.io/oscar-best-picture-prediction/](https://mateibalsanu.github.io/oscar-best-picture-prediction/)

---

## 1. Research Question
*To what extent can strictly pre-ceremony Academy Award nomination signals—total nominations and nominations in key guild-aligned categories (Directing, Film Editing, Screenplay, and Acting)—predict which Best Picture nominee wins the Oscar?*

## 2. Dataset & Feature Engineering
Using the Kaggle dataset *The Oscar Award, 1927–2026* (`full_data.csv`), records are filtered to modern-era ceremonies (**1970–2026**, spanning **56 ceremonies**) and aggregated at the `(year, film)` level for all Best Picture nominees. Five strictly pre-ceremony features are constructed per film:
* `total_noms`: Total Oscar nominations received by the film in that ceremony.
* `director_nom`: Binary indicator (`1` if nominated for Best Directing, `0` otherwise).
* `editing_nom`: Binary indicator (`1` if nominated for Best Film Editing, `0` otherwise).
* `screenplay_nom`: Binary indicator (`1` if nominated for Original or Adapted Screenplay, `0` otherwise).
* `acting_noms`: Count of Lead and Supporting Actor/Actress nominations.

## 3. Methodology
To prevent temporal and within-ceremony data leakage, models are evaluated using **Leave-One-Year-Out Cross-Validation (LOYO-CV)**—predicting each ceremony year $t$ from a model trained strictly on the remaining 55 ceremonies:
1. **Logistic Regression:** Standardized features (`StandardScaler`) with L2 regularization (`LogisticRegression`), evaluated via out-of-sample within-year winner selection accuracy (`argmax` predicted probability per ceremony) and ROC-AUC, alongside standardized log-odds coefficients ($\beta$) and odds ratios ($e^\beta$).
2. **CART Decision Tree Classifier:** Depth-constrained classification tree (`criterion='gini'`, `max_depth=3`, `min_samples_leaf=8`) evaluated under the same LOYO-CV split to compare non-linear threshold rules against smooth additive log-odds.

## 4. Empirical Results (1970–2026, 56 Ceremonies)

### Model Performance Comparison
| Model | Within-Year Winner Accuracy | Out-of-Sample ROC-AUC |
| :--- | :---: | :---: |
| **Logistic Regression** | **31 / 56 (55.4%)** | **0.807** |
| **CART Decision Tree (Gini, depth = 3)** | 20 / 56 (35.7%) | 0.705 |

### Standardized Logistic Regression Coefficients
| Feature | Standardized $\beta$ | Odds Ratio $e^\beta$ | Interpretation |
| :--- | :---: | :---: | :--- |
| `editing_nom` | +0.752 | **2.121** | Strongest binary indicator; reflects broad technical branch support |
| `screenplay_nom` | +0.716 | **2.047** | Second-strongest driver; captures narrative consensus |
| `total_noms` | +0.570 | **1.768** | Overall Academy momentum across branches |
| `director_nom` | +0.379 | **1.460** | Positive conditional effect after controlling for total/editing/writing |
| `acting_noms` | +0.207 | **1.230** | Modest incremental lift per acting nomination |

## 5. Repository Structure
* `index.html` — GitHub Pages project website presenting findings and embedded figures.
* `analysis.py` — End-to-end Python pipeline for feature engineering, LOYO-CV evaluation, and PDF plot generation.
* `full_data.csv` — Historical Academy Awards dataset (1927–2026).
* `fig1_logistic_and_roc.pdf` — Standardized logistic regression weights and LOYO-CV ROC curves.
* `fig2_decision_tree.pdf` — Fitted CART Decision Tree structure (`max_depth=3`).
