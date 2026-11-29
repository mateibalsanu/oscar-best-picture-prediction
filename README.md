# Predicting Academy Award Best Picture Winners

**Project Advanced Math — Vrije Universiteit Brussel (VUB)**  
**Live Website:** *(Coming soon — GitHub Pages URL will be added upon deployment)*

## 1. Research Question
To what extent can we predict the Academy Award for **Best Picture** using strictly pre-ceremony nomination signals—specifically total Oscar nominations, Best Director, Best Film Editing, Best Screenplay, and Best Acting nominations?

## 2. Dataset
* **Source:** *The Oscar Award, 1927 - 2026* (`full_data.csv`) via Kaggle (`unanimad/the-oscar-award`).
* **Unit of Observation:** Individual Best Picture nominees per ceremony year.
* **Target Variable ($Y_{i,t}$):** Binary indicator equal to `1` if film $i$ won Best Picture in ceremony year $t$, and `0` otherwise.

## 3. Methodology (Two Distinct Analyses)
1. **Logistic Regression:** Estimate the linear log-odds of winning Best Picture from pre-ceremony nomination features, interpret marginal effects via odds ratios ($e^\beta$), and evaluate out-of-sample within-year winner prediction accuracy via Leave-One-Year-Out cross-validation.
2. **Decision Tree Classifier (CART):** Fit a depth-constrained Decision Tree (using Gini impurity) to uncover non-linear interaction rules (e.g., combining Best Director nomination status with high total nominations) and compare its ROC-AUC and out-of-sample classification accuracy directly against Logistic Regression.

## 4. Repository Structure
* `README.md`: Project overview, methodology, findings, and live website link.
* `full_data.csv`: Raw Academy Awards dataset (1927–2026).
* `analysis.ipynb`: Python code for data cleaning, modeling, and figure generation *(to be added)*.
* `figures/`: Exported high-resolution PDF figures *(to be added)*.
* `index.html` & `style.css`: Source files for the project website *(to be added)*.

## 5. Main Findings
*(To be populated after running the Python models.)*
