# Predicting Mutual Matches in Speed-Dating Using Machine Learning

**Course:** DS3000A – Introduction to Machine Learning  
**Institution:** Western University  
**Group:** 05  
**Dataset:** 35

## Group Members

- Monilolaoluwa Aderibigbe
- Emily Wu
- Yuezhuo Xie

## Project Description

This project investigates whether machine learning can predict mutual matches following speed-dating interactions using participant characteristics, preferences and partner evaluations.

Traditional classifiers, tree-based ensembles and neural networks are compared under consistent data partitioning, preprocessing and evaluation conditions. Additional analyses include hyperparameter optimisation, clustering, dimensionality reduction, uncertainty, fairness and robustness testing.

## Dataset

- **Dataset:** SpeedDating
- **Source:** OpenML
- **OpenML Dataset ID:** 40536
- **Dataset URL:** https://www.openml.org/d/40536
- **File:** `speeddating.arff`
- **Observations:** 8,378
- **Columns:** 123
- **Task:** Binary classification
- **Target variable:** `match`

A mutual match occurs when both participants express interest in meeting again.

## Environment Setup

The project was tested using Python 3.12.14. All required Python dependencies and their versions are provided in `requirements.txt`.

Install the dependencies using:

```bash
python -m pip install -r requirements.txt
```

## Execution Instructions

1. Clone or download this repository.
2. Install the required dependencies.
3. Ensure `speeddating.arff` is located in the root directory alongside the notebook.
4. Open `DS3000_Project_Group05.ipynb` using a compatible Jupyter notebook environment.
5. Restart the kernel and execute all cells sequentially from top to bottom.
6. Review the generated figures, tables and experimental results.
7. Verify successful execution of the final smoke test.

**Expected runtime:** Approximately 1.58 minutes (94.87 seconds)
on the development computer, excluding optional Raspberry Pi
deployment. Runtime may vary depending on hardware.

## Evaluation Protocol

- Training observations: 5,026
- Validation observations: 1,676
- Test observations: 1,676
- Random seed: 42
- Primary evaluation metric: Average precision (labelled PR-AUC in the notebook)

Model selection and threshold optimisation are conducted using validation data, while the test set is reserved for final evaluation.

## Final Results

XGBoost was selected as the final model based on validation performance.

| Metric | Result |
|---|---:|
| Test Average Precision | 0.5856 |
| Majority-Class Baseline Average Precision | 0.1647 |
| Selected Classification Threshold | 0.40 |
| Test Recall | 0.4275 |
| Test F1-Score | 0.5119 |

## Reproducibility

The notebook contains the complete modelling pipeline, saved data partition indices, experimental results and figure-generation code. Model checkpoints and configuration files support reproducibility.

The `pi_deploy/` directory contains supplementary Raspberry Pi deployment files.

**Recorded project commit:** eb34d559b96e282b1d861cfdefb667ac176836bb
