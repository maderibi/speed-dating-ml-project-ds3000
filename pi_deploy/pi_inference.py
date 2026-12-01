#!/usr/bin/env python3
"""
DS3000 Project - Group 5 - Raspberry Pi deployment (Speed-Dating match prediction)

Usage:
    python3 pi_inference.py <checkpoint.npz> <data_file.xlsx | data_file.csv>

Same idea as Lab 7: the trained model is stored in an .npz file and run with NumPy only
(XGBoost is NOT needed on the Pi). The script:
  1. loads the data and rebuilds the SAME train / validation / test split as the notebook
     (same seed, same date-pair grouping), so the test set is never used for fitting;
  2. fits the preprocessing (imputer, scaler, one-hot encoder) on the TRAINING rows only;
  3. runs the stored trees on the test rows and prints accuracy, inference time and predictions.

Install on the Pi (same style as Lab 7):
    sudo apt install -y python3-numpy python3-pandas python3-sklearn python3-openpyxl
"""
import sys
import time
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --- numpy tree ensemble (start) -------------------------------------------------------------
def tree_ensemble_probability(X, left, right, feature, value, default_left, intercept, zero_is_missing):
    """Probability of a match from the stored boosted trees (forward pass with NumPy only).

    Every tree is a table: for each node the left child, right child, the feature to test and the
    split value (for a leaf, `value` is the leaf score). A row goes left if feature < split value.
    Missing values follow the stored default direction. When the model was trained on a sparse
    matrix, zeros count as missing (that is how XGBoost reads sparse input).
    """
    X = np.asarray(X, dtype=np.float32)
    rows = np.arange(X.shape[0])
    margin = np.full(X.shape[0], intercept, dtype=np.float64)
    for t in range(left.shape[0]):                       # one pass per tree
        node = np.zeros(X.shape[0], dtype=np.int64)      # every row starts at the root
        for _ in range(left.shape[1]):                   # walk down (stops at the leaves)
            is_leaf = left[t, node] == -1
            if is_leaf.all():
                break
            x = X[rows, feature[t, node]]
            missing = np.isnan(x) | ((x == 0) & zero_is_missing)
            go_left = np.where(missing, default_left[t, node], x < value[t, node])
            next_node = np.where(go_left, left[t, node], right[t, node])
            node = np.where(is_leaf, node, next_node)
        margin += value[t, node]                         # add the leaf score
    return 1.0 / (1.0 + np.exp(-margin))                 # logistic function -> probability
# --- numpy tree ensemble (end) ---------------------------------------------------------------


def make_pair_ids(X):
    """Give both rows of the same speed date the same ID (identical to notebook Week 2)."""
    rated_partner = ["attractive_partner", "sincere_partner", "intelligence_partner",
                     "funny_partner", "ambition_partner", "shared_interests_partner"]
    rated_by_partner = ["attractive_o", "sinsere_o", "intelligence_o",
                        "funny_o", "ambitous_o", "shared_interests_o"]
    own_importance = ["attractive_important", "sincere_important", "intellicence_important",
                      "funny_important", "ambtition_important", "shared_interests_important"]
    partner_importance = ["pref_o_attractive", "pref_o_sincere", "pref_o_intelligence",
                          "pref_o_funny", "pref_o_ambitious", "pref_o_shared_interests"]

    def signature(frame, mirrored):
        if mirrored:
            opposite_gender = frame["gender"].replace({"female": "male", "male": "female"})
            parts = pd.concat([frame[["wave"]], opposite_gender,
                               frame[["age_o", "age", "race_o", "race"]],
                               frame[rated_by_partner], frame[rated_partner],
                               frame[partner_importance], frame[own_importance]], axis=1)
        else:
            parts = pd.concat([frame[["wave", "gender", "age", "age_o", "race", "race_o"]],
                               frame[rated_partner], frame[rated_by_partner],
                               frame[own_importance], frame[partner_importance]], axis=1)
        return parts.astype(object).fillna("NA").astype(str).agg("|".join, axis=1)

    as_recorded, mirrored = signature(X, False), signature(X, True)
    key = np.where(as_recorded < mirrored, as_recorded, mirrored)
    pair_id, _ = pd.factorize(key)
    return pair_id


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    checkpoint_file, data_file = sys.argv[1], sys.argv[2]

    print("=" * 66)
    print("DS3000 Group 5 - Raspberry Pi test-set evaluation")
    print("=" * 66)
    print("Device       :", platform.platform(), "|", platform.machine())
    print("Python       :", platform.python_version(), "| numpy", np.__version__,
          "| pandas", pd.__version__, "| scikit-learn", sklearn.__version__)

    # ---- 1. Load the checkpoint -----------------------------------------------------------
    ck = np.load(checkpoint_file)
    SEED = int(ck["seed"])
    THRESHOLD = float(ck["threshold"])
    numerical = [str(c) for c in ck["numerical"]]
    categorical = [str(c) for c in ck["categorical"]]
    all_numeric = [str(c) for c in ck["all_numeric"]]
    all_categorical = [str(c) for c in ck["all_categorical"]]
    tree_args = dict(left=ck["left"], right=ck["right"], feature=ck["feature"], value=ck["value"],
                     default_left=ck["default_left"], intercept=float(ck["intercept"]),
                     zero_is_missing=bool(ck["zero_is_missing"]))
    print(f"Checkpoint   : {checkpoint_file} | seed = {SEED} | threshold = {THRESHOLD} "
          f"| trees = {tree_args['left'].shape[0]}")

    # ---- 2. Load the data and apply the same cleaning as the notebook ---------------------
    if data_file.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(data_file)
    else:
        df = pd.read_csv(data_file)
    df = df.replace("?", np.nan)
    y = pd.to_numeric(df["match"]).astype(int)
    X = df.drop(columns=["match", "decision", "decision_o"])   # remove target leakage
    for c in all_numeric:                                       # keep column types identical
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    for c in all_categorical:
        X[c] = X[c].where(X[c].isna(), X[c].astype(str)).astype(object)
    print("Data         :", df.shape[0], "rows,", df.shape[1], "columns")

    # ---- 3. Same grouped 60/20/20 split with the same seed --------------------------------
    pair_id = make_pair_ids(X)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [hold for _, hold in splitter.split(X, y, groups=pair_id)]
    test_pos, val_pos = folds[0], folds[1]
    train_pos = np.concatenate(folds[2:])
    same_split = np.array_equal(np.sort(test_pos), np.sort(ck["test_positions"]))
    if not same_split:   # a different scikit-learn version can order the folds differently
        print("WARNING: this scikit-learn version produced a different split; "
              "using the split saved in the checkpoint instead.")
        test_pos, train_pos = ck["test_positions"], ck["train_positions"]
    assert not set(pair_id[train_pos]) & set(pair_id[test_pos]), "date pair shared by train and test"
    print(f"Split        : train {len(train_pos)} / test {len(test_pos)}"
          f" | identical to notebook split: {same_split}")

    columns = numerical + categorical
    X_train, X_test, y_test = X.iloc[train_pos][columns], X.iloc[test_pos][columns], y.iloc[test_pos]

    # ---- 4. Preprocessing fitted on TRAINING rows only ------------------------------------
    prepare = ColumnTransformer([
        ("numbers", Pipeline([("fill", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numerical),
        ("categories", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                                 ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)])
    prepare.fit(X_train)

    # ---- 5. Inference on the test set (timed) ---------------------------------------------
    start = time.perf_counter()
    X_ready = prepare.transform(X_test)
    X_ready = X_ready.toarray() if hasattr(X_ready, "toarray") else np.asarray(X_ready)
    prep_time = time.perf_counter() - start

    model_times = []
    for _ in range(10):                                         # repeat for a stable timing
        start = time.perf_counter()
        probs = tree_ensemble_probability(X_ready, **tree_args)
        model_times.append(time.perf_counter() - start)
    model_time = float(np.median(model_times))

    single = []                                                 # one row at a time (live use)
    for i in range(min(100, X_ready.shape[0])):
        start = time.perf_counter()
        tree_ensemble_probability(X_ready[i:i + 1], **tree_args)
        single.append(time.perf_counter() - start)

    # ---- 6. Results -----------------------------------------------------------------------
    y_true = y_test.to_numpy()
    pred = (probs >= THRESHOLD).astype(int)
    pred_default = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()

    print("\n--- TEST-SET RESULTS (n = %d) ---" % len(y_true))
    print(f"Accuracy (threshold {THRESHOLD:.2f})      : {accuracy_score(y_true, pred):.4f}")
    print(f"Accuracy (threshold 0.50)      : {accuracy_score(y_true, pred_default):.4f}")
    print(f"Balanced accuracy              : {balanced_accuracy_score(y_true, pred):.4f}")
    print(f"Precision / Recall / F1        : {precision_score(y_true, pred, zero_division=0):.4f}"
          f" / {recall_score(y_true, pred):.4f} / {f1_score(y_true, pred):.4f}")
    print(f"ROC-AUC / PR-AUC (main metric) : {roc_auc_score(y_true, probs):.4f}"
          f" / {average_precision_score(y_true, probs):.4f}")
    print(f"Confusion matrix  TN={tn}  FP={fp}  FN={fn}  TP={tp}")

    print("\n--- INFERENCE TIME ON THIS DEVICE ---")
    print(f"Preprocessing, whole test set  : {prep_time * 1000:.1f} ms")
    print(f"Tree model, whole test set     : {model_time * 1000:.1f} ms (median of 10 runs)")
    print(f"Time per row, batch            : {(prep_time + model_time) / len(y_true) * 1000:.3f} ms/row")
    print(f"Time per row, one at a time    : {np.mean(single) * 1000:.3f} ms/row (model only, mean of {len(single)})")
    try:
        import resource
        print(f"Peak memory                    : {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB")
    except ImportError:
        pass

    print("\n--- FIRST 10 TEST PREDICTIONS ---")
    table = pd.DataFrame({"row": X_test.index[:10], "P(match)": probs[:10].round(4),
                          "prediction": np.where(pred[:10] == 1, "match", "no match"),
                          "actual": np.where(y_true[:10] == 1, "match", "no match")})
    print(table.to_string(index=False))

    notebook_probs = ck["notebook_test_probs"]
    if len(notebook_probs) == len(probs):
        print("\n--- AGREEMENT WITH THE NOTEBOOK (PC) ---")
        print(f"Largest probability difference : {np.max(np.abs(notebook_probs - probs)):.2e}")
        print(f"Identical class predictions    : "
              f"{np.mean((notebook_probs >= THRESHOLD).astype(int) == pred) * 100:.2f}%")

    pd.DataFrame({"row": X_test.index, "probability": probs, "prediction": pred, "actual": y_true}
                 ).to_csv("pi_test_predictions.csv", index=False)
    print("\nAll test predictions saved to pi_test_predictions.csv")


if __name__ == "__main__":
    main()
