#!/usr/bin/env python3
"""
DS3000 Project - Group 5 - Raspberry Pi deployment (Speed-Dating match prediction)

Usage:
    python3 pi_inference.py <checkpoint.npz> <data_file.xlsx | data_file.csv>

What it does (all printed to the terminal):
  1. Loads the data file and rebuilds the SAME train / validation / test split as the notebook
     (same seed, same date-pair grouping), so the test set is never used for fitting.
  2. Fits the preprocessing (imputer, scaler, one-hot encoder) on the TRAINING rows only.
  3. Loads the trained XGBoost model stored in the checkpoint (nothing is trained on the Pi).
  4. Predicts the test set and prints accuracy, other metrics, inference time and predictions.

Packages needed on the Pi:  pip3 install numpy pandas scikit-learn xgboost openpyxl
"""
import sys
import time
import platform

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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
          "| pandas", pd.__version__, "| scikit-learn", sklearn.__version__,
          "| xgboost", xgb.__version__)

    # ---- 1. Load the checkpoint -----------------------------------------------------------
    ck = np.load(checkpoint_file)
    SEED = int(ck["seed"])
    THRESHOLD = float(ck["threshold"])
    numerical = [str(c) for c in ck["numerical"]]
    categorical = [str(c) for c in ck["categorical"]]
    all_numeric = [str(c) for c in ck["all_numeric"]]
    all_categorical = [str(c) for c in ck["all_categorical"]]
    print(f"Checkpoint   : {checkpoint_file} | seed = {SEED} | threshold = {THRESHOLD}")

    booster = xgb.Booster()
    booster.load_model(bytearray(ck["booster_json"].tobytes()))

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
    assert not set(pair_id[train_pos]) & set(pair_id[test_pos]), "date pair shared by train and test"
    same_split = np.array_equal(np.sort(test_pos), np.sort(ck["test_positions"]))
    print(f"Split        : train {len(train_pos)} / validation {len(val_pos)} / test {len(test_pos)}"
          f" | identical to notebook test split: {same_split}")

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
    X_test_ready = prepare.transform(X_test)
    prep_time = time.perf_counter() - start

    matrix = xgb.DMatrix(X_test_ready)
    model_times = []
    for _ in range(10):                                         # repeat for a stable timing
        start = time.perf_counter()
        probs = booster.predict(matrix)
        model_times.append(time.perf_counter() - start)
    model_time = float(np.median(model_times))

    single = []                                                 # one row at a time (live use)
    for i in range(min(100, X_test_ready.shape[0])):
        start = time.perf_counter()
        booster.predict(xgb.DMatrix(X_test_ready[i:i + 1]))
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
    print(f"XGBoost predict, whole test set: {model_time * 1000:.1f} ms (median of 10 runs)")
    print(f"Per-row latency, batch         : {(prep_time + model_time) / len(y_true) * 1000:.3f} ms/row")
    print(f"Per-row latency, one at a time : {np.mean(single) * 1000:.3f} ms/row (model only, mean of {len(single)})")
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

    if "notebook_test_probs" in ck.files:
        notebook_probs = ck["notebook_test_probs"]
        same_order = np.array_equal(np.sort(test_pos), np.sort(ck["test_positions"]))
        if same_order and len(notebook_probs) == len(probs):
            print("\n--- AGREEMENT WITH THE NOTEBOOK (PC) ---")
            print(f"Largest probability difference : {np.max(np.abs(notebook_probs - probs)):.2e}")
            print(f"Identical class predictions    : "
                  f"{np.mean((notebook_probs >= THRESHOLD).astype(int) == pred) * 100:.2f}%")

    pd.DataFrame({"row": X_test.index, "probability": probs, "prediction": pred, "actual": y_true}
                 ).to_csv("pi_test_predictions.csv", index=False)
    print("\nAll test predictions saved to pi_test_predictions.csv")


if __name__ == "__main__":
    main()
