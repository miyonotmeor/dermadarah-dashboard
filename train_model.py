"""Train the DermaDarah classification model (run once:  python train_model.py).

Question the model answers: "Has this person ever donated blood?"  (ever_donated = Yes / No)

Steps (CSC649 Data Modeling Modules 2-4 + SMOTE):
  1. Load the survey data and pick the input questions (no data leakage).
  2. Split 80% train / 20% test (stratified).
  3. Module 2: one-hot encode text answers, scale numbers, compare classification algorithms.
  4. Balance the TRAINING data with SMOTE (only inside training, never on the test set).
  5. Module 3: 5-fold cross-validation for every model, then GridSearchCV to tune the best one.
  6. Module 4: feature selection (correlation filter + Random Forest importance) to check
     whether fewer questions give the same or better result.
  7. Final test on the untouched 20% test set, then save the model with joblib (Module 7).
"""
import json
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             make_scorer, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from smote_utils import SMOTEClassifier, smote

warnings.filterwarnings("ignore")
DATA = "blood_survey_2026-11-18_analysis.csv"
TARGET = "ever_donated"
NUMERIC = ["age", "weight_kg", "sleep_hours", "meds_days_per_month", "willingness"]
CATEGORICAL = ["gender", "state", "category", "blood_type", "tattoo_12m"]
# Left out on purpose (data leakage): times_donated, last_location, last_type, last_result and
# months_since_last are only answered by people who HAVE donated, so they give the answer away.
SEED = 42

# ---------------------------------------------------------------- 1. data
df = pd.read_csv(DATA)
X = df[NUMERIC + CATEGORICAL]
y = df[TARGET]
print(f"Data: {len(df)} rows | Yes = {(y == 'Yes').sum()}, No = {(y == 'No').sum()}")

# ---------------------------------------------------------------- 2. split (80 / 20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Train {len(X_train)} rows, test {len(X_test)} rows")


def preprocess(num=NUMERIC, cat=CATEGORICAL):
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ])


# ---------------------------------------------------------------- 3 + 4. compare algorithms (with and without SMOTE)
MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    "SVM": SVC(probability=True, random_state=SEED),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "LDA": LinearDiscriminantAnalysis(),
}
SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "f1_macro": "f1_macro",
    "recall_no": make_scorer(recall_score, pos_label="No"),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def cv_scores(model, smote_on, num=NUMERIC, cat=CATEGORICAL):
    clf = SMOTEClassifier(model, k=5, random_state=SEED) if smote_on else model
    pipe = Pipeline([("prep", preprocess(num, cat)), ("clf", clf)])
    s = cross_validate(pipe, X_train[num + cat], y_train, cv=cv, scoring=SCORING)
    return {m: float(s[f"test_{m}"].mean()) for m in SCORING} | {"accuracy_std": float(s["test_accuracy"].std())}


rows = []
base = cross_validate(Pipeline([("prep", preprocess()), ("clf", DummyClassifier(strategy="most_frequent"))]),
                      X_train, y_train, cv=cv, scoring=SCORING)
rows.append({"model": "Baseline (always 'Yes')", "smote": False} |
            {m: float(base[f"test_{m}"].mean()) for m in SCORING} | {"accuracy_std": float(base["test_accuracy"].std())})
for name, model in MODELS.items():
    for smote_on in (False, True):
        rows.append({"model": name, "smote": smote_on} | cv_scores(model, smote_on))
comp = pd.DataFrame(rows)
print("\n5-fold cross-validation on the training data:")
print(comp.round(3).to_string(index=False))

# Accuracy alone is misleading here: "always Yes" already gets 72% but finds 0 non-donors (Module 2).
# Module 2: F1-score is "essential for imbalanced datasets", so we choose the SMOTE model with the
# best F1 (macro = the average F1 of Yes and No), and use accuracy to break ties.
smote_rows = comp[comp.smote]
best_name = smote_rows.sort_values(["f1_macro", "accuracy"], ascending=False).iloc[0]["model"]
print(f"\nBest model (F1-macro, with SMOTE): {best_name}")

# ---------------------------------------------------------------- 5. Module 3: tune the best model with GridSearchCV
GRIDS = {
    "Logistic Regression": {"clf__estimator__C": [0.01, 0.1, 1, 10]},
    "Decision Tree": {"clf__estimator__max_depth": [3, 5, 8, None], "clf__estimator__min_samples_split": [2, 10, 20],
                      "clf__estimator__criterion": ["gini", "entropy"]},
    "Random Forest": {"clf__estimator__n_estimators": [100, 200], "clf__estimator__max_depth": [None, 5, 10],
                      "clf__estimator__min_samples_leaf": [1, 4]},
    "SVM": {"clf__estimator__C": [0.1, 1, 10], "clf__estimator__kernel": ["rbf", "linear"], "clf__estimator__gamma": ["scale", "auto"]},
    "KNN": {"clf__estimator__n_neighbors": [3, 5, 9, 15, 25], "clf__estimator__weights": ["uniform", "distance"]},
    "Naive Bayes": {"clf__estimator__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]},
    "LDA": {"clf__estimator__solver": ["svd", "lsqr"]},
}


def tune(num, cat):
    pipe = Pipeline([("prep", preprocess(num, cat)), ("clf", SMOTEClassifier(MODELS[best_name], k=5, random_state=SEED))])
    gs = GridSearchCV(pipe, GRIDS[best_name], cv=cv, scoring=SCORING, refit="f1_macro", n_jobs=-1)
    gs.fit(X_train[num + cat], y_train)
    i = gs.best_index_
    res = {m: float(gs.cv_results_[f"mean_test_{m}"][i]) for m in SCORING}
    return gs, res


gs_all, tuned_all = tune(NUMERIC, CATEGORICAL)
print(f"Tuned {best_name}: {gs_all.best_params_}  | CV F1 {tuned_all['f1_macro']:.3f}, balanced accuracy {tuned_all['balanced_accuracy']:.3f}, accuracy {tuned_all['accuracy']:.3f}")

# ---------------------------------------------------------------- 6. Module 4: feature selection
# (a) Filter method: correlation between the numerical answers (drop one of a pair if |r| > 0.90)
corr = X_train[NUMERIC].corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
corr_drop = [c for c in upper.columns if (upper[c] > 0.90).any()]
print(f"Correlation filter: largest |r| = {upper.max().max():.2f} -> drop {corr_drop or 'nothing'}")

# (b) Embedded method: Random Forest importance (one-hot columns added back up to their question)
prep = preprocess().fit(X_train)
Xt = prep.transform(X_train)
Xb, yb = smote(Xt, y_train.to_numpy(), random_state=SEED)
rf = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(Xb, yb)
names = prep.get_feature_names_out()
imp = {}
for n, v in zip(names, rf.feature_importances_):
    col = n.split("__", 1)[1]
    q = next(c for c in NUMERIC + CATEGORICAL if col == c or col.startswith(c + "_"))
    imp[q] = imp.get(q, 0) + float(v)
importance = pd.Series(imp).sort_values(ascending=False)
print("Random Forest importance per question:\n" + importance.round(3).to_string())

# try the top 5 questions only
top = list(importance.index[:5])
gs_top, tuned_top = tune([c for c in NUMERIC if c in top], [c for c in CATEGORICAL if c in top])
print(f"Top-5 questions {top}: CV F1 {tuned_top['f1_macro']:.3f} (all 10: {tuned_all['f1_macro']:.3f})")
use_top = tuned_top["f1_macro"] > tuned_all["f1_macro"] + 0.01
final_gs = gs_top if use_top else gs_all
final_num = [c for c in NUMERIC if c in top] if use_top else NUMERIC
final_cat = [c for c in CATEGORICAL if c in top] if use_top else CATEGORICAL
print("Feature selection result:", "use the top 5 questions" if use_top else "keep all 10 questions (fewer did not help)")

# ---------------------------------------------------------------- 7. final test on the real 20% test set
model = final_gs.best_estimator_
pred = model.predict(X_test[final_num + final_cat])
base_pred = np.full(len(y_test), "Yes")
test = {
    "accuracy": accuracy_score(y_test, pred),
    "balanced_accuracy": balanced_accuracy_score(y_test, pred),
    "f1_macro": f1_score(y_test, pred, average="macro"),
    "recall_no": recall_score(y_test, pred, pos_label="No"),
    "recall_yes": recall_score(y_test, pred, pos_label="Yes"),
    "precision_no": precision_score(y_test, pred, pos_label="No", zero_division=0),
    "precision_yes": precision_score(y_test, pred, pos_label="Yes", zero_division=0),
    "baseline_accuracy": accuracy_score(y_test, base_pred),
    "baseline_recall_no": recall_score(y_test, base_pred, pos_label="No"),
}
cm = confusion_matrix(y_test, pred, labels=["Yes", "No"])
print("\nTEST SET (real data only, never seen by the model):")
for k, v in test.items():
    print(f"  {k:18s} {v * 100:5.1f}%")
print("Confusion matrix (rows = actual Yes/No, columns = predicted Yes/No):\n", cm)

# the model without SMOTE, for the comparison box in the dashboard
plain = Pipeline([("prep", preprocess(final_num, final_cat)), ("clf", MODELS[best_name])]).fit(X_train[final_num + final_cat], y_train)
plain_pred = plain.predict(X_test[final_num + final_cat])

# refit on ALL training rows is already done by GridSearchCV (refit=True); save
joblib.dump(model, "donor_model.joblib")
info = {
    "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "data": DATA, "rows": int(len(df)), "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
    "class_counts": {k: int(v) for k, v in y.value_counts().items()},
    "train_counts_before_smote": {k: int(v) for k, v in y_train.value_counts().items()},
    "train_counts_after_smote": {k: int(v) for k, v in pd.Series(yb).value_counts().items()},
    "numeric": final_num, "categorical": final_cat,
    "all_numeric": NUMERIC, "all_categorical": CATEGORICAL,
    "options": {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL},
    "ranges": {c: [float(df[c].min()), float(df[c].max()), float(df[c].median())] for c in NUMERIC},
    "best_model": best_name, "selected_by": "F1-macro (cross-validation, with SMOTE)", "best_params": {k.replace("clf__estimator__", ""): (v if not isinstance(v, (np.generic,)) else v.item()) for k, v in final_gs.best_params_.items()},
    "used_top_features": bool(use_top), "top_features": top,
    "importance": importance.round(4).to_dict(), "corr_max": float(upper.max().max()), "corr_drop": corr_drop,
    "cv_comparison": comp.round(4).to_dict(orient="records"),
    "cv_tuned": tuned_top if use_top else tuned_all,
    "test": {k: round(float(v), 4) for k, v in test.items()},
    "test_without_smote": {"accuracy": round(float(accuracy_score(y_test, plain_pred)), 4),
                           "balanced_accuracy": round(float(balanced_accuracy_score(y_test, plain_pred)), 4),
                           "recall_no": round(float(recall_score(y_test, plain_pred, pos_label="No")), 4)},
    "confusion_matrix": cm.tolist(),
}
json.dump(info, open("model_info.json", "w"), indent=2)
print("\nSaved donor_model.joblib and model_info.json")
