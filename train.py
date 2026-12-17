"""Churn project. Step numbers match the 18-step ML flow."""
import json, joblib, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import *
from sklearn.inspection import permutation_importance
from features import add_features

R = Path("reports"); R.mkdir(exist_ok=True)
def save(name): plt.tight_layout(); plt.savefig(R/f"{name}.png", dpi=110); plt.close()

# 1-3 Import, load, understand
df = pd.read_csv("data/telco_raw.csv")
print(df.shape); df.info(); print(df.describe(include="all").T)
# 4 Clean + export
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
blank = int(df.TotalCharges.isna().sum())
df.loc[df.tenure == 0, "TotalCharges"] = 0      # new customers: not billed yet
df = df.drop(columns="customerID")
dups = int(df.duplicated().sum())               # kept: different customers, same profile
df = df.replace({"No internet service": "No", "No phone service": "No"})
df["SeniorCitizen"] = df.SeniorCitizen.map({0: "No", 1: "Yes"})
df.to_csv("data/telco_clean.csv", index=False)

# EDA
num = ["tenure", "MonthlyCharges", "TotalCharges"]
cat = [c for c in df.columns if c not in num + ["Churn"]]
df.Churn.value_counts().plot.bar(title="Class balance"); save("eda_1_target")
fig, ax = plt.subplots(2, 3, figsize=(12, 6))
for i, c in enumerate(num):
    sns.histplot(df, x=c, hue="Churn", ax=ax[0, i]); sns.boxplot(df, x="Churn", y=c, ax=ax[1, i])
save("eda_2_numeric")
fig, ax = plt.subplots(4, 4, figsize=(15, 12))
for a, c in zip(ax.flat, cat):
    df.Churn.eq("Yes").groupby(df[c]).mean().plot.barh(ax=a, title=f"Churn rate: {c}")
save("eda_3_categorical")
sns.heatmap(df[num].assign(Churn=df.Churn.eq("Yes")).corr(), annot=True, cmap="coolwarm"); save("eda_4_correlation")
q1, q3 = df[num].quantile(.25), df[num].quantile(.75)
outliers = ((df[num] < q1-1.5*(q3-q1)) | (df[num] > q3+1.5*(q3-q1))).sum().to_dict()
rates = {c: df.Churn.eq("Yes").groupby(df[c]).mean().round(3).to_dict() for c in ["Contract","InternetService","PaymentMethod","TechSupport"]}

# 5-6 X, y, split
X, y = df.drop(columns="Churn"), df.Churn.eq("Yes").astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)

# 7 Preprocessing inside a pipeline (no leakage)
new_num = num + ["avg_monthly_spend", "n_services"]
def pipe(model):
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), new_num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(drop="if_binary", handle_unknown="ignore"))]), cat)])
    return Pipeline([("fe", FunctionTransformer(add_features)), ("prep", prep), ("model", model)])

cv = StratifiedKFold(5, shuffle=True, random_state=42)
score = lambda m: float(cross_val_score(m, Xtr, ytr, cv=cv, scoring="accuracy").mean())
# 8-11 Baselines
base = {"Dummy": DummyClassifier(strategy="prior"),
 "Logistic Regression": LogisticRegression(max_iter=3000),
 "Decision Tree": DecisionTreeClassifier(random_state=42),
 "Random Forest": RandomForestClassifier(random_state=42),
 "Gradient Boosting": GradientBoostingClassifier(random_state=42)}
results = {n: {"baseline_cv": score(pipe(m)), "train_acc": float(accuracy_score(ytr, pipe(m).fit(Xtr, ytr).predict(Xtr)))} for n, m in base.items()}

# 14a Dedicated tuning FIRST (on training data only)
Z = pipe(None)[:-1].fit_transform(Xtr, ytr)
lr = LogisticRegressionCV(Cs=20, cv=cv, scoring="accuracy", max_iter=3000).fit(Z, ytr)
C = float(np.ravel(lr.C_)[0])
alphas = DecisionTreeClassifier(random_state=42).cost_complexity_pruning_path(Z, ytr).ccp_alphas
alphas = np.unique(np.quantile(alphas[:-1], np.linspace(.5, 1, 30)).clip(0))
alpha = float(max(alphas, key=lambda a: cross_val_score(DecisionTreeClassifier(ccp_alpha=a, random_state=42), Z, ytr, cv=cv, scoring="accuracy").mean()))
oob = {(l, f): RandomForestClassifier(300, min_samples_leaf=l, max_features=f, oob_score=True, random_state=42, n_jobs=-1).fit(Z, ytr).oob_score_ for l in [1,5,10,20] for f in ["sqrt", .5]}
leaf, feat = max(oob, key=oob.get)
gb = GradientBoostingClassifier(n_estimators=1000, learning_rate=.03, max_depth=3, n_iter_no_change=20, validation_fraction=.15, random_state=42).fit(Z, ytr)
trees = int(gb.n_estimators_)
dedicated = {
 "Logistic Regression": (LogisticRegression(C=C, max_iter=3000), {"model__C": np.logspace(-3, 2, 40), "model__class_weight": [None, "balanced"]}),
 "Decision Tree": (DecisionTreeClassifier(ccp_alpha=alpha, random_state=42), {"model__max_depth": [3,4,5,6,8,None], "model__min_samples_leaf": [1,10,25,50,100]}),
 "Random Forest": (RandomForestClassifier(300, min_samples_leaf=leaf, max_features=feat, random_state=42), {"model__n_estimators": [200,400], "model__max_depth": [6,10,None], "model__min_samples_leaf": [1,5,10,20]}),
 "Gradient Boosting": (GradientBoostingClassifier(n_estimators=trees, learning_rate=.03, random_state=42), {"model__n_estimators": [100,200,trees,400], "model__learning_rate": [.01,.03,.05,.1], "model__max_depth": [2,3,4], "model__subsample": [.7,.85,1.0]})}
# 14b then randomized search + cross validation
final = {}
for n, (m, grid) in dedicated.items():
    results[n]["dedicated_cv"] = score(pipe(m))
    s = RandomizedSearchCV(pipe(m), grid, n_iter=15, cv=cv, scoring="accuracy", random_state=42, n_jobs=-1).fit(Xtr, ytr)
    keep_search = s.best_score_ > results[n]["dedicated_cv"]
    final[n] = s.best_estimator_ if keep_search else pipe(m)
    results[n].update(search_cv=float(s.best_score_), final_cv=max(float(s.best_score_), results[n]["dedicated_cv"]), params={k: str(v) for k, v in s.best_params_.items()})

# 15 Choose by CV (never by test), threshold from out-of-fold predictions, retrain
best = max(final, key=lambda n: results[n]["final_cv"])
oof = cross_val_predict(final[best], Xtr, ytr, cv=cv, method="predict_proba")[:,1]
thr = float(max(np.arange(.15, .66, .01), key=lambda t: f1_score(ytr, oof >= t)))
for n in final: final[n].fit(Xtr, ytr)
model = final[best]
# 16 Evaluate
def metrics(p, t): 
    h = p >= t
    return dict(accuracy=accuracy_score(yte,h), precision=precision_score(yte,h), recall=recall_score(yte,h))
for n in final: results[n]["test"] = metrics(final[n].predict_proba(Xte)[:,1], .5)
p = model.predict_proba(Xte)[:,1]
ConfusionMatrixDisplay.from_predictions(yte, p >= thr); save("eval_confusion")
PrecisionRecallDisplay.from_predictions(yte, p); save("eval_pr")
imp = permutation_importance(model, Xte, yte, scoring="accuracy", n_repeats=5, random_state=42)
imp = pd.Series(imp.importances_mean, X.columns).sort_values()
imp.tail(10).plot.barh(title="Permutation importance"); save("eval_importance")
# 11-13 Error analysis + assumptions
err = Xte.assign(err=((p >= thr).astype(int) != yte))
errors = err.groupby("Contract").err.mean().round(3).to_dict()
C_ = np.corrcoef(Xtr[num].fillna(0).T); vif = dict(zip(num, np.diag(np.linalg.inv(C_)).round(2).tolist()))

joblib.dump({"model": model, "threshold": thr}, "model.joblib", compress=3)  # 17
json.dump(dict(best=best, threshold=thr, results=results, test=metrics(p, thr), test_default=metrics(p, .5),
  confusion=confusion_matrix(yte, p >= thr).tolist(), blank=blank, dups=dups, outliers=outliers, rates=rates, vif=vif, errors=errors,
  top=imp.tail(5).index[::-1].tolist(), dedicated=dict(C=C, ccp_alpha=alpha, rf_leaf=leaf, rf_features=str(feat), gb_trees=trees)),
  open(R/"metrics.json", "w"), indent=1)
