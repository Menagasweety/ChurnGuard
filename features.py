SERVICES = ["PhoneService","MultipleLines","OnlineSecurity","OnlineBackup","DeviceProtection","TechSupport","StreamingTV","StreamingMovies"]

def add_features(X):
    X = X.copy()
    X["avg_monthly_spend"] = X["TotalCharges"] / X["tenure"].clip(lower=1)
    X["n_services"] = (X[SERVICES] == "Yes").sum(axis=1)
    return X
