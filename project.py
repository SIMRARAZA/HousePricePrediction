print("=============== Lahore / Pakistan House Price Estimator ================")
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "zameen.csv")

# 1 Marla = 272.25 sq ft, 1 Kanal = 20 Marla
SQFT = {"marla": 272.25, "kanal": 5445.0, "sq. yd.": 9.0, "sqyd": 9.0, "sq. ft.": 1.0, "sqft": 1.0}


# ==============================
# Data loading + cleaning
# ==============================
def _area_to_sqft(df):
    """Different Zameen CSVs me area alag format me hoti hai - sab ko sq ft bana do."""
    cols = {c.lower(): c for c in df.columns}

    if "total_area" in cols:                       # already numeric (sq ft)
        return pd.to_numeric(df[cols["total_area"]], errors="coerce")

    if "area size" in cols and "area type" in cols:  # e.g. 10 + Marla
        size = pd.to_numeric(df[cols["area size"]], errors="coerce")
        unit = df[cols["area type"]].astype(str).str.lower().map(SQFT)
        return size * unit

    if "area" in cols:                             # e.g. "10 Marla" ya numeric
        a = df[cols["area"]]
        if pd.api.types.is_numeric_dtype(a):
            return a
        parts = a.astype(str).str.extract(r"([\d\.]+)\s*([A-Za-z\. ]+)")
        return pd.to_numeric(parts[0], errors="coerce") * parts[1].str.strip().str.lower().map(SQFT)

    raise ValueError("CSV me area ka column nahi mila")


def load_data(path=DATA_PATH):
    raw = pd.read_csv(path)
    raw.columns = [c.strip() for c in raw.columns]
    low = {c.lower(): c for c in raw.columns}

    def pick(*names):
        for n in names:
            if n in low:
                return raw[low[n]]
        return pd.Series(np.nan, index=raw.index)

    df = pd.DataFrame({
        "price": pd.to_numeric(pick("price"), errors="coerce"),
        "space": _area_to_sqft(raw),
        "bedroom": pd.to_numeric(pick("bedrooms", "bedroom"), errors="coerce"),
        "bathroom": pd.to_numeric(pick("baths", "bathrooms", "bathroom"), errors="coerce"),
        "latitude": pd.to_numeric(pick("latitude"), errors="coerce"),
        "longitude": pd.to_numeric(pick("longitude"), errors="coerce"),
        "city": pick("city").astype(str).str.strip(),
        "location": pick("location").astype(str).str.strip(),
        "property_type": pick("property_type", "type").astype(str).str.strip(),
        "purpose": pick("purpose").astype(str).str.strip(),
    })

    # galat coordinates hatao (Pakistan ke bahar wale), baad me location ke median se bhar jayenge
    df.loc[~df["latitude"].between(23, 37), "latitude"] = np.nan
    df.loc[~df["longitude"].between(60, 78), "longitude"] = np.nan

    # sirf sale wali listings (rent ki price alag scale hoti hai)
    if df["purpose"].str.lower().str.contains("sale").any():
        df = df[df["purpose"].str.lower().str.contains("sale")]

    # "DHA Defence, Lahore" jesi location me se pehla hissa rakho
    df["location"] = df["location"].str.split(",").str[0].str.strip()

    df = df.dropna(subset=["price", "space", "city", "location"])
    df = df[(df["price"] > 0) & (df["space"] > 0)]

    # outliers hatao (har city ke andar 1% - 99% price)
    lo = df.groupby("city")["price"].transform(lambda s: s.quantile(0.01))
    hi = df.groupby("city")["price"].transform(lambda s: s.quantile(0.99))
    df = df[(df["price"] >= lo) & (df["price"] <= hi)]
    df = df[df["space"] < df["space"].quantile(0.995)]

    # chhoti locations (< 15 listings) ko "Other" bana do
    counts = df.groupby(["city", "location"])["location"].transform("count")
    df.loc[counts < 15, "location"] = "Other"

    # latitude/longitude user se nahi poochni: location ka median khud nikal lo
    for c in ["latitude", "longitude"]:
        df[c] = df[c].fillna(df.groupby(["city", "location"])[c].transform("median"))

    return df.reset_index(drop=True)


# ==============================
# Features
# ==============================
numeric_features = ["space", "bedroom", "bathroom", "latitude", "longitude"]
categorical_features = ["city", "location", "property_type"]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


def _log_target(model):
    # price bohat skewed hoti hai, is liye log me train karte hain
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def evaluate(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2 Score": r2_score(y_true, y_pred),
    }


# ==============================
# Training (Linear Regression + Random Forest)
# ==============================
def train_models(data):
    X = data.drop(columns=["price", "purpose"])
    y = data["price"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ---- Linear Regression
    linear_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", _log_target(LinearRegression()))
    ])
    linear_model.fit(X_train, y_train)
    linear_pred = linear_model.predict(X_test)
    linear_scores = evaluate(y_test, linear_pred)

    # ---- Random Forest (RandomizedSearchCV)
    # Tez karne ke liye: search sirf 15,000 rows ke sample par,
    # phir best params se poore train data par ek dafa final model.
    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", _log_target(RandomForestRegressor(random_state=42, n_jobs=1)))
    ])
    param_grid = {
        "model__regressor__n_estimators": [100, 150],
        "model__regressor__max_depth": [15, 20, 25],
        "model__regressor__min_samples_split": [2, 5, 10],
        "model__regressor__min_samples_leaf": [2, 4, 8],
        "model__regressor__max_features": ["sqrt", 0.3],
    }
    search = RandomizedSearchCV(
        rf_pipeline, param_distributions=param_grid,
        n_iter=4, cv=3, scoring="r2", random_state=42, n_jobs=-1, refit=False
    )
    n_search = min(15000, len(X_train))
    X_s = X_train.sample(n_search, random_state=42)
    y_s = y_train.loc[X_s.index]
    search.fit(X_s, y_s)

    best = {k.replace("model__regressor__", ""): v for k, v in search.best_params_.items()}
    rf_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", _log_target(RandomForestRegressor(random_state=42, n_jobs=-1, **best)))
    ])
    rf_model.fit(X_train, y_train)

    rf_pred = rf_model.predict(X_test)
    rf_scores = evaluate(y_test, rf_pred)
    train_r2 = rf_model.score(X_train, y_train)      # overfitting check

    results = pd.DataFrame({
        "Model": ["Linear Regression", "Random Forest"],
        "MAE": [linear_scores["MAE"], rf_scores["MAE"]],
        "RMSE": [linear_scores["RMSE"], rf_scores["RMSE"]],
        "R2 Score": [linear_scores["R2 Score"], rf_scores["R2 Score"]],
    })
    best_model_name = results.loc[results["R2 Score"].idxmax(), "Model"]
    best_model = rf_model if best_model_name == "Random Forest" else linear_model
    best_pred = rf_pred if best_model_name == "Random Forest" else linear_pred

    return {
        "results": results,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "best_pred": best_pred,
        "y_test": y_test,
        "best_params": search.best_params_,
        "train_r2": train_r2,
        "test_r2": rf_scores["R2 Score"],
    }


def predict_price(model, data, city, location, property_type, space, bedroom, bathroom):
    """Location ke hisaab se price predict karta hai (lat/long location se khud aate hain)."""
    sub = data[(data["city"] == city) & (data["location"] == location)]
    new_house = pd.DataFrame({
        "space": [space],
        "bedroom": [bedroom],
        "bathroom": [bathroom],
        "latitude": [sub["latitude"].median()],
        "longitude": [sub["longitude"].median()],
        "city": [city],
        "location": [location],
        "property_type": [property_type],
    })
    return float(model.predict(new_house)[0])


# ==============================
# Script mode:  python project.py   (graphs + results)
# ==============================
if __name__ == "__main__":
    data = load_data()
    print("Rows:", data.shape[0], "| Cities:", data["city"].nunique())
    out = train_models(data)
    results = out["results"]

    print("\nBest Parameters:", out["best_params"])
    print("Random Forest Train R2:", out["train_r2"])
    print("Random Forest Test R2:", out["test_r2"])
    print("R2 Gap:", out["train_r2"] - out["test_r2"])
    print("\n========== MODEL COMPARISON ==========")
    print(results)
    print("\nBEST MODEL:", out["best_model_name"])

    x = np.arange(len(results["Model"]))
    width = 0.35
    plt.figure(figsize=(9, 6))
    plt.bar(x - width / 2, results["MAE"], width, label="MAE")
    plt.bar(x + width / 2, results["RMSE"], width, label="RMSE")
    plt.xticks(x, results["Model"])
    plt.ylabel("Error (PKR)")
    plt.title("MAE and RMSE Comparison")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.show()

    plt.figure(figsize=(9, 6))
    plt.bar(results["Model"], results["R2 Score"])
    plt.ylabel("R2 Score")
    plt.title("R2 Score Comparison")
    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.3)
    plt.show()

    plt.figure(figsize=(8, 6))
    plt.scatter(out["y_test"], out["best_pred"], alpha=0.4)
    plt.xlabel("Actual House Price")
    plt.ylabel("Predicted House Price")
    plt.title("Actual vs Predicted Price - " + out["best_model_name"])
    plt.grid(True)
    plt.show()