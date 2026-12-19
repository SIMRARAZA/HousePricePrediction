import os
import joblib
import numpy as np
import pandas as pd
import sklearn
import matplotlib
from project import load_data, train_models

BASE = os.path.dirname(os.path.abspath(__file__))

data = load_data()
out = train_models(data)
print(out["results"])

data.to_csv(os.path.join(BASE, "data_clean.csv.gz"), index=False, compression="gzip")

rng = np.random.default_rng(0)
pos = rng.choice(len(out["y_test"]), size=min(3000, len(out["y_test"])), replace=False)
bundle = {
    "best_model": out["best_model"],
    "best_model_name": out["best_model_name"],
    "results": out["results"],
    "train_r2": out["train_r2"],
    "test_r2": out["test_r2"],
    "y_test": np.asarray(out["y_test"])[pos],
    "best_pred": np.asarray(out["best_pred"])[pos],
}
path = os.path.join(BASE, "model.joblib")
joblib.dump(bundle, path, compress=3)
print("model.joblib size: %.1f MB" % (os.path.getsize(path) / 1e6))

with open(os.path.join(BASE, "requirements.txt"), "w") as f:
    f.write("streamlit\n")
    f.write("pandas==%s\n" % pd.__version__)
    f.write("numpy==%s\n" % np.__version__)
    f.write("scikit-learn==%s\n" % sklearn.__version__)
    f.write("joblib==%s\n" % joblib.__version__)
    f.write("matplotlib==%s\n" % matplotlib.__version__)
print("requirements.txt update ho gayi")