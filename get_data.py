"""
get_data.py  -  CSV file code se download karta hai (manual download nahi).

Dono me se koi aik tareeqa use karo (neeche CONFIG me set karo):
  1) KAGGLE_SLUG  -> kagglehub se (recommended)
       Kaggle dataset page ka link:  kaggle.com/datasets/<owner>/<name>
       to KAGGLE_SLUG = "<owner>/<name>"
  2) DATA_URL     -> koi bhi direct CSV link (GitHub raw, etc.)

Pehle:  pip install kagglehub
Phir :  python get_data.py
"""
import os
import glob
import shutil

# ===================== CONFIG =====================
KAGGLE_SLUG = "huzzefakhan/zameencom-property-data-pakistan"     # e.g. "owner/zameen-com-property-data-pakistan-2023"
BASE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(BASE, "data", "zameen.csv")
# ==================================================


def download():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    if KAGGLE_SLUG:
        import kagglehub
        folder = kagglehub.dataset_download(KAGGLE_SLUG)
        csvs = glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True)
        if not csvs:
            raise FileNotFoundError("Kaggle dataset me koi CSV nahi mili")
        # sab se bari CSV le lo
        best = max(csvs, key=os.path.getsize)
        shutil.copy(best, OUT_PATH)
    elif DATA_URL:
        import pandas as pd
        pd.read_csv(DATA_URL).to_csv(OUT_PATH, index=False)
    else:
        raise SystemExit(
            "get_data.py me KAGGLE_SLUG ya DATA_URL set karo (CONFIG section)."
        )

    print("CSV file saved:", OUT_PATH)


if __name__ == "__main__":
    download()
