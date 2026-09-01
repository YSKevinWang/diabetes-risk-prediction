import pandas as pd 

import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "diabetes.csv"

df = pd.read_csv(DATA_PATH)

hba1c_summary = (
    df.groupby("HbA1c_level")["diabetes"]
    .agg(["count", "sum", "mean"])
    .reset_index()
    .sort_values("HbA1c_level")
)

near_threshold = hba1c_summary[
    hba1c_summary["HbA1c_level"].between(6.0, 7.2)
]

print(near_threshold)

