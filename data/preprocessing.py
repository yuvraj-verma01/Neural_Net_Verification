import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler



# ---- Paths (adjust if needed) ----
train_path = "adult-training.csv"
test_path  = "adult-test.csv"

# ---- Columns ----
cols = [
    "age","workclass","fnlwgt","education","education.num","marital.status",
    "occupation","relationship","race","sex","capital.gain","capital.loss",
    "hours.per.week","native.country","income"
]
num_cols = ["age","fnlwgt","education.num","capital.gain","capital.loss","hours.per.week"]
cat_cols = ["workclass","education","marital.status","occupation",
            "relationship","race","sex","native.country"]

# ---- Load ----
df_train = pd.read_csv(train_path, header=None, names=cols, na_values="?")
df_test  = pd.read_csv(test_path,  header=None, names=cols, na_values="?", skiprows=1)

# Minimal cleaning (drop rows with NA in any feature/label)
df_train = df_train.dropna().reset_index(drop=True)
df_test  = df_test.dropna().reset_index(drop=True)

# Labels
y_train = (df_train["income"].astype(str).str.contains(">50K")).astype(int)
y_test  = (df_test["income"].astype(str).str.contains(">50K")).astype(int)

X_train = df_train.drop(columns=["income"]).copy()
X_test  = df_test.drop(columns=["income"]).copy()

# ---- One-hot with consistent columns via concat(keys=[...]) ----
combined = pd.concat([X_train, X_test], keys=["train","test"], sort=False)
combined_oh = pd.get_dummies(combined, columns=cat_cols)

# Split back
X_train = combined_oh.loc["train"].copy()
X_test  = combined_oh.loc["test"].copy()

# ---- Scale numeric columns (fit on train, apply to test) ----
scaler = StandardScaler()
X_train.loc[:, num_cols] = scaler.fit_transform(X_train[num_cols])
X_test.loc[:,  num_cols] = scaler.transform(X_test[num_cols])

# ---- Export feature index mapping ----
feature_index = list(X_train.columns)
fi_path = Path("feature_index.csv")
pd.Series(feature_index, name="feature").to_csv(fi_path, index_label="index")

# ---- Export categorical group index slices (for Marabou constraints) ----
group_indices = {}
for c in cat_cols:
    cols_for_c = [col for col in feature_index if col.startswith(c + "_")]
    group_indices[c] = [feature_index.index(col) for col in cols_for_c]

# Also export numeric column indexes (handy for bounds/eps-balls)
group_indices["_numeric"] = [feature_index.index(c) for c in num_cols]

with open("feature_slices.json", "w") as f:
    json.dump(group_indices, f, indent=2)

# ---- Export class means in normalized space (for robustness at class means) ----
mu_0 = X_train[y_train == 0].mean().to_numpy(dtype=float)
mu_1 = X_train[y_train == 1].mean().to_numpy(dtype=float)
np.save("mu_0.npy", mu_0)
np.save("mu_1.npy", mu_1)

# ---- Quick console summary ----
print(f"Saved {fi_path} (total inputs = {len(feature_index)})")
print("feature_slices.json groups:")
for k, v in group_indices.items():
    print(f"  {k}: {len(v)} indices")
# Example: show race indices explicitly (for fairness property)
if "race" in group_indices:
    print("race indices:", group_indices["race"])
