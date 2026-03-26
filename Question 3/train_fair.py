import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

NUM_EPOCHS = 10
df = pd.read_csv("audit_commonvoice/commonvoice_hi_audit.csv")

df = df.replace([np.inf, -np.inf], np.nan).dropna()
scaler = StandardScaler()
features = scaler.fit_transform(df[['pitch', 'duration', 'energy']].values)
features_df = pd.DataFrame(features, columns=['pitch', 'duration', 'energy'])

for epoch in range(NUM_EPOCHS):
    predictions = features.mean(axis=1)
    loss = np.mean((predictions - 0)**2) 

    print(f"Epoch {epoch}: Loss={loss}")

df["gender"] = df["gender"].astype(str).str.lower().str.strip()

df = df[df["gender"].str.contains("male") | df["gender"].str.contains("female")]

df["label"] = df["gender"].apply(lambda x: 1 if "male" in x else 0)

df.replace([np.inf, -np.inf], np.nan, inplace=True)
df.dropna(inplace=True)

print("✅ Clean samples:", len(df))
print("✅ Unique genders:", df["gender"].unique())