import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from imblearn.over_sampling import SMOTE

print("Loading dataset...")

df = pd.read_csv("data/PS_20174392719_1491204439457_log.csv")

# Take sample
df = df.sample(n=200000, random_state=42)

# Feature Engineering
df["balance_diff_orig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
df["balance_diff_dest"] = df["newbalanceDest"] - df["oldbalanceDest"]

df = df.drop(["nameOrig", "nameDest"], axis=1)

# Encode
encoder = LabelEncoder()
df["type"] = encoder.fit_transform(df["type"])

FEATURE_COLUMNS = df.drop("isFraud", axis=1).columns.tolist()

X = df[FEATURE_COLUMNS]
y = df["isFraud"]

# ⚡ BALANCE DATA (IMPORTANT)
smote = SMOTE(random_state=42)
X, y = smote.fit_resample(X, y)

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 🔥 STRONG MODEL
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))

# Save
pickle.dump(model, open("model/fraud_model.pkl", "wb"))
pickle.dump(encoder, open("model/encoder.pkl", "wb"))
pickle.dump(scaler, open("model/scaler.pkl", "wb"))
pickle.dump(FEATURE_COLUMNS, open("model/columns.pkl", "wb"))

print("✅ Model Saved")