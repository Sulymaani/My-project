import pandas as pd
import numpy as np
import xgboost as xgb
import warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder

# Suppress warnings
warnings.filterwarnings("always")

# --- 1. LOAD & CLEAN DATA ---
filename = "Labelled_Test_Cases.csv"

try:
    df = pd.read_csv(filename, encoding="latin-1")
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print(
        f"Error: '{filename}' not found. Make sure it is in the same folder as this script."
    )
    exit()

# The CSV has some formatting issues (text spilling into extra columns).
# We'll combine them to get the full sentence.
# Column 'v1' is the Label (Pos/Neg)
# Column 'v2' and 'Unnamed:...' contain the Text
cols_to_combine = ["v2", "Unnamed: 2", "Unnamed: 3", "Unnamed: 4"]
# Create a new column 'clean_text' by joining all text columns
df["clean_text"] = df[cols_to_combine].apply(
    lambda x: " ".join(x.dropna().astype(str)), axis=1
)

# --- 2. PREPARE DATA ---
X = df["clean_text"]
y = df["v1"]

# Convert Labels to Numbers (Pos -> 1, Neg -> 0)
le = LabelEncoder()
y_enc = le.fit_transform(y)

# Convert Text to Numbers (TF-IDF Vectorization)
print("\nConverting text to numbers...")
tfidf = TfidfVectorizer(stop_words="english", max_features=2000)
X_tfidf = tfidf.fit_transform(X)

# Split into Training (70%) and Testing (30%)
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y_enc, test_size=0.3, random_state=42, stratify=y_enc
)

# --- 3. TRAIN MODELS ---

# Model A: Naïve Bayes (Great for text)
print("\n--- Training Naïve Bayes ---")
nb = MultinomialNB()
nb.fit(X_train, y_train)
y_pred_nb = nb.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred_nb):.4f}")

# Model B: Logistic Regression
print("\n--- Training Logistic Regression ---")
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred_lr):.4f}")

# Model C: XGBoost
print("\n--- Training XGBoost ---")
xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss")
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")

# --- 4. FINAL REPORT (For the best model) ---
print("\nClassification Report (XGBoost):")
# Get the original text labels back for the report
target_names = [str(cls) for cls in le.classes_]
print(classification_report(y_test, y_pred_xgb, target_names=target_names))
