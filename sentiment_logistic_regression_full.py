"""
Sentiment Analysis using Logistic Regression
Kindle Book Reviews — Binary Classification: 0 = Negative, 1 = Positive

Uses ALL available data points in the dataset.

Dependencies:
    pip install pandas scikit-learn numpy joblib

Usage:
    Training & evaluation : python sentiment_logistic_regression_full.py
    Predict a new review  : call predict_sentiment("your review text here")
"""

import re
import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_PATH    = "final_kindle_review.csv"   # update path if needed
TEST_SIZE    = 0.2
RANDOM_SEED  = 42
MODEL_PATH   = "sentiment_lr_model.pkl"

# ── 1. Load data ──────────────────────────────────────────────────────────────

df = pd.read_csv(DATA_PATH)[["review_text", "label"]].dropna()
df["label"] = df["label"].astype(int)

print(f"Total rows loaded : {len(df):,}")
print(f"Label distribution:\n{df['label'].value_counts()}")
print(f"Class balance     : {df['label'].mean():.2%} positive\n")

# ── 2. Text cleaning ──────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)       # strip HTML tags
    text = re.sub(r"[^a-z\s']", " ", text)     # keep letters & apostrophes
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean"] = df["review_text"].apply(clean_text)

# ── 3. Train / test split ─────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    df["clean"],
    df["label"],
    test_size=TEST_SIZE,
    stratify=df["label"],
    random_state=RANDOM_SEED,
)

print(f"Train samples : {len(X_train):,}")
print(f"Test samples  : {len(X_test):,}\n")

# ── 4. Pipeline (TF-IDF + Logistic Regression) ───────────────────────────────

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=30_000,
        ngram_range=(1, 2),       # unigrams + bigrams
        sublinear_tf=True,        # apply log(1+tf) — handles long reviews well
        min_df=2,                 # ignore terms appearing in fewer than 2 docs
        strip_accents="unicode",
        analyzer="word",
    )),
    ("clf", LogisticRegression(
        C=1.0,
        max_iter=1_000,
        solver="lbfgs",
        class_weight="balanced",  # handles any class imbalance automatically
        random_state=RANDOM_SEED,
    )),
])

# ── 5. Cross-validation on training set ──────────────────────────────────────

print("── 5-Fold Cross-Validation (on training set) ─────────────────────────")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
print(f"  CV Accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  Fold scores : {[round(s, 4) for s in cv_scores]}\n")

# ── 6. Train on full training set ─────────────────────────────────────────────

pipeline.fit(X_train, y_train)

# ── 7. Evaluate on held-out test set ─────────────────────────────────────────

y_pred      = pipeline.predict(X_test)
y_pred_prob = pipeline.predict_proba(X_test)[:, 1]

print("── Test Set Evaluation ───────────────────────────────────────────────")
print(f"  Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"  ROC-AUC   : {roc_auc_score(y_test, y_pred_prob):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Negative", "Positive"]))
print("Confusion Matrix (rows=actual, cols=predicted):")
print(confusion_matrix(y_test, y_pred))

# ── 8. Top predictive words ───────────────────────────────────────────────────

print("\n── Top 15 Positive Indicators ────────────────────────────────────────")
tfidf    = pipeline.named_steps["tfidf"]
clf      = pipeline.named_steps["clf"]
features = np.array(tfidf.get_feature_names_out())
coefs    = clf.coef_[0]

top_pos_idx = coefs.argsort()[-15:][::-1]
top_neg_idx = coefs.argsort()[:15]

print("  " + ",  ".join(features[top_pos_idx]))
print("\n── Top 15 Negative Indicators ────────────────────────────────────────")
print("  " + ",  ".join(features[top_neg_idx]))

# ── 9. Save model ─────────────────────────────────────────────────────────────

joblib.dump(pipeline, MODEL_PATH)
print(f"\nPipeline saved → {MODEL_PATH}")

# ── 10. Predict function ──────────────────────────────────────────────────────

def predict_sentiment(review: str, threshold: float = 0.5) -> dict:
    """
    Predict the sentiment of a book review.

    Parameters
    ----------
    review    : raw review text string
    threshold : probability threshold for positive class (default 0.5)

    Returns
    -------
    dict with keys:
        label      — 0 (Negative) or 1 (Positive)
        sentiment  — "Negative" or "Positive"
        confidence — probability of the positive class (float)
    """
    cleaned  = clean_text(review)
    prob_pos = pipeline.predict_proba([cleaned])[0][1]
    label    = 1 if prob_pos >= threshold else 0
    return {
        "label":      label,
        "sentiment":  "Positive" if label == 1 else "Negative",
        "confidence": round(prob_pos, 4),
    }


# ── 11. Demo predictions ──────────────────────────────────────────────────────

if __name__ == "__main__":
    demos = [
        "Absolutely loved this book. One of the best I've read in years!",
        "Terrible writing, paper-thin characters, and a plot that goes nowhere.",
        "It was okay. Some parts were interesting but overall pretty forgettable.",
        "I couldn't put it down. Every chapter left me wanting more.",
        "Not worth the money. I regret purchasing this.",
    ]

    print("\n── Demo Predictions ──────────────────────────────────────────────")
    for review in demos:
        r = predict_sentiment(review)
        print(f"  [{r['sentiment']:<8} | conf={r['confidence']:.2%}]  {review[:65]}")

# ── 12. Load saved model in a new session ─────────────────────────────────────
# To reload the pipeline without retraining:
#
#   import joblib, re
#   pipeline = joblib.load("sentiment_lr_model.pkl")
#
#   def clean_text(text):
#       text = str(text).lower()
#       text = re.sub(r"<[^>]+>", " ", text)
#       text = re.sub(r"[^a-z\s']", " ", text)
#       import re
#       text = re.sub(r"\s+", " ", text).strip()
#       return text
#
#   prob = pipeline.predict_proba([clean_text("your review here")])[0][1]
#   print("Positive" if prob >= 0.5 else "Negative")
