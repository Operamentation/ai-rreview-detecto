"""Train and evaluate the detector; saves model + confusion-matrix plot."""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from features import stylometric_features

ROOT = Path(__file__).resolve().parent.parent


def build_pipeline() -> Pipeline:
    style = Pipeline([
        ("feat", FunctionTransformer(stylometric_features)),
        ("scale", StandardScaler()),
    ])
    cols = ColumnTransformer([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "text"),
        ("style", style, "text"),
    ])
    return Pipeline([("cols", cols), ("clf", LogisticRegression(max_iter=1000))])


def main(data: Path, out_dir: Path) -> float:
    df = pd.read_csv(data)
    X_train, X_test, y_train, y_test = train_test_split(
        df[["text"]], df["label"], test_size=0.25, stratify=df["label"], random_state=0)
    # note: ColumnTransformer passes the "text" column as a Series to both branches
    model = build_pipeline().fit(X_train, y_train)
    pred = model.predict(X_test)
    print(classification_report(y_test, pred, target_names=["human", "ai"]))
    out_dir.mkdir(exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["human", "ai"])
    plt.title("Confusion matrix")
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    joblib.dump(model, out_dir / "model.joblib")
    return float((pred == y_test).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "reviews.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "models")
    a = ap.parse_args()
    print(f"Accuracy: {main(a.data, a.out):.3f}")
