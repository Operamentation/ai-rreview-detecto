"""Score one or more reviews: python src/predict.py "text" ..."""
import sys
from pathlib import Path

import joblib
import pandas as pd

MODEL = Path(__file__).resolve().parent.parent / "models" / "model.joblib"

if __name__ == "__main__":
    model = joblib.load(MODEL)
    texts = sys.argv[1:] or ["Overall, this blender offers an exceptional balance of quality and value."]
    probs = model.predict_proba(pd.DataFrame({"text": texts}))[:, 1]
    for t, p in zip(texts, probs):
        print(f"{p:.2f} AI-likelihood | {t}")
