"""Hand-crafted stylometric features for review text."""
import re

import numpy as np
import pandas as pd

CONNECTIVES = {"furthermore", "moreover", "additionally", "overall", "in conclusion",
               "seamlessly", "remarkable", "exceptional", "delighted", "outstanding"}


def stylometric_features(texts) -> pd.DataFrame:
    rows = []
    for t in texts:
        words = re.findall(r"[A-Za-z']+", t)
        sentences = [s for s in re.split(r"[.!?]+", t) if s.strip()]
        n_words = max(len(words), 1)
        lower = t.lower()
        rows.append({
            "n_words": len(words),
            "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
            "avg_sent_len": n_words / max(len(sentences), 1),
            "exclaim_ratio": t.count("!") / n_words,
            "lowercase_start": int(t[:1].islower()),
            "formal_terms": sum(c in lower for c in CONNECTIVES),
            "type_token_ratio": len({w.lower() for w in words}) / n_words,
        })
    return pd.DataFrame(rows)
