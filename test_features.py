import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import make_data
from features import stylometric_features
from train import build_pipeline


def test_features_shape():
    f = stylometric_features(["Great product!", "ok i guess"])
    assert f.shape == (2, 7)
    assert f.loc[0, "exclaim_ratio"] > 0


def test_pipeline_learns():
    df = make_data.build(100)
    m = build_pipeline().fit(df[["text"]], df["label"])
    assert (m.predict(df[["text"]]) == df["label"]).mean() > 0.9
