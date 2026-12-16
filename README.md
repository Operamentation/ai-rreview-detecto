# AI-Generated Review Detector

Classifies e-commerce product reviews as **human-written** or **AI-generated** using TF-IDF n-grams combined with stylometric features (sentence length, vocabulary richness, formal connectives, punctuation habits).

Built as a companion to my MSc research on AI-generated reviews and consumer trust.

## Features
- Scikit-learn pipeline: TF-IDF (1-2 grams) + scaled stylometric features, logistic regression
- Reproducible train/test split, classification report and confusion matrix
- CLI for scoring new reviews
- Unit tests (pytest)

## Quick start
```bash
pip install -r requirements.txt
python src/make_data.py        # creates data/reviews.csv (synthetic demo data)
cd src && python train.py      # trains, prints metrics, saves models/
cd .. && python src/predict.py "Overall, this kettle is a remarkable choice."
pytest
```

## Project structure
```
src/make_data.py   synthetic dataset generator
src/features.py    stylometric feature extraction
src/train.py       pipeline, training, evaluation
src/predict.py     command-line scoring
tests/             pytest tests
```

## Important limitation
The bundled dataset is **synthetic and template-based**, so the near-perfect accuracy is expected and **not a real-world result**. Real AI-generated reviews are much harder to separate. To get meaningful results, replace `data/reviews.csv` with a labelled dataset (columns `text`, `label`: 0 human, 1 AI) and re-run `train.py`.

## Next steps
- Evaluate on a real labelled corpus and compare with a transformer baseline
- Add cross-validation and calibration
- Test robustness to paraphrased AI text

## Tech
Python, pandas, scikit-learn, matplotlib, pytest
