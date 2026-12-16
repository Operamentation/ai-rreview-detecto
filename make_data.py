"""Generate a small synthetic review dataset (human-style vs AI-style).

Replace data/reviews.csv with a real labelled dataset for serious work.
Columns: text, label (0 = human, 1 = AI-generated).
"""
import random
from pathlib import Path

import pandas as pd

PRODUCTS = ["headphones", "blender", "backpack", "phone case", "desk lamp",
            "water bottle", "keyboard", "yoga mat", "kettle", "power bank"]

HUMAN_TEMPLATES = [
    "bought this {p} last week. {h1} {h2}",
    "ok so the {p} arrived late but {h1} {h2}",
    "{h1} my {p} {h2} would buy again tbh",
    "meh. {h1} the {p} {h2}",
    "been using the {p} for 3 months now. {h1} {h2}",
]
HUMAN_H1 = ["works fine i guess.", "love it!!", "broke after a month, annoying.",
            "does the job.", "not what i expected lol.", "cheap but ok.",
            "got it for my brother.", "packaging was a mess.", "pretty good for the price."]
HUMAN_H2 = ["battery is meh though", "the strap feels flimsy", "customer service was quick tho",
            "color is darker than the pics", "its a bit loud", "took ages to ship",
            "fits my bag perfectly", "wish it was cheaper", "my kids use it daily"]

AI_TEMPLATES = [
    "This {p} offers an exceptional balance of quality and value. {a1} {a2}",
    "Overall, this {p} is a fantastic choice for anyone seeking reliability. {a1} {a2}",
    "I am delighted with this {p}. {a1} {a2} I would highly recommend it.",
    "This {p} truly stands out in its category. {a1} {a2}",
    "A remarkable {p} that delivers outstanding performance. {a1} {a2}",
]
AI_A1 = ["The craftsmanship is impressive and the design is both elegant and functional.",
         "It seamlessly integrates into my daily routine and enhances productivity.",
         "The build quality is superb, and attention to detail is evident throughout.",
         "Its versatility and durability make it a worthwhile investment."]
AI_A2 = ["Furthermore, the user experience is intuitive and effortless.",
         "Additionally, customer support was professional and responsive.",
         "Moreover, it exceeds expectations in every aspect.",
         "In conclusion, it is a valuable addition that I wholeheartedly endorse."]


def build(n_per_class: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for _ in range(n_per_class):
        p = rng.choice(PRODUCTS)
        rows.append((rng.choice(HUMAN_TEMPLATES).format(
            p=p, h1=rng.choice(HUMAN_H1), h2=rng.choice(HUMAN_H2)), 0))
        p = rng.choice(PRODUCTS)
        rows.append((rng.choice(AI_TEMPLATES).format(
            p=p, a1=rng.choice(AI_A1), a2=rng.choice(AI_A2)), 1))
    df = pd.DataFrame(rows, columns=["text", "label"]).sample(frac=1, random_state=seed)
    return df.reset_index(drop=True)


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "reviews.csv"
    build().to_csv(out, index=False)
    print(f"Wrote {out}")
