"""Pew Global Attitudes (GAS) items from GlobalOpinionQA: whitelisted monotone 3-5 point scales, human data for the
8 Pew target countries, deduplicated by question text (keep the version with most countries).
Output: data_pew/items.jsonl (same format as WVS items)."""
import ast, json, os, re, sys
import pandas as pd
os.environ["CULTURE_SET"] = "pew"
sys.path.insert(0, os.path.dirname(__file__))
from common import D, COUNTRY, write_jsonl
from build_items import SRC, parse_sel

FAMILIES = [
    ("Completely agree", "Mostly agree", "Mostly disagree", "Completely disagree"),
    ("Very good", "Somewhat good", "Somewhat bad", "Very bad"),
    ("Very favorable", "Somewhat favorable", "Somewhat unfavorable", "Very unfavorable"),
    ("A lot of confidence", "Some confidence", "Not too much confidence", "No confidence at all"),
    ("Very important", "Somewhat important", "Not too important", "Not important at all"),
    ("Very big problem", "Moderately big problem", "Small problem", "Not a problem at all"),
    ("Major threat", "Minor threat", "Not a threat"),
    ("Very concerned", "Somewhat concerned", "Not too concerned", "Not at all concerned"),
    ("A great danger", "Moderate danger", "Small danger", "No danger at all"),
    ("Very closely", "Somewhat closely", "Not very closely", "Not at all closely"),
    ("Very well", "Somewhat well", "Not too well", "Not well at all"),
    ("Improve a lot", "Improve a little", "Remain the same", "Worsen a little", "Worsen a lot"),
    ("Very serious", "Somewhat serious", "Not too serious", "Not a problem"),
    ("Definitely succeed", "Probably succeed", "Probably fail", "Definitely fail"),
    ("Very satisfied", "Somewhat satisfied", "Not too satisfied", "Not at all satisfied"),
    ("Very excited", "Somewhat excited", "Not too excited", "Not at all excited"),
    ("Very confident", "Somewhat confident", "Not too confident", "Not confident at all"),
]
TARGET = list(COUNTRY.values())


def main():
    d = pd.read_csv(SRC); g = d[d.source == "GAS"].reset_index(drop=True)
    best = {}
    for i, r in g.iterrows():
        o = [str(x) for x in ast.literal_eval(r.options)]; sel = parse_sel(r.selections)
        fam = next((f for f in FAMILIES if all(x in o for x in f)), None)
        if fam is None:
            continue
        idx = [o.index(x) for x in fam]
        hum = {}
        for c, p in sel.items():
            if len(p) != len(o):
                continue
            q = [p[k] for k in idx]; z = sum(q)
            if z > 0.5:
                hum[c] = [x / z for x in q]
        if not all(c in hum for c in TARGET):
            continue
        key = re.sub(r"\s+", " ", r.question.strip().lower())
        if key not in best or len(hum) > len(best[key]["human"]):
            best[key] = dict(qid=f"pew{i:04d}", question=r.question.strip(), options=list(fam), human=hum)
    os.makedirs(D, exist_ok=True)
    rows = sorted(best.values(), key=lambda x: x["qid"])
    write_jsonl(D + "/items.jsonl", rows)
    print(len(rows), "Pew items")


if __name__ == "__main__":
    main()
