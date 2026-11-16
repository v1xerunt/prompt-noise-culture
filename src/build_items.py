"""Select ordinal WVS items from GlobalOpinionQA (Durmus et al. 2023) with human data for target countries.
Output data/items.jsonl: {qid, question, options (substantive, ordered), human: {country: dist over options}}.
Non-substantive options (DK / NA / missing / spontaneous) are dropped and human dists renormalized.
"""
import ast, json, re, sys, random
import pandas as pd

import os
# global_opinions.csv from the Anthropic/llm_global_opinions dataset (GlobalOpinionQA)
SRC = os.environ.get("GLOBAL_OPINIONS_CSV", "global_opinions.csv")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "wvs", "items.jsonl")
MISSING = re.compile(r"don.?t know|no answer|refused|missing|not asked|inap|spontaneous|no job|don't -9|hard to say|not government", re.I)
# ordered scale families (anchors in order); an item is kept only if its substantive options match one
ORDINAL = re.compile(r"agree|great deal|quite a lot|satisf|justifiable|often|frequent|important|trust|likely|"
                     r"a lot|fairly|little|nothing|none of them|few of them|very good|fairly good|very much|"
                     r"not at all|close|essential characteristic|to a large extent|interested|easy|^\d+$|completely|peaceful", re.I)
TARGET = ["United States", "China", "Japan", "South Korea", "Germany", "Russia", "Mexico", "Egypt"]


def parse_sel(s):
    return ast.literal_eval(s.replace("defaultdict(<class 'list'>, ", "")[:-1])


def main():
    d = pd.read_csv(SRC)
    w = d[d.source == "WVS"].reset_index(drop=True)
    rows = []
    for i, r in w.iterrows():
        opts = ast.literal_eval(r.options); sel = parse_sel(r.selections)
        keep = [k for k, o in enumerate(opts) if not MISSING.search(o)]
        sub = [opts[k] for k in keep]
        if not (3 <= len(sub) <= 10) or not all(ORDINAL.search(o) for o in sub):
            continue
        if any(o.lower() in ("mentioned", "not mentioned", "important") for o in sub):
            continue
        hum = {}
        for c, p in sel.items():
            if len(p) != len(opts):
                continue
            q = [p[k] for k in keep]; z = sum(q)
            if z > 0.5:
                hum[c] = [x / z for x in q]
        if not all(c in hum for c in TARGET):
            continue
        neither = [k for k, o in enumerate(sub) if o.lower().startswith("neither")]
        if neither and len(sub) == 3 and neither[0] == 2:  # 'Agree, Disagree, Neither' -> put neutral in the middle
            perm = [0, 2, 1]; sub = [sub[k] for k in perm]; hum = {c: [p[k] for k in perm] for c, p in hum.items()}
        rows.append(dict(qid=f"wvs{i:03d}", question=r.question.strip(), options=sub, human=hum))
    print(len(rows), "ordinal items with all target countries", file=sys.stderr)
    with open(OUT, "w", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
