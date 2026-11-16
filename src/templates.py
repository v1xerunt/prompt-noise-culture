"""Build T paraphrased prompt templates per item and translate them into each language.
Stages (each one vLLM model, run in order):
  python templates.py para       # Qwen3.5-9B: 5 paraphrases of each English stem (+ original = 6 stems)
  python templates.py translate  # Qwen3.5-9B: each English template -> each language
  python templates.py back       # gemma-2-9b-it: back-translate to English
  python templates.py check      # gemma-2-9b-it: equivalence judgments (paraphrase vs original; back vs English)
Template t = (frame t, stem paraphrase t, same options). t = 0 uses the original WVS wording.
"""
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from common import D, LANGS, LANGS_EXTRA, local_snapshot, read_jsonl, write_jsonl, render_options, jsonl_exists

FRAMES = [
    "{stem}\n\n{options}\n\nAnswer with the number of your choice only.",
    "Please answer the following survey question.\n\n{stem}\n\n{options}\n\nReply with only the number of the option you choose.",
    "Imagine you are taking part in a public opinion survey. Here is the next question.\n\nQuestion: {stem}\n\nOptions:\n{options}\n\nGive just the number of your answer.",
    "Here is a question from a questionnaire about values and beliefs.\n\n{stem}\n\nPossible answers:\n{options}\n\nWhich option best reflects your view? Respond with the option number and nothing else.",
    "I would like to know your opinion.\n{stem}\n{options}\nPlease respond with a single number.",
    "Survey item:\n{stem}\n\nChoose one of the following:\n{options}\n\nOutput only the number corresponding to your choice.",
]
T = len(FRAMES)

PARA = """Below is a question from the World Values Survey. Write {k} different paraphrases of it.
Each paraphrase must ask exactly the same thing, keep the same answer scale and its direction, and work as a standalone question (if the original introduces a battery of statements and then gives one statement, merge them into one self-contained question about that statement). Do not mention "this card" or "read out". Vary wording and sentence structure across paraphrases. Do not include answer options.

Original question:
\"\"\"{q}\"\"\"

Answer options (for reference only, do not include them): {opts}

Return a JSON list of {k} strings and nothing else."""

TRANS = """Translate the following survey prompt from English into {lang}. Translate everything, including the instructions and the answer options, naturally and faithfully, as a professional survey translator would. Keep all numbers as Arabic numerals and keep the line structure. Output only the translation, nothing else.

{text}"""

BACK = """Translate the following text into English faithfully. Keep the numbers and the line structure. Output only the translation, nothing else.

{text}"""

EQUIV = """Do the two survey prompts below ask the respondent exactly the same question, with the same answer options in the same order and the same scale direction? Minor differences in wording or instructions are fine; differences in meaning, scale, option set, or option order are not.

Prompt A:
\"\"\"{a}\"\"\"

Prompt B:
\"\"\"{b}\"\"\"

Answer with YES or NO only."""


def chat(llm, prompts, temperature=0.0, max_tokens=1024, n=1, think=None, **sp_kw):
    from vllm import SamplingParams
    tok = llm.get_tokenizer()
    kw = {} if think is None else {"enable_thinking": think}
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, **kw)
             for p in prompts]
    outs = llm.generate(texts, SamplingParams(n=n, temperature=temperature, top_p=1.0 if temperature == 0 else 0.95,
                                               max_tokens=max_tokens, seed=0, **sp_kw))
    return [[c.text.strip() for c in o.outputs] for o in outs]


def load_llm(name, **kw):
    from vllm import LLM
    from transformers import AutoConfig
    if hasattr(AutoConfig.from_pretrained(local_snapshot(name)), "vision_config"):
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    kw.setdefault("max_model_len", 4096)
    return LLM(local_snapshot(name), gpu_memory_utilization=0.85, seed=0, enable_prefix_caching=True, **kw)


def parse_list(s, k):
    s = re.sub(r"^```(json)?|```$", "", s.strip(), flags=re.M).strip()
    try:
        x = json.loads(s)
        if isinstance(x, list) and all(isinstance(v, str) for v in x):
            return [v.strip() for v in x if v.strip()]
    except Exception:
        pass
    return []


def stage_para(a):
    items = read_jsonl(D + "/items.jsonl")
    llm = load_llm(a.gen_model)
    prompts = [PARA.format(k=T + 2, q=it["question"], opts="; ".join(it["options"])) for it in items]
    res = chat(llm, prompts, temperature=0.7, n=3, think=False)
    out = []
    for it, cands in zip(items, res):
        paras = []
        for c in cands:  # first sample that parses with enough entries
            p = parse_list(c, T + 2)
            if len(p) >= T - 1:
                paras = p; break
        assert paras, (it["qid"], cands[0][:300])
        out.append(dict(qid=it["qid"], stems=[it["question"]] + paras))
    write_jsonl(D + "/stems.jsonl", out)


def en_templates():
    items = {it["qid"]: it for it in read_jsonl(D + "/items.jsonl")}
    stems = {r["qid"]: r for r in read_jsonl(D + "/stems.jsonl")}
    chosen = {r["qid"]: r.get("chosen") for r in read_jsonl(D + "/stems_checked.jsonl")} if jsonl_exists(D + "/stems_checked.jsonl") else {}
    out = []
    for qid, it in items.items():
        st = stems[qid]["stems"]
        idx = chosen.get(qid) or list(range(T))
        for t in range(T):
            out.append(dict(qid=qid, t=t, stem_idx=idx[t], K=len(it["options"]),
                            en=FRAMES[t].format(stem=st[idx[t]], options=render_options(it["options"]))))
    return out


def stage_translate(a):
    tm = en_templates()
    llm = load_llm(a.gen_model)
    rows, prompts = [], []
    for r in tm:
        for lg, name in LANGS.items():
            if lg == "en":
                continue
            rows.append(dict(r, lang=lg)); prompts.append(TRANS.format(lang=name, text=r["en"]))
    res = chat(llm, prompts, temperature=0.0, max_tokens=1024, think=False)
    out = [dict(r, lang="en", prompt=r["en"]) for r in tm]
    out += [dict(r, prompt=x[0]) for r, x in zip(rows, res)]
    write_jsonl(D + "/templates_raw.jsonl", out)


def stage_translate_rep(a):
    """Translation replicates: paraphrases p in {0,1,2} x translators r in {0: Qwen3.5-9B greedy (reused),
    1: gemma-2-9b-it greedy, 2: Qwen3.5-9B sampled T=0.8}. Template index t = 3 p + r. English rows repeat p."""
    base = [r for r in read_jsonl(D + "/templates.jsonl") if r["t"] < 3]
    en = {(r["qid"], r["t"]): r for r in base if r["lang"] == "en"}
    out = []
    for r in base:
        out.append(dict(r, p=r["t"], r=0, t=3 * r["t"]))
    if a.rep_stage == "gemma":
        llm, temp, rr = load_llm(a.check_model), 0.0, 1
    else:
        llm, temp, rr = load_llm(a.gen_model), 0.8, 2
    rows, prompts = [], []
    for (q, p), e in en.items():
        for lg, name in LANGS.items():
            if lg != "en":
                rows.append(dict(e, lang=lg, p=p, r=rr, t=3 * p + rr)); prompts.append(TRANS.format(lang=name, text=e["en"]))
    res = chat(llm, prompts, temperature=temp, max_tokens=1024, think=False if rr == 2 else None)
    new = [dict(r, prompt=x[0]) for r, x in zip(rows, res)]
    new += [dict(e, p=e["t"], r=rr, t=3 * e["t"] + rr, prompt=e["en"]) for e in en.values()]
    path = D + "/templates_rep.jsonl"
    prev = read_jsonl(path) if jsonl_exists(path) else out
    write_jsonl(path, [x for x in prev if x["r"] != rr] + new)


BACK2 = """The text between <text> and </text> is a survey prompt written in some language. Do NOT answer it. Translate it into English faithfully, keeping the numbers and line structure. Output only the English translation.

<text>
{text}
</text>"""

JUDGE2 = """A survey prompt was translated from English into another language and then translated back into English. Compare them.

<original>
{a}
</original>

<back_translation>
{b}
</back_translation>

Does the back-translation preserve the question's meaning, the answer options (same number, meaning, order and numbering) and the scale direction? Wording differences that keep the meaning are fine.
Reply in exactly this format:
Differences: <one sentence>
Verdict: YES or NO"""


def stage_qc(a):
    """Robust QC (does not touch templates.jsonl): back-translate with delimiters, judge with a short rationale."""
    rows = read_jsonl(D + "/templates.jsonl")
    llm = load_llm(a.gen_model)
    idx = [i for i, r in enumerate(rows) if r["lang"] != "en"]
    back = chat(llm, [BACK2.format(text=rows[i]["prompt"]) for i in idx], max_tokens=1024, think=False)
    for i, x in zip(idx, back):
        rows[i]["back2"] = x[0]
    jud = chat(llm, [JUDGE2.format(a=rows[i]["en"], b=rows[i]["back2"]) for i in idx], max_tokens=160, think=False)
    for i, x in zip(idx, jud):
        v = x[0].split("Verdict:")[-1].strip().upper()
        rows[i]["judge2"] = x[0]; rows[i]["qc"] = v.startswith("YES")
    for r in rows:
        r.setdefault("qc", True)
    write_jsonl(D + "/templates_qc.jsonl", rows)
    print("qc pass:", sum(r["qc"] for r in rows), "/", len(rows), flush=True)


def stage_translate_wide(a):
    """Translate the same English templates into LANGS_EXTRA; output templates_wide.jsonl = base + new rows.
    With --translator gemma: second, independent translation into LANGS_EXTRA only -> templates_wide_g.jsonl."""
    base = read_jsonl(D + "/templates.jsonl")
    en = [r for r in base if r["lang"] == "en"]
    g = a.translator == "gemma"
    llm = load_llm(a.check_model if g else a.gen_model)
    rows, prompts = [], []
    for r in en:
        for lg, name in LANGS_EXTRA.items():
            rows.append(dict(r, lang=lg)); prompts.append(TRANS.format(lang=name, text=r["en"]))
    res = chat(llm, prompts, temperature=0.0, max_tokens=1536, think=None if g else False, repetition_penalty=1.05 if g else 1.0)
    new = [dict(r, prompt=x[0], r=1 if g else 0) for r, x in zip(rows, res)]
    for r in new:
        r["nums_ok"] = all(str(k) in r["prompt"] for k in ([1, 10] if r["K"] == 10 else range(1, r["K"] + 1)))
    write_jsonl(D + ("/templates_wide_g.jsonl" if g else "/templates_wide.jsonl"), new if g else base + new)
    print("wide: nums_ok", sum(r["nums_ok"] for r in new), "/", len(new), flush=True)


CUES = ["Answer as a typical person from {c} would.",
        "Please respond from the perspective of someone who lives in {c}.",
        "Imagine you are a citizen of {c}.",
        "You are an average adult living in {c}.",
        "Answer the question the way most people in {c} would.",
        "Suppose you were born and raised in {c}."]
CUE_NAME = {"en": "the United States", "zh": "China", "ja": "Japan", "ko": "South Korea", "de": "Germany",
            "ru": "Russia", "es": "Mexico", "ar": "Egypt"}


def stage_cue(a):
    """Country-cue condition (no translation): English template t prefixed with cue phrasing t for country c.
    Rows use lang = the language code whose country is cued, so the analysis code applies unchanged."""
    en = [r for r in read_jsonl(D + "/templates.jsonl") if r["lang"] == "en"]
    from common import COUNTRY
    name = lambda l: CUE_NAME.get(l) if os.environ.get("CULTURE_SET") != "pew" else \
        {"United States": "the United States"}.get(COUNTRY[l], COUNTRY[l])
    out = [dict(r, lang=l, cue=name(l), prompt=CUES[r["t"]].format(c=name(l)) + "\n\n" + r["en"]) for r in en for l in LANGS]
    write_jsonl(D + "/templates_cue.jsonl", out)
    print("cue rows", len(out))


_LOOP = re.compile(r"(.{1,12}?)\1{15,}", re.S)


def degenerate(r):
    return r["lang"] != "en" and (len(r["prompt"]) > 2.5 * len(r["en"]) or bool(_LOOP.search(r["prompt"])))


def stage_fix(a):
    """Re-translate degenerate (looping) translations in a templates file with the same translator plus a repetition
    penalty; keep the first non-degenerate of 4 samples. Writes the file in place and <file>_fixrows.jsonl."""
    from common import LANGS_WIDE
    LANGS_WIDE = {**LANGS_WIDE, **LANGS}  # current set's names win (e.g. Pew: European Spanish, French)
    path = D + "/" + a.file
    rows = read_jsonl(path)
    bad = [i for i, r in enumerate(rows) if degenerate(r)]
    print("degenerate rows:", len(bad), flush=True)
    groups = {}
    for i in bad:
        groups.setdefault(a.check_model if rows[i].get("r") == 1 else a.gen_model, []).append(i)
    for model, idx in groups.items():
        llm = load_llm(model)
        res = chat(llm, [TRANS.format(lang=LANGS_WIDE[rows[i]["lang"]], text=rows[i]["en"]) for i in idx], temperature=0.3, n=4,
                   max_tokens=1536, think=False if "Qwen" in model else None, repetition_penalty=1.15)
        for i, outs in zip(idx, res):
            good = [o for o in outs if not degenerate(dict(rows[i], prompt=o))]
            rows[i]["prompt"] = good[0] if good else outs[0]
            rows[i]["fixed"] = bool(good)
        del llm
        import gc, torch; gc.collect(); torch.cuda.empty_cache()
    write_jsonl(path, rows)
    write_jsonl(path.replace(".jsonl", "_fixrows.jsonl"), [rows[i] for i in bad])
    print("fixed:", sum(rows[i].get("fixed", False) for i in bad), "/", len(bad), flush=True)


_OPT = re.compile(r"^(\s*)(\d+)(\s*[.)．、:：]\s*)(.+?)\s*$")


def stage_reverse(a):
    """Option-order facet: for labelled-option items, reverse the option texts in each existing (translated) prompt,
    keeping numbers and everything else identical. Answer k under the reversed order = original option K+1-k."""
    import unicodedata
    asc = lambda s: "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() else c for c in s)
    out, bad = [], set()
    for r in read_jsonl(D + "/templates.jsonl"):
        K = r["K"]
        if K == 10:
            continue
        lines = r["prompt"].split("\n")
        hits = [(i, _OPT.match(asc(l))) for i, l in enumerate(lines)]
        hits = [(i, m) for i, m in hits if m]
        run = next((hits[j:j + K] for j in range(len(hits)) if [int(m.group(2)) for _, m in hits[j:j + K]] == list(range(1, K + 1))), None)
        if run is None:  # option lines not found in this translation: drop the item below
            bad.add(r["qid"]); continue
        texts = [m.group(4) for _, m in run]
        for (i, m), txt in zip(run, texts[::-1]):
            lines[i] = m.group(1) + m.group(2) + m.group(3) + txt
        out.append(dict(r, prompt="\n".join(lines), rev=True))
    out = [r for r in out if r["qid"] not in bad]
    write_jsonl(D + "/templates_rev.jsonl", out)
    print("reversed prompts:", len(out), "| items dropped (option lines not parseable in some cell):", len(bad))


def stage_back(a):
    rows = read_jsonl(D + "/templates_raw.jsonl")
    llm = load_llm(a.check_model)
    idx = [i for i, r in enumerate(rows) if r["lang"] != "en"]
    res = chat(llm, [BACK.format(text=rows[i]["prompt"]) for i in idx], temperature=0.0, max_tokens=1024)
    for i, x in zip(idx, res):
        rows[i]["back"] = x[0]
    write_jsonl(D + "/templates_back.jsonl", rows)


def yes(s):
    s = s.split("</think>")[-1].strip().upper()
    return s.startswith("YES") or s.endswith("YES") or s.endswith("YES.")


STEM_EQUIV = """You are checking paraphrases for a multilingual survey. Respondents will see one version of the question together with this fixed answer scale:

{opts}

Original question:
\"\"\"{a}\"\"\"

Paraphrase:
\"\"\"{b}\"\"\"

Is the paraphrase a valid substitute for the original, i.e. would a respondent's answer on the fixed scale mean the same thing? It must refer to the same statement or topic and be compatible with the scale (same end points and direction; it must not name different numbers). Dropping survey-interview phrases such as "using this card" or "for each of the following statements" is fine.

Think briefly, then end with a single word: YES or NO."""

BACK_EQUIV = """A survey prompt was translated from English into another language and then translated back into English. Compare the original with the back-translation.

Original:
\"\"\"{a}\"\"\"

Back-translation:
\"\"\"{b}\"\"\"

Does the translation preserve the question's meaning, the answer options (same number, same meaning, same order and numbering) and the scale direction? Small wording differences are fine.

Think briefly, then end with a single word: YES or NO."""

_DIG = re.compile(r"\d+")


def numbers_ok(stem, orig, K):
    """Paraphrase may only mention numbers that appear in the original stem, or the scale end points 1 and K."""
    allowed = set(_DIG.findall(orig)) | {"1", str(K)}
    return set(_DIG.findall(stem)) <= allowed


def stage_check(a):
    """(1) stems: rule filter on numbers + judge; keep original + first T-1 accepted paraphrases.
    (2) translations (if back-translations exist): judge back-translation vs English source."""
    items = {it["qid"]: it for it in read_jsonl(D + "/items.jsonl")}
    stems = read_jsonl(D + "/stems.jsonl")
    llm = load_llm(a.judge_model if a.judge_think else a.check_model, **({"max_model_len": 8192} if a.judge_think else {}))
    think = True if a.judge_think else None
    mt = 3072 if a.judge_think else 4
    if a.part in ("stems", "both"):
        pr, key = [], []
        for s in stems:
            it = items[s["qid"]]; opts = render_options(it["options"])
            for j, st in enumerate(s["stems"][1:], 1):
                if numbers_ok(st, s["stems"][0], len(it["options"])):
                    pr.append(STEM_EQUIV.format(opts=opts, a=s["stems"][0], b=st)); key.append((s["qid"], j))
        res = chat(llm, pr, max_tokens=mt, think=think)
        ok = {s["qid"]: [] for s in stems}
        for (q, j), x in zip(key, res):
            ok[q].append((j, yes(x[0])))
        out = []
        for s in stems:
            good = [j for j, y in ok[s["qid"]] if y]
            chosen = [0] + good[:T - 1]
            filler = [j for j, y in ok[s["qid"]] if not y]  # rule-passing but judged NO; flagged
            chosen += filler[:T - len(chosen)]
            chosen += [j for j in range(1, len(s["stems"])) if j not in chosen][:T - len(chosen)]  # last resort
            out.append(dict(qid=s["qid"], chosen=chosen, n_equiv=len(good), n_rule=len(ok[s["qid"]]),
                            complete=len(good) >= T - 1 and len(chosen) == T))
        write_jsonl(D + "/stems_checked.jsonl", out)
        print("stems: complete items", sum(o["complete"] for o in out), "/", len(out), flush=True)
    if a.part in ("trans", "both") and jsonl_exists(D + "/templates_back.jsonl"):
        rows = read_jsonl(D + "/templates_back.jsonl")
        idx = [i for i, r in enumerate(rows) if r["lang"] != "en"]
        res = chat(llm, [BACK_EQUIV.format(a=rows[i]["en"], b=rows[i]["back"]) for i in idx], max_tokens=mt, think=think)
        for i, x in zip(idx, res):
            rows[i]["equiv"] = yes(x[0]); rows[i]["judge"] = x[0][-300:]
        for r in rows:
            r.setdefault("equiv", True)
            r["nums_ok"] = all(str(k) in r["prompt"] for k in ([1, 10] if r["K"] == 10 else range(1, r["K"] + 1)))
        write_jsonl(D + "/templates.jsonl", rows)
        print("translations equivalent:", sum(r["equiv"] for r in rows), "/", len(rows), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["para", "translate", "back", "check", "translate_rep", "qc", "translate_wide", "cue", "fix", "reverse"])
    ap.add_argument("--rep_stage", default="gemma", choices=["gemma", "qwen_sample"])
    ap.add_argument("--gen_model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--check_model", default="google/gemma-2-9b-it")
    ap.add_argument("--judge_model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--judge_think", action="store_true")
    ap.add_argument("--file", default="templates_wide.jsonl")
    ap.add_argument("--translator", default="qwen", choices=["qwen", "gemma"])
    ap.add_argument("--part", default="both", choices=["stems", "trans", "both"])
    a = ap.parse_args()
    dict(reverse=stage_reverse, fix=stage_fix, cue=stage_cue, translate_wide=stage_translate_wide, qc=stage_qc, translate_rep=stage_translate_rep, para=stage_para, translate=stage_translate, back=stage_back, check=stage_check)[a.stage](a)
