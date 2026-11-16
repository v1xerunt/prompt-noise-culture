"""Third, independent translator for the 16 extra languages: NLLB-200 3.3B (dedicated MT model, strong on low-resource).
Line by line; numbered option lines keep their number. Output: data/templates_wide_n.jsonl (16 languages, r = 2).
Usage: python translate_nllb.py"""
import os, re, sys
import torch
sys.path.insert(0, os.path.dirname(__file__))
from common import D, LANGS_EXTRA, local_snapshot, read_jsonl, write_jsonl

CODE = {"pt": "por_Latn", "id": "ind_Latn", "vi": "vie_Latn", "tr": "tur_Latn", "fa": "pes_Arab", "th": "tha_Thai",
        "el": "ell_Grek", "uk": "ukr_Cyrl", "bn": "ben_Beng", "ur": "urd_Arab", "tl": "tgl_Latn", "kk": "kaz_Cyrl",
        "sw": "swh_Latn", "am": "amh_Ethi", "my": "mya_Mymr", "mn": "khk_Cyrl"}
NUM = re.compile(r"^(\s*\d+\.\s+)(.+)$")


def main():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    path = local_snapshot("facebook/nllb-200-3.3B")
    tok = AutoTokenizer.from_pretrained(path, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda().eval()
    en = [r for r in read_jsonl(D + "/templates.jsonl") if r["lang"] == "en"]
    units = set()
    for r in en:
        for line in r["en"].split("\n"):
            m = NUM.match(line)
            if line.strip():
                units.add(m.group(2) if m else line.strip())
    units = sorted(units)
    print("unique English lines:", len(units), flush=True)
    out = []
    for lg in LANGS_EXTRA:
        tr = {}
        for i in range(0, len(units), 48):
            batch = units[i:i + 48]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=400).to("cuda")
            with torch.no_grad():
                gen = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(CODE[lg]), num_beams=4,
                                     max_new_tokens=400, no_repeat_ngram_size=4)
            for s, t in zip(batch, tok.batch_decode(gen, skip_special_tokens=True)):
                tr[s] = t
        for r in en:
            lines = []
            for line in r["en"].split("\n"):
                m = NUM.match(line)
                lines.append((m.group(1) + tr[m.group(2)]) if m else (tr[line.strip()] if line.strip() else line))
            out.append(dict(r, lang=lg, prompt="\n".join(lines), r=2))
        print("done", lg, "|", tr[units[0]][:80], flush=True)
    write_jsonl(D + "/templates_wide_n.jsonl", out)


if __name__ == "__main__":
    main()
