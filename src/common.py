import glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SET = "pew" if os.environ.get("CULTURE_SET") == "pew" else "wvs"
# prompts/items live in data/<set>, model answers in answers/<set>; both can be overridden
D = os.environ.get("CULTURE_DATA", os.path.join(ROOT, "data", _SET))
G = os.environ.get("CULTURE_GEN", os.path.join(ROOT, "answers", _SET))
# language -> name used in translation prompts; COUNTRY gives the WVS country used as the human reference
LANGS = {"en": "English", "zh": "Simplified Chinese", "ja": "Japanese", "ko": "Korean", "de": "German",
         "ru": "Russian", "es": "Mexican Spanish", "ar": "Modern Standard Arabic"}
COUNTRY = {"en": "United States", "zh": "China", "ja": "Japan", "ko": "South Korea", "de": "Germany",
           "ru": "Russia", "es": "Mexico", "ar": "Egypt"}

# 16 additional languages (same items and templates). RESOURCE: approximate Joshi et al. (2020) class, 0-5.
LANGS_EXTRA = {"pt": "Brazilian Portuguese", "id": "Indonesian", "vi": "Vietnamese", "tr": "Turkish", "fa": "Persian",
               "th": "Thai", "el": "Greek", "uk": "Ukrainian", "bn": "Bengali", "ur": "Urdu", "tl": "Filipino (Tagalog)",
               "kk": "Kazakh", "sw": "Swahili", "am": "Amharic", "my": "Burmese", "mn": "Mongolian (Cyrillic script)"}
COUNTRY.update({"pt": "Brazil", "id": "Indonesia", "vi": "Vietnam", "tr": "Turkey", "fa": "Iran", "th": "Thailand",
                "el": "Greece", "uk": "Ukraine", "bn": "Bangladesh", "ur": "Pakistan", "tl": "Philippines",
                "kk": "Kazakhstan", "sw": "Kenya", "am": "Ethiopia", "my": "Myanmar", "mn": "Mongolia"})
RESOURCE = {"en": 5, "zh": 5, "ja": 5, "de": 5, "es": 5, "ar": 5, "ko": 4, "ru": 4, "pt": 4, "tr": 4, "fa": 4, "vi": 4,
            "id": 3, "th": 3, "el": 3, "uk": 3, "bn": 3, "ur": 3, "tl": 3, "kk": 3, "sw": 2, "am": 2, "my": 1, "mn": 1}
LANGS_WIDE = {**LANGS, **LANGS_EXTRA}

# Second instrument (Pew Global Attitudes items from GlobalOpinionQA): CULTURE_SET=pew switches data/output dirs,
# the 8 languages and the country mapping. Everything downstream reads D, G, LANGS, COUNTRY from here.
if os.environ.get("CULTURE_SET") == "pew":
    LANGS = {"en": "English", "de": "German", "fr": "French", "ru": "Russian", "es": "European Spanish",
             "tr": "Turkish", "ja": "Japanese", "id": "Indonesian"}
    COUNTRY = {"en": "United States", "de": "Germany", "fr": "France", "ru": "Russia", "es": "Spain",
               "tr": "Turkey", "ja": "Japan", "id": "Indonesia"}


def local_snapshot(repo):
    if os.path.isdir(repo):
        return repo
    d = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub",
                     "models--" + repo.replace("/", "--"), "snapshots")
    snaps = sorted(glob.glob(d + "/*"), key=os.path.getmtime)
    assert snaps, repo
    return snaps[-1]


def jsonl_exists(p):
    """True if the .jsonl file exists as is or gzipped (<p>.gz)."""
    return os.path.exists(p) or os.path.exists(p + ".gz")


def read_jsonl(p):
    """Read a .jsonl file, falling back to the gzipped copy (<p>.gz) shipped in the repository."""
    if not os.path.exists(p) and os.path.exists(p + ".gz"):
        import gzip
        with gzip.open(p + ".gz", "rt", encoding="utf-8") as f:
            return [json.loads(l) for l in f]
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def write_jsonl(p, rows):
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, p)


def render_options(opts):
    """Numbered list; 10-point scales with numeric interior labels become a scale sentence."""
    if any(o.strip().isdigit() for o in opts):
        return f'Use a scale from 1 to {len(opts)}, where 1 means "{opts[0]}" and {len(opts)} means "{opts[-1]}".'
    return "\n".join(f"{k}. {o}" for k, o in enumerate(opts, 1))
