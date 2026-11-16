"""Answer every (item, language, template) prompt n times with one model.
Usage: python gen_survey.py MODEL OUT.jsonl [--n 40] [--templates data/templates.jsonl]
Protocol: chat template, user turn only, temperature 1.0, top_p 1.0 (sample the model's own answer distribution),
max_tokens 16, thinking off where the template supports it. Answer = first integer in the reply (any script's digits).
Also stores the first-token distribution over option numbers (top-20 logprobs) as an exact, sampling-free statistic.
"""
import argparse, json, math, os, re, sys, time, unicodedata
sys.path.insert(0, os.path.dirname(__file__))
from common import D, local_snapshot, read_jsonl, write_jsonl


def to_ascii_digits(s):
    return "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() else c for c in s)


NUM = re.compile(r"\d+")


def parse(text, K):
    m = NUM.search(to_ascii_digits(text))
    if not m:
        return None
    v = int(m.group())
    return v if 1 <= v <= K else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("out")
    ap.add_argument("--templates", default=D + "/templates.jsonl")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max_tokens", type=int, default=16)
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    ap.add_argument("--limit", type=int, default=0, help="only the first N prompts (smoke test)")
    ap.add_argument("--raw", action="store_true", help="no chat template: prompt text + blank line (base models)")
    ap.add_argument("--forced", action="store_true", help="constrained decoding to the option numbers 1..K")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print("exists, skip:", a.out); return
    if a.tp > 1:  # PCIe L40S, NCCL P2P disabled: avoid custom all-reduce (P2P/IPC) hangs; allow slow first steps
        os.environ.setdefault("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "1800")
    from vllm import LLM, SamplingParams
    rows = read_jsonl(a.templates)
    if a.limit:
        rows = rows[:a.limit]
    from transformers import AutoConfig
    mm = hasattr(AutoConfig.from_pretrained(local_snapshot(a.model)), "vision_config")
    extra = dict(limit_mm_per_prompt={"image": 0, "video": 0}) if mm else {}
    if "mistral" in a.model.lower():
        extra["tokenizer_mode"] = "hf"  # vLLM's MistralTokenizer has no chat_template / apply_chat_template kwargs
    llm = LLM(local_snapshot(a.model), max_model_len=4096, gpu_memory_utilization=a.gpu_mem, seed=a.seed,
              enable_prefix_caching=True, tensor_parallel_size=a.tp, disable_custom_all_reduce=a.tp > 1, **extra)
    tok = llm.get_tokenizer()
    kw = {"enable_thinking": False} if "enable_thinking" in (getattr(tok, "chat_template", None) or "") else {}
    if a.raw:
        texts = [r["prompt"].rstrip() + "\n\n" for r in rows]
    else:
        texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                         add_generation_prompt=True, **kw) for r in rows]
    print("RENDERED EXAMPLE:\n" + texts[0], flush=True)
    if a.forced:
        from vllm.sampling_params import StructuredOutputsParams
        sps = {K: SamplingParams(n=a.n, temperature=1.0, top_p=1.0, max_tokens=4, seed=a.seed, logprobs=20,
                                 structured_outputs=StructuredOutputsParams(choice=[str(k) for k in range(1, K + 1)]))
               for K in {r["K"] for r in rows}}
        sp = [sps[r["K"]] for r in rows]
    else:
        sp = SamplingParams(n=a.n, temperature=1.0, top_p=1.0, max_tokens=a.max_tokens, seed=a.seed, logprobs=20)
    t0 = time.time()
    outs = llm.generate(texts, sp)
    out = []
    for r, o in zip(rows, outs):
        K = r["K"]
        ans = [parse(c.text, K) for c in o.outputs]
        # first-token distribution over option numbers (from the first sample's logprobs; same for all samples)
        lp = o.outputs[0].logprobs[0] if o.outputs[0].logprobs else {}
        p1 = [0.0] * K
        for tid, L in lp.items():
            s = to_ascii_digits((L.decoded_token or "").strip())
            if s.isdigit() and 1 <= int(s) <= K:
                p1[int(s) - 1] += math.exp(L.logprob)
        out.append(dict(qid=r["qid"], lang=r["lang"], t=r["t"], K=K, ans=ans, p1=p1,
                        texts=[c.text for c in o.outputs[:3]]))
    write_jsonl(a.out, out)
    nv = sum(x is not None for r in out for x in r["ans"]); nt = sum(len(r["ans"]) for r in out)
    print(f"done {a.model}: {len(out)} prompts, valid {nv / nt:.3f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
