"""Measure tokenizer fertility and premium for English, MSA Arabic and Persian on 900 parallel Belebele passages."""
import json, sys, statistics, re
from pathlib import Path

out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
langs = {"eng": "eng_Latn", "arb": "arb_Arab", "pes": "pes_Arab"}

def load_flores():
    from datasets import load_dataset
    texts = {}
    for k, code in langs.items():
        ds = load_dataset("openlanguagedata/flores_plus", code, split="dev", trust_remote_code=True)
        texts[k] = ds["text"]
    return texts

def hf_tokenizer(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)

def main():
    # Belebele (facebook/belebele): 900 parallel passages per language (FLORES-derived). Ungated.
    import urllib.request
    texts = {}
    for k, code in langs.items():
        url = f"https://huggingface.co/datasets/facebook/belebele/resolve/main/data/{code}.jsonl"
        raw = urllib.request.urlopen(url, timeout=120).read().decode("utf-8")
        rows = [json.loads(l) for l in raw.splitlines() if l.strip()]
        rows.sort(key=lambda r: (r["link"], r["question_number"]))
        texts[k] = [r["flores_passage"] for r in rows]
    print("belebele rows", {k: len(v) for k, v in texts.items()}, "sample", texts["pes"][0][:60])
    import tiktoken
    toks = {
        "gpt2": tiktoken.get_encoding("gpt2").encode,
        "cl100k_base (GPT-3.5/GPT-4)": tiktoken.get_encoding("cl100k_base").encode,
        "o200k_base (GPT-4o)": tiktoken.get_encoding("o200k_base").encode,
    }
    hf = {
        "Qwen2.5-7B": "Qwen/Qwen2.5-7B",
        "Qwen3-8B": "Qwen/Qwen3-8B",
        "Llama-3.1-8B": "unsloth/Meta-Llama-3.1-8B",
        "Gemma-2-9B": "unsloth/gemma-2-9b",
        "Mistral-7B-v0.1": "mistralai/Mistral-7B-v0.1",
        "Jais-13b": "inceptionai/Jais-13b",
        "Fanar-1-9B": "QCRI/Fanar-1-9B",
        "Aya-Expanse-8B": "CohereForAI/aya-expanse-8b",
        "Aya-23-8B": "CohereForAI/aya-23-8B",
        "marma-o1": "inceptionai/marma-o1",
        "Gemma-3-12B": "google/gemma-3-12b-it",
    }
    for name, repo in hf.items():
        try:
            tk = hf_tokenizer(repo)
            toks[name] = lambda s, tk=tk: tk.encode(s, add_special_tokens=False)
        except Exception as e:
            print("skip", name, repr(e)[:120])
    results = []
    n = min(len(v) for v in texts.values())
    for name, enc in toks.items():
        row = {"tokenizer": name, "n": n}
        for k in langs:
            tt = texts[k][:n]
            toks_counts = [len(enc(s)) for s in tt]
            words = [len(s.split()) for s in tt]
            chars = [len(s) for s in tt]
            row[k] = {
                "tokens_per_word": round(sum(toks_counts) / sum(words), 3),
                "chars_per_token": round(sum(chars) / sum(toks_counts), 3),
                "tokens_per_sentence": round(sum(toks_counts) / n, 2),
                "words_per_sentence": round(sum(words) / n, 2),
                "chars_per_sentence": round(sum(chars) / n, 2),
            }
        for k in ("arb", "pes"):
            ratios = [len(enc(a)) / len(enc(e)) for a, e in zip(texts[k][:n], texts["eng"][:n])]
            row[k]["premium_vs_eng_per_sentence"] = round(statistics.mean(ratios), 3)
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

if __name__ == "__main__":
    main()
