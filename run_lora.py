# run_best_cache.py
import json, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
ADAPTER    = "output/gemm-size-cache2best-lora"

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)

tok = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_cfg,
    device_map="cuda",
)
model = PeftModel.from_pretrained(base, ADAPTER, device_map="cuda")
model.eval()

SYS = (
    "You are a performance-tuning assistant for GEMM kernels. "
    "Given matrix size (m,n,k) and cache sizes (L1,L2,L3 in bytes), "
    "output ONLY a JSON object with a 'params' field."
)

def extract_first_json(text: str):
    """从 text 中提取第一个完整 JSON 对象并解析成 dict。"""
    start = text.find("{")
    if start == -1:
        raise ValueError("No '{' found in generation")

    depth = 0
    end = None
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break

    if end is None:
        raise ValueError("No complete JSON object found")

    snippet = text[start:end]
    return json.loads(snippet)


def recommend_params(m, n, k, L1, L2, L3):
    user = {
        "task": "recommend_best_schedule_for_size_and_cache",
        "m": m, "n": n, "k": k,
        "L1": L1, "L2": L2, "L3": L3,
    }
    prompt = (
        f"<|system|>\n{SYS}\n"
        f"<|user|>\n{json.dumps(user,ensure_ascii=False)}\n"
        f"<|assistant|>\n"
    )
    ids = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **ids,
            max_new_tokens=256,
            do_sample=False,
            temperature=0.0,
        )
    gen = tok.decode(
        out[0][ids["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()
    # 关键：只取第一个合法 JSON
    try:
        obj = extract_first_json(gen)
    except Exception as e:
        print("[WARN] parse error:", e)
        print("raw:", gen)
        return None
    return obj


if __name__ == "__main__":
    # 这里先用你当前机器的 cache 大小（可以从 gemm_all_rows.csv 里看 L1/L2/L3）
    L1 = 32768   # 示例，按实际改
    L2 = 1048576
    L3 = 33554432

    for size in [(512,512,512), (1024,1024,1024), (2048,1024,512), (2048,2048,2048)]:
        m,n,k = size
        ans = recommend_params(m,n,k,L1,L2,L3)
        print(f"\nSize {m}x{n}x{k}, caches={L1,L2,L3} →")
        print(json.dumps(ans, indent=2, ensure_ascii=False))
