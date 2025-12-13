import os
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel
import peft.utils.integrations as peft_integrations


# ======================= 配置区 =======================

# 和训练时一样的基底模型
BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

# 训练用的数据集路径（和 train_prefix_4bit_assistant_mask.py 一致）
DATA_PATH = r"C:\Users\10107\Desktop\unionLLM\high-performance-compiler-design-modify\data\dataset\gemm_size_cache2best.jsonl"

# prefix 训练输出目录（OUT_DIR）
PREFIX_DIR = r"C:\Users\10107\Desktop\unionLLM\high-performance-compiler-design-modify\output\gemm-size-cache2best-prefix"

# 最多验证多少条训练样本（可以改成 None 走完整个 train set）
MAX_EXAMPLES = 30

MAX_NEW_TOKENS = 256
MAX_LENGTH = 512

L1, L2, L3 = 32768, 1048576, 33554432


# 和我们 masked 版本训练脚本里一样的 SYS_PROMPT
SYS_PROMPT = """
You are a performance-tuning assistant for GEMM kernels.

Given matrix size (m,n,k) and cache sizes (L1,L2,L3 in bytes),
you MUST output ONLY a JSON object with EXACTLY the following structure:

{
  "params": {
    "MB": <int>,
    "NB": <int>,
    "KB": <int>,
    "MR": <int>,
    "NR": <int>,
    "UNROLL_K": <int>,
    "VEC_WIDTH": <int>,
    "USE_AVX2": <0 or 1>,
    "NUM_THREADS": <int>,
    "OMP_COLLAPSE_IJ": <0 or 1>,
    "PACK_B": <0 or 1>,
    "ALIGN_BYTES": <int>,
    "PREFETCH_DIST": <int>,
    "HANDLE_TAILS": <0 or 1>
  }
}

Do NOT output any other keys.
Do NOT output any explanations, comments, or text outside the JSON.
""".strip()


def fmt_prompt_for_inference(ex: Dict[str, Any]) -> str:
    """
    和训练时保持一致的 S + U，但 **不加 gold assistant 段**，
    用于 free-generation。
    """
    user = {
        "task": "recommend_best_schedule_for_size_and_cache",
        "instruction": ex.get(
            "instruction",
            "Given GEMM problem size (m,n,k) and cache sizes, recommend the best schedule parameters.",
        ),
        "input": ex["input"],
    }
    prompt = (
        f"<|system|>\n{SYS_PROMPT}\n"
        f"<|user|>\n{json.dumps(user, ensure_ascii=False)}\n"
        f"<|assistant|>\n"
    )
    return prompt


# ======================= 动态 cache 兼容 patch =======================

# peft 0.17.1 + transformers 4.57 的 DynamicCache 兼容补丁
_original_map_cache_to_layer_device_map = peft_integrations.map_cache_to_layer_device_map


def safe_map_cache_to_layer_device_map(model, cache):
    if not (hasattr(cache, "key_cache") and hasattr(cache, "value_cache")):
        # 新版 cache 没 key_cache/value_cache，直接跳过
        return cache
    return _original_map_cache_to_layer_device_map(model, cache)


peft_integrations.map_cache_to_layer_device_map = safe_map_cache_to_layer_device_map


# ======================= 加载模型 & 数据 =======================

def load_tokenizer_and_model():
    print("Loading tokenizer from PREFIX_DIR:", PREFIX_DIR)
    tokenizer = AutoTokenizer.from_pretrained(PREFIX_DIR, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("Loading base model:", BASE_MODEL)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
    )

    print("Loading Prefix adapter from:", PREFIX_DIR)
    model = PeftModel.from_pretrained(base, PREFIX_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    return tokenizer, model, device


def load_train_dataset():
    print("Loading train dataset from:", DATA_PATH)
    raw = load_dataset("json", data_files=DATA_PATH, split="train")
    return raw


# ======================= 解析模型输出中的 JSON =======================

def parse_params_from_output(full_text: str) -> Dict[str, Any] | None:
    """
    给整个 decode 后的文本，截出 assistant 段里的第一个 JSON，并解析。
    解析失败返回 None。
    """
    if "<|assistant|>" in full_text:
        assistant_text = full_text.split("<|assistant|>")[-1]
    else:
        assistant_text = full_text

    candidate = assistant_text.strip()

    first = candidate.find("{")
    if first == -1:
        print("[WARN] No '{' in assistant segment.")
        return None
    candidate = candidate[first:].strip()

    # 简单的尝试：直接 json.loads；如果失败尝试裁剪
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as e:
        print("[WARN] JSON decode error at pos", e.pos, "— trying trimmed text")
        trimmed = candidate[:e.pos].strip()
        try:
            obj = json.loads(trimmed)
        except Exception as e2:
            print("[WARN] Second JSON parse failed:", repr(e2))
            return None

    if isinstance(obj, dict) and "params" in obj:
        return obj["params"]
    elif isinstance(obj, dict):
        # 没有 params 包一层也认
        return obj
    else:
        print("[WARN] Parsed JSON is not a dict:", type(obj))
        return None


# ======================= 评估逻辑 =======================

def compare_params(gold: Dict[str, Any], pred: Dict[str, Any]) -> Tuple[bool, Dict[str, bool]]:
    """
    对每个 key 做严格相等比较，返回：
      - overall_exact: 所有 key 都匹配？
      - per_key_result: 每个 key 的 True/False
    多余的 key 直接视为 mismatch。
    """
    keys = set(gold.keys()) | set(pred.keys())
    per_key = {}
    all_ok = True

    for k in sorted(keys):
        g = gold.get(k, None)
        p = pred.get(k, None)

        # 简单起见：转成 int 再比（bool 也可以 cast）
        try:
            if isinstance(g, bool):
                g_norm = int(g)
            else:
                g_norm = int(g)
        except Exception:
            g_norm = g

        try:
            if isinstance(p, bool):
                p_norm = int(p)
            else:
                p_norm = int(p)
        except Exception:
            p_norm = p

        ok = (g_norm == p_norm)
        per_key[k] = ok
        if not ok:
            all_ok = False

    return all_ok, per_key


def main():
    tokenizer, model, device = load_tokenizer_and_model()
    train_ds = load_train_dataset()

    n_total = len(train_ds)
    n_eval = n_total if MAX_EXAMPLES is None else min(MAX_EXAMPLES, n_total)

    print(f"\nEvaluating on {n_eval} / {n_total} training examples (free generation)...\n")

    n_parsed = 0
    n_exact = 0
    key_correct_count: Dict[str, int] = {}
    key_total_count: Dict[str, int] = {}

    for idx in range(n_eval):
        ex = train_ds[idx]
        prompt = fmt_prompt_for_inference(ex)
        gold_params = ex["output"]["params"] if "params" in ex["output"] else ex["output"]

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_LENGTH,
        ).to(device)

        with torch.no_grad():
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=False,
                        temperature=0.0,
                    )
            else:
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    temperature=0.0,
                )

        full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        pred_params = parse_params_from_output(full_text)

        print("=" * 80)
        print(f"[Example {idx}] input size:", ex["input"])
        print("- Gold params:")
        print(json.dumps(gold_params, indent=2))
        if pred_params is None:
            print("- Pred params: <PARSE FAILED>")
            continue

        n_parsed += 1
        print("- Pred params:")
        print(json.dumps(pred_params, indent=2))

        exact, per_key = compare_params(gold_params, pred_params)
        print("- Per-key match:", per_key)
        print("- Exact match:", exact)

        if exact:
            n_exact += 1

        # 统计每个 key 的准确率
        for k, ok in per_key.items():
            key_total_count[k] = key_total_count.get(k, 0) + 1
            if ok:
                key_correct_count[k] = key_correct_count.get(k, 0) + 1

    print("\n" + "#" * 80)
    print("Summary on train set (free generation from <|assistant|>):")
    print("Examples evaluated:", n_eval)
    print("Parsed JSON successfully:", n_parsed)
    print("Exact full-params match:", n_exact)
    if n_parsed > 0:
        print(f"Exact match rate over parsed examples: {n_exact / n_parsed:.3f}")
    print("\nPer-key accuracy (only over parsed examples):")
    for k in sorted(key_total_count.keys()):
        acc = key_correct_count.get(k, 0) / key_total_count[k]
        print(f"  {k}: {acc:.3f}")
    print("#" * 80)


if __name__ == "__main__":
    main()
