import os
import json
import glob
import subprocess
from pathlib import Path
from typing import Dict, Any, Tuple

import torch
from transformers import AutoTokenizer, BitsAndBytesConfig
from adapters import AutoAdapterModel

# =========================================================
# 0. 配置区：路径和常量（仿照 gemm_lora_eval.py）
# =========================================================

ROOT = Path(__file__).resolve().parents[0]

# 基础模型（和训练脚本一致）
BASE_MODEL = os.environ.get(
    "BASE_MODEL",
    "meta-llama/Meta-Llama-3-8B-Instruct",
)

# Pfeiffer 训练产物目录（里面有 pytorch_adapter.bin / adapter_config.json / tokenizer.json）
ADAPTER_DIR = str(ROOT / "output" / "gemm-size-cache-pfeiffer")
ADAPTER_NAME = "gemm_pfeiffer_seqbn"

# gemm_bench_json.exe 路径（跟 LoRA eval 一样）
GEMM_EXE = ROOT / "build" / "Release" / "gemm_bench_json.exe"

# 用来写临时 schedule_json 的文件（和原来的 LORA_JSON 类似）
PFEIFFER_JSON = ROOT / "gen" / "gemm" / "variant_pfeiffer_tmp.json"
PFEIFFER_JSON.parent.mkdir(parents=True, exist_ok=True)

# benchmark 日志输出目录（可以和 LoRA eval 用同一个）
LOG_DIR = ROOT / "logs" / "eval_new_sizes_pfeiffer"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# 你已经跑好的 bf_variant_*_{size}.json 存放目录
# 例如：logs/eval_new_sizes_bf    或  output/bf_variants
BF_DIR = ROOT / "logs" / "eval_new_sizes"  # 按你的实际路径改！

# 当前机器的 cache（和训练数据一致）
L1 = 32768
L2 = 1048576
L3 = 33554432

# 想测试的“新矩阵尺寸”
SIZES_TO_TEST = [
    (768, 768, 768),
    (1536, 1536, 1536),
    (3072, 1536, 1536),
    (4096, 1024, 2048),
]

# benchmark 公共参数（和 LoRA eval 一致）
MIN_TIME = "0.3"

# 和训练脚本同逻辑的 system prompt
SYS_PROMPT = (
    "You are a performance-tuning assistant for GEMM kernels.\n"
    "Given matrix sizes (m,n,k) and cache sizes (L1,L2,L3 in bytes),\n"
    "you must output ONLY a JSON object with a 'params' field\n"
    "containing the recommended schedule parameters."
)

# =========================================================
# 1. 复用 LoRA eval 的 run_bench / save 等工具函数
# =========================================================

def run_bench(schedule_json: Path, m: int, n: int, k: int, tag: str) -> float:
    """
    调用 gemm_bench_json.exe 跑一次 benchmark，返回 GFLOPs。
    （完全照抄你 LoRA eval 里的实现）
    """
    size_str = f"{m}x{n}x{k}"
    out_path = LOG_DIR / f"{tag}_{m}x{n}x{k}.json"

    cmd = [
        str(GEMM_EXE),
        f"--schedule_json={schedule_json}",
        f"--sizes={size_str}",
        f"--benchmark_min_time={MIN_TIME}",
        "--benchmark_out_format=json",
        f"--benchmark_out={out_path}",
        "--benchmark_format=json",
    ]

    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, check=True)

    with open(out_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    benches = data.get("benchmarks", [])
    if not benches:
        raise RuntimeError(f"No benchmarks in {out_path}")

    gflops = benches[0].get("GFLOPs", None)
    if gflops is None:
        raise RuntimeError(f"No GFLOPs in {out_path}")

    return float(gflops)


def save_variant_params(path: Path, params: dict):
    """
    和 LoRA eval 一样：直接把 params 当成 schedule_json 顶层对象写入。
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)


def normalize_params(p: Dict[str, Any]) -> Dict[str, Any]:
    """把 0/1 转成 true/false，数值转成 int——照抄 LoRA eval 的逻辑。"""
    bool_keys = ["USE_AVX2", "OMP_COLLAPSE_IJ", "PACK_B", "HANDLE_TAILS"]
    out = {}
    for k, v in p.items():
        if k in bool_keys:
            out[k] = bool(int(v)) if isinstance(v, (int, str)) else bool(v)
        else:
            out[k] = int(v) if isinstance(v, (int, float, str)) else v
    return out

def quick_generate(tokenizer, model, device, m, n, k, use_adapter: bool):
    if not use_adapter:
        # 关闭适配器栈，只用 base 模型
        model.set_active_adapters(None)
        print("\n[DEBUG] Adapters disabled, using BASE model only.\n")
    else:
        model.set_active_adapters(ADAPTER_NAME)
        print("\n[DEBUG] Using adapter:", model.active_adapters, "\n")

    prompt = build_inference_prompt(m, n, k)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    temperature=0.0,
                )
        else:
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
                temperature=0.0,
                )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("========== QUICK GENERATE (use_adapter =", use_adapter, ") ==========")
    print(text)
    print("=================================================================\n")



# =========================================================
# 2. 加载 Pfeiffer 模型（adapters + 4bit NF4）
# =========================================================

def load_tokenizer_and_model():
    print("Adapter dir:", ADAPTER_DIR)

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    print("Loading base model:", BASE_MODEL)
    model = AutoAdapterModel.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
    )

    print("Loading Pfeiffer adapter:", ADAPTER_NAME)
    model.load_adapter(ADAPTER_DIR, load_as=ADAPTER_NAME)
    model.set_active_adapters(ADAPTER_NAME)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    model.to(device)
    model.eval()

    return tokenizer, model, device


# =========================================================
# 3. prompt 构建 + 用 Pfeiffer 推荐参数
# =========================================================

def build_inference_prompt(m: int, n: int, k: int) -> str:
    """
    模拟训练时的样本格式：
      <|system|> SYS_PROMPT
      <|user|>  {...}
      <|assistant|>  ← 让模型从这里补 {"params": {...}}
    """
    user = {
        "task": "recommend_best_schedule_for_size_and_cache",
        "instruction": (
            "Given GEMM problem size (m,n,k) and cache sizes, "
            "recommend the best schedule parameters."
        ),
        "input": {
            "m": m,
            "n": n,
            "k": k,
            "L1": L1,
            "L2": L2,
            "L3": L3,
        },
    }

    prompt = (
        f"<|system|>\n{SYS_PROMPT}\n"
        f"<|user|>\n{json.dumps(user, ensure_ascii=False)}\n"
        f"<|assistant|>\n"
    )
    return prompt


def recommend_params_pfeiffer(tokenizer, model, device, m: int, n: int, k: int) -> Dict[str, Any]:
    prompt = build_inference_prompt(m, n, k)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=0.0,
                )
        else:
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
                temperature=0.0,
            )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n================ FULL MODEL OUTPUT ================")
    print(full_text)
    print("===================================================\n")

    # 只取 assistant 段
    if "<|assistant|>" in full_text:
        assistant_text = full_text.split("<|assistant|>")[-1]
    else:
        assistant_text = full_text

    print("=============== ASSISTANT SEGMENT ================")
    print(assistant_text)
    print("===================================================\n")

    candidate = assistant_text.strip()

    # 找第一个 JSON 起始符
    first = candidate.find("{")
    if first == -1:
        raise RuntimeError(f"Cannot find '{{' in model output:\n{candidate}")

    candidate = candidate[first:].strip()

    print("=============== RAW JSON CANDIDATE ===============")
    print(candidate)
    print("===================================================\n")

    # 尝试解析 JSON
    import json
    from json import JSONDecodeError

    try:
        obj = json.loads(candidate)
    except JSONDecodeError as e:
        print("[WARN] JSON decode error:", e)
        print("Trying to trim to e.pos =", e.pos)

        trimmed = candidate[:e.pos].strip()

        print("=============== TRIMMED JSON =====================")
        print(trimmed)
        print("===================================================\n")

        obj = json.loads(trimmed)

    if isinstance(obj, dict) and "params" in obj:
        obj = obj["params"]

    print("=============== FINAL PARSED PARAMS ===============")
    print(obj)
    print("===================================================\n")

    return obj



# =========================================================
# 4. baseline：从 bf_variant_*_{size}.json 里拿最优 GFLOPs
# =========================================================

def best_bf_gflops_for_size(m: int, n: int, k: int) -> Tuple[float, str]:
    """
    直接读取你之前已经跑好的 bf_variant_XXX_{size}.json，
    里面都有 benchmarks[0].GFLOPs。
    """
    size_str = f"{m}x{n}x{k}"
    pattern = str(BF_DIR / f"bf_variant_*_{size_str}.json")
    paths = glob.glob(pattern)
    if not paths:
        raise RuntimeError(f"No bf_variant_* files match pattern: {pattern}")

    best = -1.0
    best_path = None
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        benches = data.get("benchmarks", [])
        if not benches:
            continue
        g = benches[0].get("GFLOPs", None)
        if g is None:
            continue
        g = float(g)
        if g > best:
            best = g
            best_path = p

    if best_path is None:
        raise RuntimeError(f"No valid GFLOPs found in {pattern}")

    return best, best_path


# =========================================================
# 5. 主逻辑：不再做暴力搜索，只用现成 bf 结果 + Pfeiffer
# =========================================================

def main():
    print("GEMM exe:", GEMM_EXE)
    print("LOG_DIR:", LOG_DIR)
    print("BF_DIR:", BF_DIR)
    print("SIZES_TO_TEST:", SIZES_TO_TEST)
    print()

    tokenizer, model, device = load_tokenizer_and_model()

    # 先在 768x768x768 上做一次 sanity check
    quick_generate(tokenizer, model, device, 768, 768, 768, use_adapter=False)
    quick_generate(tokenizer, model, device, 768, 768, 768, use_adapter=True)


    summary = []

    for (m, n, k) in SIZES_TO_TEST:
        print("=" * 80)
        print(f"Testing size {m}x{n}x{k} with BF-logs + Pfeiffer")
        print("=" * 80)

        # ---------- 1) baseline：从 bf_variant_* 里找最优 ----------
        best_gflops, best_path = best_bf_gflops_for_size(m, n, k)
        print(f"[BF] Best GFLOPs: {best_gflops:.3e}")
        print(f"[BF] From file: {Path(best_path).name}")

        # ---------- 2) Pfeiffer 推荐 ----------
        raw_params = recommend_params_pfeiffer(tokenizer, model, device, m, n, k)
        params = normalize_params(raw_params)

        print("\n[Pfeiffer] Recommended params:")
        print(json.dumps(params, indent=2, ensure_ascii=False))

        save_variant_params(PFEIFFER_JSON, params)
        pfeiffer_gflops = run_bench(PFEIFFER_JSON, m, n, k, "pfeiffer")

        ratio = pfeiffer_gflops / best_gflops if best_gflops > 0 else None

        print(f"\n[Pfeiffer] GFLOPs: {pfeiffer_gflops:.3e}")
        print(f"[Pfeiffer] Pfeiffer / Best: {ratio:.3f}")

        summary.append({
            "m": m, "n": n, "k": k,
            "best": best_gflops,
            "pfeiffer": pfeiffer_gflops,
            "ratio": ratio,
        })

    # ---------- 汇总 ----------
    print("\n" + "#" * 80)
    print("Summary:")
    for r in summary:
        print(
            f"Size {r['m']}x{r['n']}x{r['k']}: "
            f"best={r['best']:.3e}, "
            f"pfeiffer={r['pfeiffer']:.3e}, "
            f"ratio={r['ratio']:.3f}"
        )
    print("#" * 80)


if __name__ == "__main__":
    main()
