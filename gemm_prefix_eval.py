import os
import json
import glob
import subprocess
from pathlib import Path
from typing import Dict, Any, Tuple, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import peft.utils.integrations as peft_integrations


# =========================================================
# 0. 配置区：路径和常量
# =========================================================

ROOT = Path(__file__).resolve().parents[0]

# 基础模型（和训练脚本一致）
BASE_MODEL = os.environ.get(
    "BASE_MODEL",
    "meta-llama/Meta-Llama-3-8B-Instruct",
)

# 👉 换成你「数字版 prefix 训练」的输出目录
#   （就是 train_prefix_4bit_numbers.py 里的 OUT_DIR）
PREFIX_DIR = str(ROOT / "output" / "gemm-prefix-numbers")

# gemm_bench_json.exe 路径（跟 LoRA / Pfeiffer eval 一样）
GEMM_EXE = ROOT / "build" / "Release" / "gemm_bench_json.exe"

# 用来写临时 schedule_json 的文件
PREFIX_JSON = ROOT / "gen" / "gemm" / "variant_prefix_numbers_tmp.json"
PREFIX_JSON.parent.mkdir(parents=True, exist_ok=True)

# benchmark 日志输出目录
LOG_DIR = ROOT / "logs" / "eval_prefix_numbers"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# 你已经跑好的 bf_variant_*_{size}.json 存放目录
# （暴力搜索结果，用来当 baseline）
BF_DIR = ROOT / "logs" / "eval_new_sizes"   # 按你的实际路径改

# 当前机器 cache（和训练数据保持一致）
L1 = 32768
L2 = 1048576
L3 = 33554432

# 要测试的矩阵尺寸（可以按需改）
SIZES_TO_TEST: List[Tuple[int, int, int]] = [
    (768, 768, 768),
    (1536, 1536, 1536),
    (3072, 1536, 1536),
    (4096, 1024, 2048),
]

# benchmark 公共参数
MIN_TIME = "0.3"

# 数字输出的固定顺序（必须与训练脚本完全一致）
PARAM_ORDER = [
    "MB",
    "NB",
    "KB",
    "MR",
    "NR",
    "UNROLL_K",
    "VEC_WIDTH",
    "USE_AVX2",
    "NUM_THREADS",
    "OMP_COLLAPSE_IJ",
    "PACK_B",
    "ALIGN_BYTES",
    "PREFETCH_DIST",
    "HANDLE_TAILS",
]

# 和数字版训练脚本一致的 SYS_PROMPT
SYS_PROMPT = """
You are a performance-tuning assistant for GEMM kernels.

Given GEMM problem size (m,n,k) and cache sizes (L1,L2,L3 in bytes),
you must output ONLY a single line of space-separated integers.

The 14 integers must be, IN THIS EXACT ORDER:

MB NB KB MR NR UNROLL_K VEC_WIDTH USE_AVX2 NUM_THREADS OMP_COLLAPSE_IJ PACK_B ALIGN_BYTES PREFETCH_DIST HANDLE_TAILS

Do NOT output anything else. No JSON, no explanations, no extra text.
""".strip()


# =========================================================
# 0.5 DynamicCache 兼容补丁（peft 0.17.1 + transformers 4.57）
# =========================================================

_original_map_cache_to_layer_device_map = peft_integrations.map_cache_to_layer_device_map


def safe_map_cache_to_layer_device_map(model, cache):
    """
    新版 transformers 的 DynamicCache 可能没有 key_cache / value_cache，
    这里做一层兼容处理：如果没有，就直接跳过 remap。
    """
    if not (hasattr(cache, "key_cache") and hasattr(cache, "value_cache")):
        return cache
    return _original_map_cache_to_layer_device_map(model, cache)


peft_integrations.map_cache_to_layer_device_map = safe_map_cache_to_layer_device_map


# =========================================================
# 1. benchmark 工具函数
# =========================================================

def run_bench(schedule_json: Path, m: int, n: int, k: int, tag: str) -> float:
    """
    调用 gemm_bench_json.exe 跑一次 benchmark，返回 GFLOPs。
    """
    size_str = f"{m}x{n}x{k}"
    out_path = LOG_DIR / f"{tag}_{size_str}.json"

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
    schedule_json 顶层就是 params 字典（和 LoRA / Pfeiffer eval 一样）。
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)


def normalize_params(p: Dict[str, Any]) -> Dict[str, Any]:
    """
    把 0/1 → True/False，数值统一成 int。
    """
    bool_keys = ["USE_AVX2", "OMP_COLLAPSE_IJ", "PACK_B", "HANDLE_TAILS"]
    out = {}
    for k, v in p.items():
        if k in bool_keys:
            out[k] = bool(int(v)) if isinstance(v, (int, str)) else bool(v)
        else:
            out[k] = int(v) if isinstance(v, (int, float, str)) else v
    return out


def best_bf_gflops_for_size(m: int, n: int, k: int) -> Tuple[float, str]:
    """
    读取你之前已经跑好的 bf_variant_XXX_{size}.json，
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
        gflops = benches[0].get("GFLOPs", None)
        if gflops is None:
            continue
        gflops = float(gflops)
        if gflops > best:
            best = gflops
            best_path = p

    if best_path is None:
        raise RuntimeError(f"No valid GFLOPs found in {pattern}")

    return best, best_path


# =========================================================
# 2. 加载 Prefix-Tuning 数字模型
# =========================================================

def load_tokenizer_and_model():
    print("Prefix dir:", PREFIX_DIR)

    tokenizer = AutoTokenizer.from_pretrained(PREFIX_DIR, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
    )

    model = PeftModel.from_pretrained(base_model, PREFIX_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print("Using device:", device)
    return tokenizer, model, device


# =========================================================
# 3. 构造推理 prompt + 解析数字
# =========================================================

def build_inference_prompt(m: int, n: int, k: int) -> str:
    """
    和数字版训练脚本中的 fmt_numeric 一致：
    <|system|> SYS_PROMPT
    <|user|>   {"task": ..., "input": {...}}
    <|assistant|>
    """
    user = {
        "task": "recommend_best_schedule_for_size_and_cache",
        "instruction": (
            "Given GEMM problem size (m,n,k) and cache sizes, "
            "recommend the best schedule parameters as a line of integers."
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


def parse_numbers_from_output(full_text: str):
    """
    从完整输出中截出 <|assistant|> 段，解析第一行的整数序列。
    返回 (nums_list, params_dict 或 None)。
    """
    if "<|assistant|>" in full_text:
        assistant_text = full_text.split("<|assistant|>")[-1]
    else:
        assistant_text = full_text

    line = assistant_text.strip()
    # 只保留第一行
    line = line.splitlines()[0].strip()

    # split + 清理
    parts = line.replace(",", " ").split()
    nums = []
    for p in parts:
        if any(ch.isdigit() for ch in p):
            try:
                nums.append(int(p))
            except ValueError:
                cleaned = "".join(ch for ch in p if (ch.isdigit() or ch == "-"))
                if cleaned:
                    try:
                        nums.append(int(cleaned))
                    except Exception:
                        pass

    if len(nums) < len(PARAM_ORDER):
        print(f"[WARN] Parsed only {len(nums)} numbers, expected {len(PARAM_ORDER)}.")
        return nums, None

    nums = nums[:len(PARAM_ORDER)]
    params = {k: v for k, v in zip(PARAM_ORDER, nums)}
    return nums, params


def recommend_params_prefix(tokenizer, model, device, m: int, n: int, k: int) -> Dict[str, Any]:
    """
    用 prefix 数字模型在 (m,n,k) 上生成一行整数，并解析成 params dict。
    """
    prompt = build_inference_prompt(m, n, k)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)

    with torch.no_grad():
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=64,
                    do_sample=False,
                    temperature=0.0,
                )
        else:
            outputs = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                temperature=0.0,
            )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    print("\n================ FULL MODEL OUTPUT ================")
    print(full_text)
    print("===================================================\n")

    nums, params = parse_numbers_from_output(full_text)
    print("----- PARSED NUMBERS -----")
    print(nums)
    if params is None:
        raise RuntimeError("Failed to parse enough numbers from model output.")
    print("----- PARAMS (ordered) -----")
    print(json.dumps(params, indent=2, ensure_ascii=False))

    return params


# =========================================================
# 4. 主逻辑：BF baseline + Prefix 数字版比较
# =========================================================

def main():
    print("GEMM exe:", GEMM_EXE)
    print("LOG_DIR:", LOG_DIR)
    print("BF_DIR:", BF_DIR)
    print("PREFIX_DIR:", PREFIX_DIR)
    print("SIZES_TO_TEST:", SIZES_TO_TEST)

    tokenizer, model, device = load_tokenizer_and_model()

    summary = []

    for (m, n, k) in SIZES_TO_TEST:
        print("\n" + "=" * 80)
        print(f"Testing size {m}x{n}x{k} with BF-logs + Prefix-Numbers")
        print("=" * 80)

        # ---------- 1) baseline：从 bf_variant_* 里找最优 ----------
        best_gflops, best_path = best_bf_gflops_for_size(m, n, k)
        print(f"[BF] Best GFLOPs: {best_gflops:.3e}")
        print(f"[BF] From file: {Path(best_path).name}")

        # ---------- 2) Prefix 数字版推荐 ----------
        raw_params = recommend_params_prefix(tokenizer, model, device, m, n, k)
        params = normalize_params(raw_params)

        print("\n[Prefix-Numbers] Recommended params:")
        print(json.dumps(params, indent=2, ensure_ascii=False))

        save_variant_params(PREFIX_JSON, params)
        prefix_gflops = run_bench(PREFIX_JSON, m, n, k, "prefix_numbers")

        ratio = prefix_gflops / best_gflops if best_gflops > 0 else None

        print(f"\n[Prefix-Numbers] GFLOPs: {prefix_gflops:.3e}")
        print(f"[Prefix-Numbers] Prefix / Best: {ratio:.3f}")

        summary.append({
            "m": m, "n": n, "k": k,
            "best": best_gflops,
            "prefix": prefix_gflops,
            "ratio": ratio,
        })

    # ---------- 汇总 ----------
    print("\n" + "#" * 80)
    print("Summary:")
    for r in summary:
        print(
            f"Size {r['m']}x{r['n']}x{r['k']}: "
            f"best={r['best']:.3e}, "
            f"prefix={r['prefix']:.3e}, "
            f"ratio={r['ratio']:.3f}"
        )
    print("#" * 80)


if __name__ == "__main__":
    main()
