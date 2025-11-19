import os
import json
import glob
import subprocess
from pathlib import Path

# 复用你已经写好的 LoRA 推理函数
from run_lora import recommend_params

# --------- 配置区：按你的目录情况改一下 ---------

# 你的项目根目录（当前这个脚本所在目录）
ROOT = Path(__file__).resolve().parents[0]

# gemm_bench_json.exe 路径（相对于项目根目录）
GEMM_EXE = ROOT / "build" / "Release" / "gemm_bench_json.exe"

# 所有暴力搜索用的 schedule json（variant_001.json ...）
VARIANT_DIR = ROOT / "gen" / "gemm"

# LoRA 临时 schedule json 输出位置
LORA_JSON = ROOT / "gen" / "gemm" / "variant_lora_tmp.json"

# benchmark 日志输出目录
LOG_DIR = ROOT / "logs" / "eval_new_sizes"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# 当前机器的 cache（和训练数据一致）
L1 = 32768
L2 = 1048576
L3 = 33554432

# 想测试的“新矩阵尺寸”（你可以按需要改）
SIZES_TO_TEST = [
    (768, 768, 768),
    (1536, 1536, 1536),
    (3072, 1536, 1536),
    (4096, 1024, 2048),
]

# benchmark 公共参数（你之前用的那一套）
MIN_TIME = "0.3"


# --------- 工具函数 ---------

def run_bench(schedule_json: Path, m: int, n: int, k: int, tag: str):
    """
    调用 gemm_bench_json.exe 跑一次 benchmark，返回 GFLOPs。
    这里每次只测一个 size，方便解析。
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

    # 读取 GFLOPs
    with open(out_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    benches = data.get("benchmarks", [])
    if not benches:
        raise RuntimeError(f"No benchmarks in {out_path}")

    # 这里只有一个 size，所以取第一个
    gflops = benches[0].get("GFLOPs", None)
    if gflops is None:
        raise RuntimeError(f"No GFLOPs in {out_path}")

    return float(gflops)


def load_variant_params(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_variant_params(path: Path, params: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, indent=2)

def normalize_params(p):
    """把 0/1 转成 true/false"""
    bool_keys = ["USE_AVX2", "OMP_COLLAPSE_IJ", "PACK_B", "HANDLE_TAILS"]
    out = {}
    for k, v in p.items():
        if k in bool_keys:
            # Accept 1/0/"1"/"0"/True/False 统一转成 bool
            out[k] = bool(int(v)) if isinstance(v, (int, str)) else bool(v)
        else:
            out[k] = int(v) if isinstance(v, (int, float, str)) else v
    return out



# --------- 主逻辑 ---------

def main():
    print("GEMM exe:", GEMM_EXE)
    print("Variant dir:", VARIANT_DIR)
    print("Log dir:", LOG_DIR)
    print("Sizes to test:", SIZES_TO_TEST)
    print()

    # 收集所有 variant_xxx.json
    variant_paths = sorted(glob.glob(str(VARIANT_DIR / "variant_*.json")))
    if not variant_paths:
        print("[ERR] No variant_*.json found in", VARIANT_DIR)
        return

    print(f"Found {len(variant_paths)} variants for brute-force baseline.\n")

    summary = []

    for (m, n, k) in SIZES_TO_TEST:
        print("=" * 80)
        print(f"Testing size {m}x{n}x{k} with brute-force + LoRA")
        print("=" * 80)

        # ---------- 1) 暴力搜索 baseline ----------
        best_gflops = -1.0
        best_variant = None
        best_path = None

        for vpath in variant_paths:
            vpath = Path(vpath)
            tag = f"bf_{vpath.stem}"
            try:
                g = run_bench(vpath, m, n, k, tag)
            except subprocess.CalledProcessError as e:
                print(f"[WARN] brute-force run failed for {vpath.name}: {e}")
                continue

            if g > best_gflops:
                best_gflops = g
                best_variant = load_variant_params(vpath)
                best_path = vpath

        print(f"\n[BF] Best GFLOPs for {m}x{n}x{k}: {best_gflops:.3e}")
        if best_path is not None:
            print(f"[BF] Best variant file: {best_path.name}")
        else:
            print("[BF] No successful brute-force run, skip this size.")
            continue

        # ---------- 2) LoRA 推荐 ----------
        lora_obj = recommend_params(m, n, k, L1, L2, L3)
        if lora_obj is None:
            print("[LoRA] recommend_params returned None, skip.")
            continue

        # 兼容 {"params": {...}} 或直接 {...}
        lora_params = lora_obj.get("params", lora_obj)
        params = normalize_params(lora_params)

        print("\n[LoRA] Recommended params:")
        print(json.dumps(params, indent=2, ensure_ascii=False))

        # 写到临时 variant json，再跑一次 benchmark
        save_variant_params(LORA_JSON, params)
        lora_gflops = run_bench(LORA_JSON, m, n, k, "lora")

        ratio = lora_gflops / best_gflops if best_gflops > 0 else None

        print(f"\n[LoRA] GFLOPs: {lora_gflops:.3e}")
        print(f"[LoRA] LoRA / Best: {ratio:.3f}")

        summary.append({
            "m": m, "n": n, "k": k,
            "best": best_gflops,
            "lora": lora_gflops,
            "ratio": ratio,
        })

    # ---------- 汇总 ----------
    print("\n" + "#" * 80)
    print("Summary:")
    for r in summary:
        print(f"Size {r['m']}x{r['n']}x{r['k']}: "
              f"best={r['best']:.3e}, "
              f"lora={r['lora']:.3e}, "
              f"ratio={r['ratio']:.3f}")
    print("#" * 80)


if __name__ == "__main__":
    main()
