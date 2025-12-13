import os
import re
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

# ==== 配置：把这里改成你的JSON所在目录 ====
ROOT = r"C:\Users\10107\Desktop\unionLLM\high-performance-compiler-design-modify\logs\eval_new_sizes"
# ============================================

SIZE_RE = re.compile(r"_(\d+x\d+x\d+)\.json$", re.IGNORECASE)

def extract_size(p: Path) -> str:
    m = SIZE_RE.search(p.name)
    return m.group(1) if m else "UNKNOWN"

def load_gflops_and_params(p: Path) -> Tuple[float, Dict[str, Any]]:
    """
    兼容两种常见结构：
    1) { "benchmarks": [ { "GFLOPs": ... , ... } ], "params": {...} }
    2) { "GFLOPs": ..., "params": {...} }
    若没有 params 字段，就返回空字典。
    """
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    gflops = None
    params = {}

    # 取 GFLOPs
    if isinstance(data, dict):
        if "benchmarks" in data and isinstance(data["benchmarks"], list) and data["benchmarks"]:
            # 优先从Google Benchmark风格里取
            bench = data["benchmarks"][0]
            # 兼容 key 大小写
            for k in ("GFLOPs", "gflops", "GFLOPS", "gflops_per_s"):
                if k in bench:
                    gflops = float(bench[k])
                    break
        if gflops is None:
            # 顶层直接给的
            for k in ("GFLOPs", "gflops", "GFLOPS", "gflops_per_s"):
                if k in data:
                    gflops = float(data[k])
                    break

        # 取参数（如果有）
        for k in ("params", "variant", "config", "arguments"):
            if k in data and isinstance(data[k], dict):
                params = data[k]
                break

    if gflops is None:
        raise ValueError(f"Cannot find GFLOPs in: {p}")

    return gflops, params

def main():
    root = Path(ROOT)
    assert root.is_dir(), f"Directory not found: {root}"

    groups: Dict[str, List[Dict[str, Any]]] = {}

    files = sorted([p for p in root.glob("bf_variant_*.json")])
    if not files:
        print(f"[WARN] No files matched in {root}")
        return

    for p in files:
        size = extract_size(p)
        try:
            gflops, params = load_gflops_and_params(p)
        except Exception as e:
            print(f"[SKIP] {p.name}: {e}")
            continue

        groups.setdefault(size, []).append({
            "file": p.name,
            "path": str(p),
            "gflops": gflops,
            "params": params,
        })

    # 只输出你关心的四个“验证集”尺寸（可按需调整）
    wanted = {"768x768x768", "1536x1536x1536", "3072x1536x1536", "4096x1024x2048"}
    if wanted:
        groups = {k: v for k, v in groups.items() if k in wanted}

    if not groups:
        print("[WARN] No target size groups found.")
        return

    print("\n========== Summary (best / worst GFLOPs per size) ==========\n")
    for size, items in sorted(groups.items()):
        # 可能不是刚好150条，按现有数量处理
        items_sorted = sorted(items, key=lambda x: x["gflops"])
        worst = items_sorted[0]
        best  = items_sorted[-1]

        print(f"[SIZE] {size}  (count={len(items_sorted)})")
        print(f"  Best : {best['gflops']:.6g} GFLOPs  | file={best['file']}")
        if best["params"]:
            print(f"         params={best['params']}")
        print(f"  Worst: {worst['gflops']:.6g} GFLOPs | file={worst['file']}")
        if worst["params"]:
            print(f"         params={worst['params']}")
        print()

    # 如需 Top/Bottom5，也可以取消下面注释：
    # for size, items in sorted(groups.items()):
    #     items_sorted = sorted(items, key=lambda x: x["gflops"])
    #     print(f"[SIZE] {size} Top-5:")
    #     for rec in items_sorted[-5:][::-1]:
    #         print(f"   {rec['gflops']:.6g}  {rec['file']}")
    #     print(f"[SIZE] {size} Bottom-5:")
    #     for rec in items_sorted[:5]:
    #         print(f"   {rec['gflops']:.6g}  {rec['file']}")
    #     print()

if __name__ == "__main__":
    main()
