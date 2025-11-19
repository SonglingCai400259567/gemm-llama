# scripts/build_best_by_size_cache.py

import os, json, pathlib, csv
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT /"high-performance-compiler-design-modify" / "data" / "dataset"
csv_path   = DATA_DIR / "gemm_all_rows.csv"
jsonl_path = DATA_DIR / "gemm_size_cache2best.jsonl"

rows = []
with open(csv_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for r in reader:
        r["GFLOPs"] = float(r["GFLOPs"])
        r["m"]  = int(r["m"]);  r["n"] = int(r["n"]);  r["k"] = int(r["k"])
        r["L1"] = int(float(r.get("L1", -1)))
        r["L2"] = int(float(r.get("L2", -1)))
        r["L3"] = int(float(r.get("L3", -1)))
        rows.append(r)

# 根据 (m,n,k,L1,L2,L3) 分组
by_cfg = defaultdict(list)
for r in rows:
    key = (r["m"], r["n"], r["k"], r["L1"], r["L2"], r["L3"])
    by_cfg[key].append(r)

def extract_params(r):
    keys = [
        "MB","NB","KB","MR","NR","UNROLL_K","VEC_WIDTH","USE_AVX2",
        "NUM_THREADS","OMP_COLLAPSE_IJ","PACK_B","ALIGN_BYTES",
        "PREFETCH_DIST","HANDLE_TAILS",
    ]
    out = {}
    for k in keys:
        v = r[k]
        try:
            v = int(float(v))
        except:
            pass
        out[k] = v
    return out

samples = []
for (m,n,k,L1,L2,L3), lst in by_cfg.items():
    best = max(lst, key=lambda r: r["GFLOPs"])
    best_params = extract_params(best)

    for r in lst:
        samples.append({
            "instruction": "Given GEMM size (m,n,k) and cache sizes L1/L2/L3 (bytes), recommend schedule parameters that maximize performance.",
            "input": {"m": m, "n": n, "k": k, "L1": L1, "L2": L2, "L3": L3},
            "output": {"params": best_params}
        })

with open(jsonl_path, "w", encoding="utf-8") as f:
    for s in samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

print(f"[OK] wrote {jsonl_path} with {len(samples)} samples, cfgs = {list(by_cfg.keys())}")
