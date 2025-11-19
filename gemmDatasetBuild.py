# scripts/gemm_build_dataset.py
import os, re, json, glob, csv, math, pathlib
from collections import defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
LOG_DIR = ROOT /"high-performance-compiler-design-modify" / "logs"
VAR_DIR = ROOT /"high-performance-compiler-design-modify" / "gen" / "gemm"
OUT_DIR = ROOT /"high-performance-compiler-design-modify" / "data" / "dataset"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 工具 ----------
def parse_size(name: str):
    # 期望形如 GEMM/1024x1024x1024
    m = re.search(r"(\d+)x(\d+)x(\d+)", name)
    if not m: return None
    return tuple(int(x) for x in m.groups())

def variant_from_logpath(p: pathlib.Path):
    # 期望形如 gb_variant_001_20251112_150731.json
    m = re.search(r"gb_(variant_\d+)_", p.name)
    return m.group(1) if m else None

_cache_variant = {}
def load_variant_params(variant_id: str):
    if variant_id in _cache_variant:
        return _cache_variant[variant_id]
    path = VAR_DIR / f"{variant_id}.json"
    if not path.exists(): return None
    with open(path, "r", encoding="utf-8") as f:
        j = json.load(f)
    _cache_variant[variant_id] = j
    return j

def compute_gflops_fallback(bench):
    # 若没有 GFLOPs 计数器，则用 2mnk / real_time 计算（real_time ns）
    sz = parse_size(bench.get("name","") or "")
    if not sz: return None
    m,n,k = sz
    rt_ns = bench.get("real_time", None)
    if not rt_ns: return None
    sec = rt_ns * 1e-9
    return (2.0*m*n*k) / sec

def flatten_params(p):
    # 布尔→0/1，保证有序稳定
    order = ["MB","NB","KB","MR","NR","UNROLL_K","VEC_WIDTH","USE_AVX2","NUM_THREADS",
             "OMP_COLLAPSE_IJ","PACK_B","ALIGN_BYTES","PREFETCH_DIST","HANDLE_TAILS"]
    q = {}
    for k in order:
        if k in p:
            v = p[k]
            if isinstance(v, bool): v = int(v)
            q[k] = v
    return q

# ---------- 扫描与汇总 ----------
rows = []            # CSV/回归基
by_size = defaultdict(list)  # 每个尺寸的 (gflops, variant_id, params)

log_files = sorted(LOG_DIR.glob("gb_*.json"))
if not log_files:
    raise SystemExit(f"[ERR] No log files under {LOG_DIR}")

for fp in log_files:
    try:
        obj = json.load(open(fp, "r", encoding="utf-8"))
    except Exception as e:
        print(f"[WARN] skip {fp.name}: {e}")
        continue

    vid = variant_from_logpath(fp)
    params = load_variant_params(vid) if vid else None
    if not params:
        print(f"[WARN] missing params for {fp.name} (variant={vid})")
        continue
    fparams = flatten_params(params)

    ctx = obj.get("context", {})
    L1 = L2 = L3 = None

    for c in ctx.get("caches", []):
        level = c.get("level")
        size  = c.get("size")
        ctype = c.get("type", "")

        # 这里按常规定义：L1 取 Data 的那一条
        if level == 1 and ctype == "Data" and L1 is None:
            L1 = size
        elif level == 2 and L2 is None:
            L2 = size
        elif level == 3 and L3 is None:
            L3 = size

    # 兜底
    L1 = L1 or -1
    L2 = L2 or -1
    L3 = L3 or -1

    benches = obj.get("benchmarks", [])
    for b in benches:
        name = b.get("name","")
        sz = parse_size(name)
        if not sz: 
            continue
        m,n,k = sz
        gflops = b.get("GFLOPs", None)
        if gflops is None:
            gflops = compute_gflops_fallback(b)
        relerr = b.get("RelErr", None)
        if gflops is None: 
            continue

        row = {
            "variant": vid,
            "m": m, "n": n, "k": k,
            "GFLOPs": gflops,
            "RelErr": relerr if relerr is not None else "",
            "L1": L1,
            "L2": L2,
            "L3": L3,
            **fparams
        }
        rows.append(row)
        by_size[(m, n, k, L1, L2, L3)].append((gflops, vid, fparams))
print(f"[OK] loaded rows: {len(rows)} from {len(log_files)} logs")

# ---------- 输出 CSV ----------
csv_path = OUT_DIR / "gemm_all_rows.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    fieldnames = ["variant","m","n","k","GFLOPs","RelErr","L1","L2","L3"] + [k for k in flatten_params(rows[0]).keys()]
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    for r in rows:
        w.writerow(r)
print(f"[OK] wrote {csv_path}")

# ---------- 输出 regression.jsonl ----------
reg_path = OUT_DIR / "gemm_regression.jsonl"
with open(reg_path, "w", encoding="utf-8") as f:
    for r in rows:
        item = {
            "input": {
                "m": r["m"], "n": r["n"], "k": r["k"],
                **{k:r[k] for k in flatten_params(r).keys()}
            },
            "label_gflops": r["GFLOPs"]
        }
        f.write(json.dumps(item, ensure_ascii=False)+"\n")
print(f"[OK] wrote {reg_path}")

# ---------- 输出 sft.jsonl（指令微调风格） ----------
sft_path = OUT_DIR / "gemm_sft.jsonl"
with open(sft_path, "w", encoding="utf-8") as f:
    for r in rows:
        prompt = "Given GEMM schedule parameters and matrix size (m,n,k), predict achieved GFLOPs."
        inp = {
            "m": r["m"], "n": r["n"], "k": r["k"],
            **{k:r[k] for k in flatten_params(r).keys()}
        }
        out = {"GFLOPs": r["GFLOPs"], "RelErr": r["RelErr"] if r["RelErr"]!="" else None}
        f.write(json.dumps({"instruction": prompt, "input": inp, "output": out}, ensure_ascii=False)+"\n")
print(f"[OK] wrote {sft_path}")

# ---------- 生成 propose/repair（每个尺寸内） ----------
prop_path  = OUT_DIR / "gemm_propose.jsonl"
repair_path = OUT_DIR / "gemm_repair.jsonl"

with open(prop_path, "w", encoding="utf-8") as fp, open(repair_path, "w", encoding="utf-8") as fr:
    for size, items in by_size.items():
        m,n,k,L1,L2,L3 = size
        # 去重：同一 variant 只取最好的一条（理论上同尺寸已唯一）
        items_sorted = sorted(items, key=lambda x: x[0], reverse=True)
        if not items_sorted: 
            continue

        top3 = items_sorted[:3]
        best = items_sorted[0]
        # propose：把 top-3 当作历史，让模型“提出最佳参数”
        history = []
        for g, vid, pr in top3:
            history.append({"variant": vid, "GFLOPs": g, "params": pr})
        completion = {"m": m, "n": n, "k": k, "best_params": best[2], "GFLOPs": best[0]}
        fp.write(json.dumps({
            "instruction": "Given past runs on the same (m,n,k), propose the best-performing schedule parameters.",
            "history": history,
            "completion": completion
        }, ensure_ascii=False)+"\n")

        # repair：最差 → 最佳
        worst = items_sorted[-1]
        reason = []
        # 简单启发式理由（可自行扩展）
        if worst[2].get("NR",8) < best[2].get("VEC_WIDTH",8):
            reason.append("Increase NR to match or exceed vector width.")
        if best[2].get("PACK_B",1) and not worst[2].get("PACK_B",0):
            reason.append("Enable PACK_B for contiguous loads.")
        if best[2].get("NUM_THREADS",8) > worst[2].get("NUM_THREADS",4):
            reason.append("Use more threads if cores available.")
        if best[2].get("UNROLL_K",4) > worst[2].get("UNROLL_K",2):
            reason.append("Increase UNROLL_K for better ILP.")
        fr.write(json.dumps({
            "instruction": f"Repair a poor schedule for (m={m},n={n},k={k}).",
            "bad_params": worst[2],
            "target_params": best[2],
            "rationale": reason,
            "bad_GFLOPs": worst[0],
            "target_GFLOPs": best[0]
        }, ensure_ascii=False)+"\n")

print(f"[OK] wrote {prop_path}")
print(f"[OK] wrote {repair_path}")

print("\nAll done. Files saved under:", OUT_DIR)
