# scripts/sweep_gemm_gb.py
import os, json, pathlib, subprocess, random, itertools, datetime

# ---- 基本路径 ----
ROOT = pathlib.Path(__file__).resolve().parents[1]
EXE  = ROOT /"high-performance-compiler-design-modify" /"build" / "Release" / "gemm_bench_json.exe"       # Windows: gemm_bench_json.exe
GEND = ROOT /"high-performance-compiler-design-modify" /"gen" / "gemm"
LOGD = ROOT /"high-performance-compiler-design-modify" /"logs"

GEND.mkdir(parents=True, exist_ok=True)
LOGD.mkdir(parents=True, exist_ok=True)

# ---- 尺寸集合（可改）----
SIZES = [
    (512,512,512),
    (1024,1024,1024),
    (2048,1024,512),
    (2048,2048,2048),
]

# ---- 参数空间（和你的 ScheduleParams 对齐）----
SPACE = {
    "MB": [128,256,384,512],
    "NB": [128,256,384,512],
    "KB": [128,256,384,512],
    "MR": [4,8],
    "NR": [8,16],
    "UNROLL_K": [2,4,8],
    "VEC_WIDTH": [8],          # AVX2 float
    "USE_AVX2": [True],
    "NUM_THREADS": [4,8,12],
    "OMP_COLLAPSE_IJ": [False, True],
    "PACK_B": [True, False],
    "ALIGN_BYTES": [64],
    "PREFETCH_DIST": [0,2,4],
    "HANDLE_TAILS": [True]
}

RANDOM_SAMPLE = True     # True: 随机抽样；False: 全笛卡尔积（请慎用）
NUM_VARIANTS  = 150      # 抽样数量（RANDOM_SAMPLE=True 时生效）

def variant_ok(v: dict) -> bool:
    # 一些轻量规则过滤
    if v["NR"] % v["VEC_WIDTH"] != 0: return False
    # collapse 时块太小会有额外开销，这里做个示例过滤
    if v["OMP_COLLAPSE_IJ"] and (v["MB"]<128 or v["NB"]<128): return False
    return True

def gen_variants():
    keys = list(SPACE.keys())
    if RANDOM_SAMPLE:
        out = []
        tries = 0
        while len(out) < NUM_VARIANTS and tries < NUM_VARIANTS*10:
            tries += 1
            v = {k: random.choice(SPACE[k]) for k in keys}
            if variant_ok(v): out.append(v)
        return out
    else:
        all_lists = [SPACE[k] for k in keys]
        out = []
        for prod in itertools.product(*all_lists):
            v = dict(zip(keys, prod))
            if variant_ok(v): out.append(v)
        return out

def save_variants_json(variants):
    paths = []
    for i, v in enumerate(variants, start=1):
        p = GEND / f"variant_{i:03d}.json"
        with open(p, "w") as f: json.dump(v, f, indent=2)
        paths.append(p)
    return paths

def run_one_variant(jpath: pathlib.Path, sizes):
    exe = str(EXE) + (".exe" if os.name=="nt" and not str(EXE).endswith(".exe") else "")
    size_str = ";".join([f"{m}x{n}x{k}" for (m,n,k) in sizes])
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = LOGD / f"gb_{jpath.stem}_{ts}.json"

    cmd = [
        exe,
        f"--schedule_json={jpath}",
        f"--sizes={size_str}",
        "--benchmark_min_time=0.3",
        "--benchmark_out_format=json",
        "--benchmark_format=json",
        f"--benchmark_out={out_file}"
    ]
    print("[RUN]", " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
    return out_file

def main():
    random.seed(0)
    variants = gen_variants()
    vpaths = save_variants_json(variants)
    for p in vpaths:
        try:
            out = run_one_variant(p, SIZES)
            print("  -> log:", out)
        except subprocess.CalledProcessError as e:
            print("  !! failed:", p, e)

if __name__ == "__main__":
    main()
