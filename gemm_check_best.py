# scripts/check_lora_vs_best.py
import csv, json

CSV_PATH = "data/dataset/gemm_all_rows.csv"

# 1) 把每个 (m,n,k,L1,L2,L3) 的真实 best 配置读出来
best_by_cfg = {}
with open(CSV_PATH, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for r in reader:
        key = (int(r["m"]), int(r["n"]), int(r["k"]),
               int(r["L1"]), int(r["L2"]), int(r["L3"]))
        gflops = float(r["GFLOPs"])
        if key not in best_by_cfg or gflops > best_by_cfg[key]["GFLOPs"]:
            best_by_cfg[key] = {
                "GFLOPs": gflops,
                "params": {k: r[k] for k in [
                    "MB","NB","KB","MR","NR","UNROLL_K","VEC_WIDTH","USE_AVX2",
                    "NUM_THREADS","OMP_COLLAPSE_IJ","PACK_B","ALIGN_BYTES",
                    "PREFETCH_DIST","HANDLE_TAILS",
                ]}
            }

# 2) 把刚才模型输出的 params 手动贴到这里：
lora_params = {
    (512,512,512):  {"MB":384,"NB":384,"KB":256,"MR":4,"NR":16,"UNROLL_K":4,"VEC_WIDTH":8,"USE_AVX2":1,"NUM_THREADS":8,"OMP_COLLAPSE_IJ":1,"PACK_B":1,"ALIGN_BYTES":64,"PREFETCH_DIST":0,"HANDLE_TAILS":1},
    (1024,1024,1024):{"MB":256,"NB":128,"KB":384,"MR":4,"NR":8,"UNROLL_K":4,"VEC_WIDTH":8,"USE_AVX2":1,"NUM_THREADS":8,"OMP_COLLAPSE_IJ":1,"PACK_B":1,"ALIGN_BYTES":64,"PREFETCH_DIST":4,"HANDLE_TAILS":1},
    (2048,1024,512): {"MB":128,"NB":128,"KB":384,"MR":8,"NR":16,"UNROLL_K":4,"VEC_WIDTH":8,"USE_AVX2":1,"NUM_THREADS":8,"OMP_COLLAPSE_IJ":1,"PACK_B":1,"ALIGN_BYTES":64,"PREFETCH_DIST":0,"HANDLE_TAILS":1},
    (2048,2048,2048):{"MB":128,"NB":128,"KB":128,"MR":8,"NR":16,"UNROLL_K":8,"VEC_WIDTH":8,"USE_AVX2":1,"NUM_THREADS":12,"OMP_COLLAPSE_IJ":1,"PACK_B":1,"ALIGN_BYTES":64,"PREFETCH_DIST":2,"HANDLE_TAILS":1},
}

for (m,n,k), p in lora_params.items():
    # 你目前 L1/L2/L3 固定，就从其中一个 row 抄
    key = (m,n,k,32768,1048576,33554432)
    best = best_by_cfg[key]
    print(f"\nSize {m}x{n}x{k}")
    print("  True best GFLOPs:", best["GFLOPs"])
    print("  True best params:", best["params"])
    print("  LoRA params:     ", p)
