# analyze_lora_rank_fixed.py
# 说明：
# - 纯 CPU + fp32 加载，避免 meta/offload 干扰
# - 只打印信息，不导出 JSON
# - 只统计前 10 个带 LoRA 的层
# - 将 LoRA A/B 显式标为 requires_grad=True，便于显示 trainable 参数量

import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel

# ========= 写死：请改成你的路径 =========
BASE_MODEL   = "meta-llama/Meta-Llama-3-8B-Instruct"                 # 例子：基座模型本地目录或HF名
ADAPTER_PATH = "output/gemm-size-cache2best-lora"           # 例子：训练好的LoRA目录
ADAPTER_NAME = "default"                              # 一般就是 default
MAX_LAYERS   = 10                                     # 只统计前10层
SVD_TOL      = None                                   # 用默认 matrix_rank；如需阈值可设为 1e-6
# ======================================

def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable, total - trainable

def count_lora_params_by_name(model):
    n = 0
    for name, p in model.named_parameters():
        if ("lora_A" in name) or ("lora_B" in name):
            n += p.numel()
    return n

def enable_lora_trainable(model, adapter_name="default"):
    # 仅把 LoRA A/B 打开为可训练，便于统计 trainable
    for name, m in model.named_modules():
        if hasattr(m, "lora_A") and hasattr(m, "lora_B"):
            if (adapter_name in m.lora_A) and (adapter_name in m.lora_B):
                m.lora_A[adapter_name].weight.requires_grad = True
                m.lora_B[adapter_name].weight.requires_grad = True

def lora_ranks_topN(model, adapter_name="default", svd_tol=None, topN=10):
    rows, seen = [], 0
    for name, m in model.named_modules():
        if hasattr(m, "lora_A") and hasattr(m, "lora_B"):
            if not (adapter_name in m.lora_A and adapter_name in m.lora_B):
                continue

            A = m.lora_A[adapter_name].weight   # [r, in]
            B = m.lora_B[adapter_name].weight   # [out, r]
            r_theory = int(A.shape[0])

            # 放 CPU & float32，避免量化/设备差异
            A_f = A.detach().to(dtype=torch.float32, device="cpu")
            B_f = B.detach().to(dtype=torch.float32, device="cpu")
            delta = B_f @ A_f  # [out, in]

            if svd_tol is None:
                r_actual = int(torch.linalg.matrix_rank(delta).item())
            else:
                s = torch.linalg.svdvals(delta)
                r_actual = int((s > svd_tol).sum().item())

            rows.append((name, tuple(delta.shape), r_theory, r_actual))
            seen += 1
            if seen >= topN:
                break
    return rows

def main():
    print("[LOAD] base model on CPU (fp32, no device_map/offload) ...")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.float32, device_map=None, low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(base, ADAPTER_PATH, is_trainable=False)
    model.to("cpu").eval()

    # 仅为统计 trainable 数量，显式开启 LoRA A/B 的 requires_grad
    enable_lora_trainable(model, adapter_name=ADAPTER_NAME)

    total, trainable, frozen = count_params(model)
    lora_only = count_lora_params_by_name(model)

    print(f"[PARAMS] total={total:,}  trainable(requires_grad)={trainable:,} "
          f"({trainable/total:.4%})  frozen={frozen:,}")
    print(f"[PARAMS] lora_only(A+B)={lora_only:,}  ratio={lora_only/total:.4%}")

    rows = lora_ranks_topN(
        model, adapter_name=ADAPTER_NAME, svd_tol=SVD_TOL, topN=MAX_LAYERS
    )
    for name, shape, r_theory, r_actual in rows:
        print(f"[LORA] {name:<40s} ΔW_shape={shape}  "
              f"r_theory={r_theory:>2d}  r_actual={r_actual:>2d}")

if __name__ == "__main__":
    main()
