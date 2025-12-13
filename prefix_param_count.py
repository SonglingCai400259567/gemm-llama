# prefix_param_inspect.py
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel

# ==== 改成你的路径 ====
BASE_MODEL  = "meta-llama/Meta-Llama-3-8B-Instruct"
PREFIX_DIR  = "output/gemm-prefix-numbers"
ADAPTERNAME = "default"
# =====================

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.bfloat16,
    device_map="cpu"
)
model = PeftModel.from_pretrained(base_model, PREFIX_DIR)
model.eval()

# 总参数/可训练
total = sum(p.numel() for p in model.parameters())
train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"[PARAMS] total={total:,}  trainable={train:,} ({train/total:.4%})\n")

# 列出 prefix 参数（不按层过滤）
keywords = ["prompt", "past_key_values", "prefix", "embedding"]

prefix_params = []
for n, p in model.named_parameters():
    if any(k in n.lower() for k in keywords):
        prefix_params.append((n, p.shape, p.numel(), p.requires_grad))

if not prefix_params:
    print("⚠️ No tensors with 'prefix' in their names. "
          "Your adapter may still be Prefix-Tuning but参数名不同；"
          "尝试 grep 'prompt' 或 'past_key_values' 关键字。")

else:
    print("[PREFIX TENSORS]")
    for n, shp, num, rg in prefix_params:
        flag = "trainable" if rg else "frozen"
        print(f"  {n}\n      shape={shp}  num={num:,}  {flag}")

# 从 peft 配置里读取关键信息
cfg = model.peft_config[ADAPTERNAME]
print("\n[PEFT CONFIG]")
print(f"  peft_type           : {cfg.peft_type}")
print(f"  num_virtual_tokens  : {getattr(cfg, 'num_virtual_tokens', 'N/A')}")
print(f"  encoder_hidden_size : {getattr(cfg, 'encoder_hidden_size', 'N/A')}")

# 一些派生统计（用于解释“有效KV规模”）
conf = base_model.config
L  = getattr(conf, "num_hidden_layers", None)
H  = getattr(conf, "hidden_size", None)
Nh = getattr(conf, "num_attention_heads", None)
Hd = H // Nh if (H and Nh) else None
m  = getattr(cfg, "num_virtual_tokens", None)

if all(v is not None for v in (L, H, Nh, Hd, m)):
    kv_per_layer = Nh * Hd * 2          # K+V 的维度总和
    total_kv_tokens = m * L * 2 * H     # PrefixEncoder 输出总长度（与实现相关）
    print("\n[DERIVED]")
    print(f"  layers(L)     = {L}, hidden_size(H) = {H}, heads = {Nh}, head_dim = {Hd}")
    print(f"  prefix_len(m) = {m}")
    print(f"  KV dim per layer (K+V) = {kv_per_layer}")
    print(f"  Prefix encoder output total size (m * 2 * L * H) = {total_kv_tokens:,}")
