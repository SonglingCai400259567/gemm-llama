# train_prefix_best_cache.py
import os
import json, torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)
from peft import PrefixTuningConfig, get_peft_model, TaskType


# ------------------------------------------------
# 基础配置：和 LoRA 脚本保持一致
# ------------------------------------------------
BASE_MODEL = os.environ.get("BASE_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
DATA_PATH  = "data/dataset/gemm_size_cache2best.jsonl"
OUT_DIR    = "output/gemm-size-cache2best-prefix"  # 改个名字，避免覆盖 LoRA 结果

SYS_PROMPT = (
    "You are a performance-tuning assistant for GEMM kernels. "
    "Given matrix size (m,n,k) and cache sizes (L1,L2,L3 in bytes), "
    "you must output ONLY a JSON object with a 'params' field containing the recommended schedule parameters."
)

# 和 LoRA 完全一致的 prompt 构造
def fmt(ex):
    # ex["input"] 里已经有 m,n,k,L1,L2,L3
    user = {
        "task": "recommend_best_schedule_for_size_and_cache",
        **ex["input"],
    }
    assistant = ex["output"]  # {"params": {...}}
    return (
        f"<|system|>\n{SYS_PROMPT}\n"
        f"<|user|>\n{json.dumps(user, ensure_ascii=False)}\n"
        f"<|assistant|>\n{json.dumps(assistant, ensure_ascii=False)}"
    )

# ------------------------------------------------
# 加载数据集 & 切分 train / eval
# ------------------------------------------------
raw = load_dataset("json", data_files=DATA_PATH, split="train").shuffle(seed=42)
splits = raw.train_test_split(test_size=0.1)

train_texts = splits["train"].map(lambda ex: {"text": fmt(ex)})
eval_texts  = splits["test"].map(lambda ex: {"text": fmt(ex)})

# ------------------------------------------------
# 4bit 量化配置：与 LoRA 保持一致
# ------------------------------------------------
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)

# ------------------------------------------------
# Tokenizer
# ------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ------------------------------------------------
# 加载 4bit base 模型
# ------------------------------------------------
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_cfg,
    device_map="auto",
)
model.config.use_cache = False  # 训练时一般关掉 cache

# ------------------------------------------------
# Prefix Tuning 配置（轻量 PEFT）
# ------------------------------------------------
prefix_cfg = PrefixTuningConfig(
    task_type=TaskType.CAUSAL_LM,
    num_virtual_tokens=32,      # 你可以后面做 16/32/64 的对比实验
    prefix_projection=True,
    encoder_hidden_size=None,   # decoder-only LM 设 None
)

model = get_peft_model(model, prefix_cfg)
model.print_trainable_parameters()  # 看一下只训练多少参数

# ------------------------------------------------
# Tokenize：保持与 LoRA 一致
# ------------------------------------------------
def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=512)

train_tok = train_texts.map(tokenize, batched=True, remove_columns=["text"])
eval_tok  = eval_texts.map(tokenize,  batched=True, remove_columns=["text"])

collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# ------------------------------------------------
# 训练参数：和 LoRA 同量级，略微保守一点
# ------------------------------------------------
args = TrainingArguments(
    output_dir=OUT_DIR,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=1.5,
    learning_rate=1e-5,          # 比 LoRA 的 2e-4 略小一点，Prefix 也很容易学
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    logging_steps=5,
    save_strategy="epoch",
    bf16=True,                   # 4bit + bf16 compute
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_tok,
    eval_dataset=eval_tok,
    data_collator=collator,
)
trainer.train()

trainer.save_model(OUT_DIR)
tokenizer.save_pretrained(OUT_DIR)
print("[OK] prefix tuning saved:", OUT_DIR)
