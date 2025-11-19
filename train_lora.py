import os, json, math
from dataclasses import dataclass
from typing import Dict, List
from datasets import load_dataset, Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, DataCollatorForLanguageModeling,
                          BitsAndBytesConfig)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 1) 基座 & 数据
BASE_MODEL = os.environ.get("BASE_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")  # 或 Mistral-7B-Instruct
DATA_DIR   = os.environ.get("DATA_DIR", "data/dataset")
FILES = [
    f"{DATA_DIR}/gemm_sft.jsonl",      # 单轮: params+size -> GFLOPs/RelErr
    f"{DATA_DIR}/gemm_propose.jsonl",  # 历史top3 -> 最优参数
    f"{DATA_DIR}/gemm_repair.jsonl",   # 坏 -> 修复为好
]

PROMPT_SYS = "You are a performance-tuning assistant for GEMM kernels. Always answer with valid JSON only."
# 三种样本的模板
def fmt_sft(x):
    return f"<|system|>\n{PROMPT_SYS}\n<|user|>\n{json.dumps({'input':x['input']},ensure_ascii=False)}\n<|assistant|>\n{json.dumps(x['output'],ensure_ascii=False)}"

def fmt_propose(x):
    return f"<|system|>\n{PROMPT_SYS}\n<|user|>\n{json.dumps({'m':x['completion']['m'],'n':x['completion']['n'],'k':x['completion']['k'],'history':x['history']},ensure_ascii=False)}\n<|assistant|>\n{json.dumps({'best_params':x['completion']['best_params'],'GFLOPs':x['completion']['GFLOPs']},ensure_ascii=False)}"

def fmt_repair(x):
    return f"<|system|>\n{PROMPT_SYS}\n<|user|>\n{json.dumps({'instruction':x['instruction'],'bad_params':x['bad_params'],'bad_GFLOPs':x['bad_GFLOPs']},ensure_ascii=False)}\n<|assistant|>\n{json.dumps({'target_params':x['target_params'],'rationale':x.get('rationale',[])},ensure_ascii=False)}"

def load_all():
    texts=[]
    for p in FILES:
        ds = load_dataset("json", data_files=p, split="train")
        for r in ds:
            if "input" in r and "output" in r:     # sft
                texts.append({"text": fmt_sft(r)})
            elif "completion" in r and "history" in r:  # propose
                texts.append({"text": fmt_propose(r)})
            elif "bad_params" in r and "target_params" in r:  # repair
                texts.append({"text": fmt_repair(r)})
    return Dataset.from_list(texts)

# 2) 量化 & LoRA
bnb_cfg = BitsAndBytesConfig(load_in_4bit=True,
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype="bfloat16",
                             bnb_4bit_quant_type="nf4")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_cfg,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)
peft_cfg = LoraConfig(
    r=32, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
)
model = get_peft_model(model, peft_cfg)

# 3) 数据 & collator
ds = load_all()
def tok(batch): return tokenizer(batch["text"], truncation=True, max_length=2048)
ds = ds.shuffle(seed=42).train_test_split(test_size=0.1)
ds = {"train": ds["train"].map(tok, batched=True), "eval": ds["test"].map(tok, batched=True)}

collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

import torch, bitsandbytes as bnb

print("torch.cuda.is_available():", torch.cuda.is_available())
print("torch.cuda.device_count():", torch.cuda.device_count())
print("torch.cuda.get_device_name(0):", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")
print("bitsandbytes version:", bnb.__version__)

# 4) 训练参数
args = TrainingArguments(
    output_dir="output/gemm-lora",
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,
    num_train_epochs=1,                   # 先跑通，可调 2~3
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=10,
    eval_steps=100,
    save_steps=200,
    save_total_limit=3,
    bf16=True,
    report_to="none"
)

print(">>> building Trainer ...")
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["eval"],
    data_collator=collator,
)

print(">>> Trainer built. Start training now.")
print("  train samples:", len(ds["train"]), "eval samples:", len(ds["eval"]))
print("  trainable params:",
      sum(p.numel() for p in model.parameters() if p.requires_grad))

train_result = trainer.train()
print(">>> training finished.")
trainer.save_model("output/gemm-lora/adapter")
tokenizer.save_pretrained("output/gemm-lora/adapter")
print(">>> adapter saved to output/gemm-lora/adapter")
