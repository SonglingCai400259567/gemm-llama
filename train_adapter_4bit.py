#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pfeiffer (SeqBn) Adapter 微调脚本，用于任务：
    "根据矩阵尺寸 + CPU 缓存 → 推荐最佳 GEMM 调度参数"

依赖：
    pip install transformers datasets adapters accelerate

注意：这里不用 4bit/NF4，先用 bf16 把 Pfeiffer 跑稳。
"""

import os
import json
from dataclasses import dataclass
from typing import Dict, Any

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoConfig,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)
from adapters import (
    AutoAdapterModel,
    SeqBnConfig,    # Pfeiffer 架构 = seq_bn
    AdapterTrainer,
)

# ========= 0. 全局配置 =========

BASE_MODEL = os.environ.get(
    "BASE_MODEL",
    "meta-llama/Meta-Llama-3-8B-Instruct",   # 和你 LoRA 用的一致就行
)

DATA_PATH = "data/dataset/gemm_size_cache2best.jsonl"
OUT_DIR = "output/gemm-size-cache-pfeiffer"   # 输出目录
ADAPTER_NAME = "gemm_pfeiffer_seqbn"

# 你的系统提示（和 LoRA 版本保持一致）
SYS_PROMPT = (
    "You are a performance-tuning assistant for GEMM kernels.\n"
    "Given matrix sizes (m,n,k) and cache sizes (L1,L2,L3 in bytes),\n"
    "you must output ONLY a JSON object with a 'params' field\n"
    "containing the recommended schedule parameters."
)

# ========= 1. 数据格式化 =========

def fmt_example(ex):
    """
    ex 结构示例：
    {
      "instruction": "...",
      "input":  { "m":..., "n":..., "k":..., "L1":..., "L2":..., "L3":... },
      "output": { "params": {...} }
    }
    """

    user = {
        "task": "recommend_best_schedule_for_size_and_cache",
        "instruction": ex["instruction"],
        "input": ex["input"],               # m, n, k, L1, L2, L3
    }

    # 这里保持和你 LoRA 一样，assistant 回复一个 {"params": {...}}
    assistant = ex["output"]               # 就是 {"params": {...}}

    text = (
        f"<|system|>\n{SYS_PROMPT}\n"
        f"<|user|>\n{json.dumps(user, ensure_ascii=False)}\n"
        f"<|assistant|>\n{json.dumps(assistant, ensure_ascii=False)}"
    )
    return text


def build_datasets(tokenizer, max_length: int = 2048):
    print(f">>> Loading dataset from: {DATA_PATH}")
    raw = load_dataset("json", data_files=DATA_PATH, split="train")
    print(">>> Raw dataset size:", len(raw))

    raw = raw.shuffle(seed=42)
    splits = raw.train_test_split(test_size=0.1, seed=42)
    train_split = splits["train"]
    eval_split = splits["test"]
    print(f">>> Train size: {len(train_split)}, Eval size: {len(eval_split)}")

    # batched=False，每次传进来的是一条样本 ex: dict
    def add_text(example):
        return {"text": fmt_example(example)}

    train_texts = train_split.map(
        add_text,
        batched=False,
        remove_columns=train_split.column_names,
    )
    eval_texts = eval_split.map(
        add_text,
        batched=False,
        remove_columns=eval_split.column_names,
    )

    print(">>> Example formatted text:")
    print(train_texts[0]["text"], "...\n")

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    train_dataset = train_texts.map(
        tokenize,
        batched=True,
        remove_columns=train_texts.column_names,
    )
    eval_dataset = eval_texts.map(
        tokenize,
        batched=True,
        remove_columns=eval_texts.column_names,
    )

    return train_dataset, eval_dataset


# ========= 2. 加载 tokenizer & 模型（带 adapter 能力） =========

def load_tokenizer_and_model():
    print(">>> Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(">>> Setting up 4-bit quantization (bitsandbytes NF4)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    print(">>> Loading base model with 4-bit quantization + adapters...")
    model = AutoAdapterModel.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        # ⚠️ 去掉 device_map="auto"
        # 不再额外指定 torch_dtype，这里交给 quantization_config 管
    )

    return tokenizer, model


# ========= 3. 配置 & 添加 Pfeiffer (SeqBn) adapter =========

def add_pfeiffer_adapter(model):
    print(">>> Adding Pfeiffer (SeqBn) adapter:", ADAPTER_NAME)

    # Pfeiffer = SeqBnConfig：只在 FFN 之后插 bottleneck adapter :contentReference[oaicite:0]{index=0}
    adapter_config = SeqBnConfig(
        reduction_factor=32,      # bottleneck 再收窄，减小变化幅度
        non_linearity="relu",
        scaling=0.3,              # 适配器输出整体缩小 10 倍（关键）
        dropout=0.05,              # 增一点正则
        use_gating=True,          # 让 gating 控制 adapter 激活强度              # 数据不大，可以先设 0
        # 可以打开 gating 等高级选项：use_gating=True 等
    )

    model.add_adapter(ADAPTER_NAME, config=adapter_config)
    # 只训练 adapter 参数，自动冻结 base LLaMA 权重
    model.train_adapter(ADAPTER_NAME)
    # 推理/训练时激活该 adapter
    model.set_active_adapters(ADAPTER_NAME)

    # 打印一下可训练参数量，方便和 LoRA 对比
    trainable, total = 0, 0
    for name, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    print(f">>> Total params: {total/1e6:.2f}M, trainable: {trainable/1e6:.2f}M "
          f"({100*trainable/total:.4f}%)")

    return model


# ========= 4. 训练入口 =========

def main():
    print(">>> Torch version:", torch.__version__)
    print(">>> CUDA available:", torch.cuda.is_available())

    tokenizer, model = load_tokenizer_and_model()
    model = add_pfeiffer_adapter(model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(">>> Moving whole model (including adapters) to:", device)
    model.to(device)

    train_dataset, eval_dataset = build_datasets(tokenizer, max_length=2048)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    os.makedirs(OUT_DIR, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=1,       # 8B + bf16，先保守一点
        gradient_accumulation_steps=16,       # 1 * 8 = 8 有效 batch
        num_train_epochs=3,
        learning_rate=1.5e-5,                  # Pfeiffer 常用比 LoRA 稍大一点
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_steps=10,
        save_strategy="epoch",
        bf16=False,      # 有 bf16 就开
        fp16=True,  
        gradient_checkpointing=True,
        optim="paged_adamw_32bit",
        weight_decay=0.01,
        max_grad_norm=0.5,
        report_to=[],                        # 不上报到 wandb
    )

    print(">>> Starting training Pfeiffer adapter...")
    trainer = AdapterTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    for n, p in list(model.named_parameters())[:10]:
        print(n, p.device)

    trainer.train()

    print(">>> Training finished. Saving adapter only...")
    # 只保存 adapter 权重，方便和 LoRA 对比参数量
    model.save_adapter(OUT_DIR, ADAPTER_NAME)
    # 如果你想同时把带 adapter 的模型一并保存：
    # model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)

    print(">>> Done. Adapter saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
