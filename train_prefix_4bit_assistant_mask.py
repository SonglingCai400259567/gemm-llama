import os
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    default_data_collator,
)
from peft import PrefixTuningConfig, get_peft_model, TaskType

# ================== 配置区 ==================

BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

# TODO: 换成你自己的数据路径（和之前 pfeiffer / prefix 训练同一个）
DATA_PATH = "data/dataset/gemm_size_cache2best.jsonl"

# TODO: 换成你这轮 prefix 训练想要的输出目录
OUT_DIR = "output/gemm-size-cache-prefix-masked"

MAX_LENGTH = 512   # 一条样本的最大 token 长度

L1, L2, L3 = 32768, 1048576, 33554432

# 更严格的系统提示：明确列出所有字段
SYS_PROMPT = """
You are a performance-tuning assistant for GEMM kernels.

Given matrix size (m,n,k) and cache sizes (L1,L2,L3 in bytes),
you MUST output ONLY a JSON object with EXACTLY the following structure:

{
  "params": {
    "MB": <int>,
    "NB": <int>,
    "KB": <int>,
    "MR": <int>,
    "NR": <int>,
    "UNROLL_K": <int>,
    "VEC_WIDTH": <int>,
    "USE_AVX2": <0 or 1>,
    "NUM_THREADS": <int>,
    "OMP_COLLAPSE_IJ": <0 or 1>,
    "PACK_B": <0 or 1>,
    "ALIGN_BYTES": <int>,
    "PREFETCH_DIST": <int>,
    "HANDLE_TAILS": <0 or 1>
  }
}

Do NOT output any other keys.
Do NOT output any explanations, comments, or text outside the JSON.
""".strip()


def fmt(ex):
    """
    把一条样本打包成对话格式：
    <|system|> SYS_PROMPT
    <|user|>   {"task": ..., "input": {...}}
    <|assistant|> {"params": {...}}
    """
    # 这里假设你的数据结构还是：
    # ex["instruction"], ex["input"] (dict), ex["output"] (dict / {"params": {...}})
    user = {
        "task": "recommend_best_schedule_for_size_and_cache",
        "instruction": ex.get(
            "instruction",
            "Given GEMM problem size (m,n,k) and cache sizes, recommend the best schedule parameters.",
        ),
        "input": ex["input"],
    }
    assistant = ex["output"]  # 里面应该有 "params" 字段

    prompt = (
        f"<|system|>\n{SYS_PROMPT}\n"
        f"<|user|>\n{json.dumps(user, ensure_ascii=False)}\n"
        f"<|assistant|>\n{json.dumps(assistant, ensure_ascii=False)}"
    )
    return prompt


def main():
    # ================== 1. 载入数据 ==================
    print("Loading dataset from:", DATA_PATH)
    raw = load_dataset("json", data_files=DATA_PATH, split="train")

    # 简单切一部分做 eval（比如 50 条）
    if len(raw) > 80:
        eval_size = 50
        eval_dataset = raw.select(range(eval_size))
        train_dataset = raw.select(range(eval_size, len(raw)))
    else:
        # 样本本来就不多，就不切 eval 了
        train_dataset = raw
        eval_dataset = None

    # 预先构造 text 字段
    train_texts = train_dataset.map(
        lambda ex: {"text": fmt(ex)},
        remove_columns=train_dataset.column_names,
    )
    if eval_dataset is not None:
        eval_texts = eval_dataset.map(
            lambda ex: {"text": fmt(ex)},
            remove_columns=eval_dataset.column_names,
        )

    # ================== 2. tokenizer & model ==================
    print("Loading tokenizer & base model:", BASE_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
    )

    # prefix 配置：带 projection，32 个虚拟 token
    hidden_size = base_model.config.hidden_size
    print("Model hidden size:", hidden_size)

    peft_config = PrefixTuningConfig(
        task_type=TaskType.CAUSAL_LM,
        num_virtual_tokens=32,     # 可以后面试 16/64 做小 sweep
        prefix_projection=True,
        encoder_hidden_size=hidden_size,
    )

    model = get_peft_model(base_model, peft_config)

    # ================== 3. 只在 assistant 段算 loss 的 tokenize 函数 ==================
    def tokenize_with_labels(example):
        """
        - 对整条 text 编码成 input_ids
        - 只在 <|assistant|> 段计算 loss：
            system + user 这些 token 的 label 全部设为 -100
        """
        text = example["text"]

        split_str = "<|assistant|>\n"
        if split_str not in text:
            raise ValueError("Missing <|assistant|> marker in text.")

        # assistant 段起始的 character 位置
        assist_char_start = text.index(split_str) + len(split_str)

        # 整段编码
        enc_full = tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
        )

        # 只编码前缀部分（system + user）
        prefix_text = text[:assist_char_start]
        enc_prefix = tokenizer(
            prefix_text,
            truncation=True,
            max_length=MAX_LENGTH,
        )

        input_ids = enc_full["input_ids"]
        attention_mask = enc_full["attention_mask"]

        labels = input_ids.copy()
        # 前缀部分（不希望算 loss 的地方）标记为 -100
        prefix_len = len(enc_prefix["input_ids"])
        labels[:prefix_len] = [-100] * prefix_len

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    print("Tokenizing train dataset with label masking...")
    train_tok = train_texts.map(
        tokenize_with_labels,
        batched=False,
        remove_columns=train_texts.column_names,
    )

    if eval_dataset is not None:
        print("Tokenizing eval dataset with label masking...")
        eval_tok = eval_texts.map(
            tokenize_with_labels,
            batched=False,
            remove_columns=eval_texts.column_names,
        )
    else:
        eval_tok = None

    # ================== 4. TrainingArguments ==================
    training_args = TrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,   # 有效 batch size ≈ 8
        num_train_epochs=2.0,            # 比之前 1.5 更强一点
        learning_rate=1e-5,              # 先保持保守，后续可以试 2e-5
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,

        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=3,

        bf16=True,
        optim="adamw_torch",

        evaluation_strategy="epoch" if eval_tok is not None else "no",
    )

    # ================== 5. Trainer ==================
    trainer = Trainer(
        model=model,
        args=training_args,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
    )

    print("Start training Prefix-Tuning...")
    trainer.train()

    print("Saving model & tokenizer to:", OUT_DIR)
    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)


if __name__ == "__main__":
    main()
