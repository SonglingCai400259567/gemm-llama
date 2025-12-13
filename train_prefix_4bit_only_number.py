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

# TODO: 改成你自己的训练集路径
DATA_PATH = r"C:\Users\10107\Desktop\unionLLM\high-performance-compiler-design-modify\data\dataset\gemm_size_cache2best.jsonl"

# TODO: 改成这轮数字版 prefix 想保存到的目录
OUT_DIR = r"C:\Users\10107\Desktop\unionLLM\high-performance-compiler-design-modify\output\gemm-prefix-numbers"

MAX_LENGTH = 512

# 数字输出的固定顺序（后面 eval 也要用同一顺序解析）
PARAM_ORDER = [
    "MB",
    "NB",
    "KB",
    "MR",
    "NR",
    "UNROLL_K",
    "VEC_WIDTH",
    "USE_AVX2",
    "NUM_THREADS",
    "OMP_COLLAPSE_IJ",
    "PACK_B",
    "ALIGN_BYTES",
    "PREFETCH_DIST",
    "HANDLE_TAILS",
]

SYS_PROMPT = """
You are a performance-tuning assistant for GEMM kernels.

Given GEMM problem size (m,n,k) and cache sizes (L1,L2,L3 in bytes),
you must output ONLY a single line of space-separated integers.

The 14 integers must be, IN THIS EXACT ORDER:

MB NB KB MR NR UNROLL_K VEC_WIDTH USE_AVX2 NUM_THREADS OMP_COLLAPSE_IJ PACK_B ALIGN_BYTES PREFETCH_DIST HANDLE_TAILS

Do NOT output anything else. No JSON, no explanations, no extra text.
""".strip()


def fmt_numeric(ex):
    """
    把一条样本拼成：
    <|system|> SYS_PROMPT
    <|user|>   {"task": ..., "input": {...}}
    <|assistant|>
    384 384 256 4 16 4 8 1 8 1 1 64 0 1
    """
    user = {
        "task": "recommend_best_schedule_for_size_and_cache",
        "instruction": ex.get(
            "instruction",
            "Given GEMM problem size (m,n,k) and cache sizes, recommend the best schedule parameters.",
        ),
        "input": ex["input"],
    }

    params = ex["output"]["params"] if "params" in ex["output"] else ex["output"]

    nums = []
    for k in PARAM_ORDER:
        v = params[k]
        # 全部转成 int 再转字符串，避免 True/False / float 之类
        if isinstance(v, bool):
            v = int(v)
        nums.append(str(int(v)))

    assistant_line = " ".join(nums)

    text = (
        f"<|system|>\n{SYS_PROMPT}\n"
        f"<|user|>\n{json.dumps(user, ensure_ascii=False)}\n"
        f"<|assistant|>\n{assistant_line}"
    )
    return text


def main():
    # ============== 1. 载入数据并构造 text ==============
    print("Loading dataset from:", DATA_PATH)
    raw = load_dataset("json", data_files=DATA_PATH, split="train")

    # 简单划一点 eval 出来
    if len(raw) > 80:
        eval_size = 50
        eval_dataset = raw.select(range(eval_size))
        train_dataset = raw.select(range(eval_size, len(raw)))
    else:
        train_dataset = raw
        eval_dataset = None

    train_texts = train_dataset.map(
        lambda ex: {"text": fmt_numeric(ex)},
        remove_columns=train_dataset.column_names,
    )
    if eval_dataset is not None:
        eval_texts = eval_dataset.map(
            lambda ex: {"text": fmt_numeric(ex)},
            remove_columns=eval_dataset.column_names,
        )

    # ============== 2. tokenizer & base 模型 ==============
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

    hidden_size = base_model.config.hidden_size
    print("Model hidden size:", hidden_size)

    # ============== 3. Prefix 配置 ==============
    peft_config = PrefixTuningConfig(
        task_type=TaskType.CAUSAL_LM,
        num_virtual_tokens=32,   # 可以之后试 16/64 做对比
        prefix_projection=True,
        encoder_hidden_size=hidden_size,
    )

    model = get_peft_model(base_model, peft_config)

    # ============== 4. 带 mask 的 tokenize（只在 assistant 段算 loss） ==============
    def tokenize_with_labels(example):
        """
        - 对整条 text 编码成 input_ids
        - 只在 <|assistant|> 之后那行数字上计算 loss
        """
        text = example["text"]
        split_str = "<|assistant|>\n"
        if split_str not in text:
            raise ValueError("Missing <|assistant|> in text.")

        assist_char_start = text.index(split_str) + len(split_str)

        enc_full = tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
        )

        prefix_text = text[:assist_char_start]
        enc_prefix = tokenizer(
            prefix_text,
            truncation=True,
            max_length=MAX_LENGTH,
        )

        input_ids = enc_full["input_ids"]
        attention_mask = enc_full["attention_mask"]

        labels = input_ids.copy()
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

    # ============== 5. TrainingArguments ==============
    training_args = TrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,      # 有效 batch ≈ 8
        num_train_epochs=3.0,               # 先 3 个 epoch，看情况再调
        learning_rate=2e-5,                 # 数字输出更简单，可以稍微大一点
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,

        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=3,

        bf16=True,
        optim="adamw_torch",

        evaluation_strategy="epoch" if eval_tok is not None else "no",
    )

    # ============== 6. Trainer ==============
    trainer = Trainer(
        model=model,
        args=training_args,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
    )

    print("Start training Prefix-Tuning (numbers only)...")
    trainer.train()

    print("Saving model & tokenizer to:", OUT_DIR)
    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)


if __name__ == "__main__":
    main()

'''
Start training Prefix-Tuning (numbers only)...
{'loss': 2.239, 'grad_norm': 45.443580627441406, 'learning_rate': 9.523809523809525e-06, 'epoch': 0.15}
{'loss': 0.4813, 'grad_norm': 18.03156089782715, 'learning_rate': 1.904761904761905e-05, 'epoch': 0.29}
{'loss': 0.1797, 'grad_norm': 7.741485595703125, 'learning_rate': 1.9880878960910772e-05, 'epoch': 0.44}
{'loss': 0.0751, 'grad_norm': 8.865538597106934, 'learning_rate': 1.947274472298717e-05, 'epoch': 0.58}
{'loss': 0.0427, 'grad_norm': 2.4845895767211914, 'learning_rate': 1.8786122450571485e-05, 'epoch': 0.73}
{'loss': 0.0025, 'grad_norm': 0.10939740389585495, 'learning_rate': 1.7841198065767103e-05, 'epoch': 0.87}
{'eval_loss': 9.686164412414655e-05, 'eval_runtime': 9.2789, 'eval_samples_per_second': 5.389, 'eval_steps_per_second': 0.754, 'epoch': 0.99}'''