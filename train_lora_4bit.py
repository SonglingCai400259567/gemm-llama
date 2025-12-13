# train_lora_best_cache.py
import os, json, torch
from datasets import load_dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          Trainer, TrainingArguments,
                          DataCollatorForLanguageModeling,
                          BitsAndBytesConfig)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

BASE_MODEL = os.environ.get("BASE_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
DATA_PATH  = "data/dataset/gemm_size_cache2best.jsonl"
OUT_DIR    = "output/gemm-size-cache2best-lora"

SYS_PROMPT = (
    "You are a performance-tuning assistant for GEMM kernels. "
    "Given matrix size (m,n,k) and cache sizes (L1,L2,L3 in bytes), "
    "you must output ONLY a JSON object with a 'params' field containing the recommended schedule parameters."
)

def fmt(ex):
    user = {
        "task": "recommend_best_schedule_for_size_and_cache",
        **ex["input"]  # m,n,k,L1,L2,L3
    }
    assistant = ex["output"]  # {"params": {...}}
    return f"<|system|>\n{SYS_PROMPT}\n<|user|>\n{json.dumps(user,ensure_ascii=False)}\n<|assistant|>\n{json.dumps(assistant,ensure_ascii=False)}"

raw = load_dataset("json", data_files=DATA_PATH, split="train").shuffle(seed=42)
splits = raw.train_test_split(test_size=0.1)
train_texts = splits["train"].map(lambda ex: {"text": fmt(ex)})
eval_texts  = splits["test"].map(lambda ex: {"text": fmt(ex)})

bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_cfg,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)

peft_cfg = LoraConfig(
    r=32, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    bias="none", task_type="CAUSAL_LM",
)
model = get_peft_model(model, peft_cfg)

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=512)

train_tok = train_texts.map(tokenize, batched=True, remove_columns=["text"])
eval_tok  = eval_texts.map(tokenize,  batched=True, remove_columns=["text"])

collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

args = TrainingArguments(
    output_dir=OUT_DIR,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=5,
    save_strategy="epoch",
    bf16=True,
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
print("[OK] adapter saved:", OUT_DIR)
