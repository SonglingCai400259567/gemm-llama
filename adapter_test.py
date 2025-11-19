#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Quick sanity check for SeqBn (Pfeiffer-style) adapters with adapter-transformers 4.0.0 / adapters 1.x

功能：
1. 加载基础 CausalLM 模型
2. 使用 AutoAdapterModel 挂载 SeqBnConfig（Pfeiffer 风格瓶颈 adapter）
3. 做一次 forward，确认结构和 adapter 正常
4. 保存一个空的 adapter 到 ./gemm_pfeiffer_empty
"""

import sys
import torch
from transformers import AutoTokenizer
from adapters import AutoAdapterModel, SeqBnConfig   # 注意这里：没有 PfeifferConfig 了


# TODO: 换成你现在 LoRA 用的同一个 base 模型
# 例如: "meta-llama/Meta-Llama-3-8B-Instruct"
MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"

ADAPTER_NAME = "gemm_pfeiffer_seqbn"


def main():
    print(">>> Using Python:", sys.executable)
    print(">>> PyTorch version:", torch.__version__)
    print(">>> Loading base model:", MODEL_NAME)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 使用 AutoAdapterModel 加载支持 adapter 的模型
    #    这是 adapters 提供的类，已经准备好插 adapter
    dtype = torch.float16 if device == "cuda" else torch.float32

    model = AutoAdapterModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    print(">>> Model loaded. Type:", type(model))

    # 3. 定义 SeqBnConfig（= Pfeiffer 风格瓶颈 adapter）
    #    主要参数：reduction_factor 越小，adapter bottleneck 越大（参数更多）
    config = SeqBnConfig(
        reduction_factor=16,   # 相当于原来的 bottleneck_dim 缩放
        non_linearity="relu",
    )

    # 4. 添加一个 adapter
    model.add_adapter(ADAPTER_NAME, config=config)
    print(f">>> Adapter '{ADAPTER_NAME}' added.")

    # 5. 只训练这个 adapter，冻结其它参数
    model.train_adapter(ADAPTER_NAME)
    print(f">>> Adapter '{ADAPTER_NAME}' set to trainable. Base model frozen.")

    # 6. 做一次简单 forward 检查
    test_text = (
        "Size 512x512x512, caches=(32768, 1048576, 33554432) ->\n"
        "{\n"
        '  "params": {\n'
        '    "MB": 384,\n'
        '    "NB": 384,\n'
        '    "KB": 256\n'
        "  }\n"
        "}\n"
    )

    inputs = tokenizer(
        test_text,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    print(">>> Forward pass OK. Logits shape:", outputs.logits.shape)

    # 7. 保存当前（未训练）adapter
    save_dir = "./gemm_pfeiffer_empty"
    model.save_adapter(save_dir, ADAPTER_NAME)
    print(f">>> Empty SeqBn (Pfeiffer-style) adapter saved to: {save_dir}")


if __name__ == "__main__":
    main()
