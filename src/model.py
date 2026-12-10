"""Model loading."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_llm(model_name, cache_dir=None, seqlen=2048, dtype="float16"):
    """Load a causal-LM for pruning.

    dtype: 'float16' (default) or 'bfloat16' (use for models that overflow fp16,
    e.g. some Qwen2.5 checkpoints). device_map='auto' places the model on the
    available GPU(s); this reference release targets single-GPU models (<=13B).
    """
    td = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=td,
        cache_dir=cache_dir,
        low_cpu_mem_usage=True,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.seqlen = min(seqlen, model.config.max_position_embeddings)
    model.eval()
    return model


def get_tokenizer(model_name, cache_dir=None):
    return AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=False)
