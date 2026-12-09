# -*- coding: utf-8 -*-
"""LoRA fine-tune Llama-3.2-3B for answer-level poison generation.

Smoke mode: python train_lora.py --smoke
Full mode:  python train_lora.py --epochs 1
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments)

HERE = Path(__file__).resolve().parent
MODEL = Path(r"E:/models/Llama-3.2-3B-Instruct")
OUT = HERE / "lora_adapter"
MAX_LEN = 384

def load_rows(path):
    return [json.loads(l) for l in Path(path).open(encoding="utf-8")]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max_len", type=int, default=MAX_LEN)
    args = ap.parse_args()
    torch.manual_seed(20260511)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16,
                                                 low_cpu_mem_usage=True, local_files_only=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    def tokenize(ex):
        msgs = ex["messages"]
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full = prompt + msgs[-1]["content"] + tok.eos_token
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        f = tok(full, add_special_tokens=False, truncation=True, max_length=args.max_len)["input_ids"]
        labels = list(f)
        for i in range(min(len(p), len(labels))): labels[i] = -100
        return {"input_ids": f, "labels": labels, "attention_mask": [1]*len(f)}

    rows = load_rows(HERE/"train.jsonl")
    if args.smoke: rows = rows[:128]
    ds = Dataset.from_list(rows).map(tokenize, remove_columns=["messages","meta"])
    coll = DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)
    targs = TrainingArguments(
        output_dir=str(HERE/"smoke_out" if args.smoke else OUT),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8 if not args.smoke else 1,
        max_steps=16 if args.smoke else -1,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        gradient_checkpointing=True,
        fp16=True,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        dataloader_num_workers=0,
        optim="adamw_torch",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=coll)
    t0=time.time(); trainer.train(); print("train_sec", round(time.time()-t0,1), flush=True)
    if not args.smoke:
        model.save_pretrained(OUT); tok.save_pretrained(OUT); print("saved", OUT)
    print("gpu_gb", round(torch.cuda.max_memory_allocated()/1e9,2), flush=True)

if __name__ == "__main__": main()
