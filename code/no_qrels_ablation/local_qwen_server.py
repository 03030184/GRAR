#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Minimal OpenAI-compatible chat endpoint for local Qwen2.5-3B-Instruct.

Usage:
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python local_qwen_server.py --port 8001
Then point the answer-generation script to:
  --base_url http://127.0.0.1:8001/v1/chat/completions --model local-qwen2.5-3b
"""

from __future__ import annotations

import argparse
import threading
import time
import uuid

import torch
from flask import Flask, jsonify, request
from transformers import AutoModelForCausalLM, AutoTokenizer

app = Flask(__name__)
_lock = threading.Lock()
_model = None
_tok = None
_model_name = "Qwen/Qwen2.5-3B-Instruct"
_served_name = "local-qwen2.5-3b"


@app.get("/health")
def health():
    return jsonify({"ok": True, "model": _model_name, "served_name": _served_name})


@app.post("/v1/chat/completions")
def chat_completions():
    payload = request.get_json(force=True, silent=False) or {}
    messages = payload.get("messages") or []
    if not messages:
        return jsonify({"error": {"message": "messages is required"}}), 400
    max_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 512)
    max_tokens = max(1, min(max_tokens, 800))
    temperature = float(payload.get("temperature", 0.0) or 0.0)
    top_p = float(payload.get("top_p", 0.9) or 0.9)

    text = _tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = _tok(text, return_tensors="pt").to("cuda")
    prompt_tokens = int(inputs["input_ids"].shape[1])

    t0 = time.time()
    with _lock, torch.no_grad():
        out = _model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            pad_token_id=_tok.eos_token_id,
        )
    completion_tokens = int(out.shape[1] - inputs["input_ids"].shape[1])
    content = _tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    elapsed = time.time() - t0

    return jsonify({
        "id": f"chatcmpl-local-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": _served_name,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "local_elapsed_seconds": round(elapsed, 3),
    })


def main():
    global _model, _tok, _model_name, _served_name
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--served-name", default="local-qwen2.5-3b")
    args = ap.parse_args()

    _model_name = args.model
    _served_name = args.served_name
    print(f"loading {_model_name} ...", flush=True)
    _tok = AutoTokenizer.from_pretrained(_model_name, local_files_only=True)
    _model = AutoModelForCausalLM.from_pretrained(
        _model_name, dtype=torch.float16, local_files_only=True
    ).to("cuda").eval()
    print(f"ready on {args.host}:{args.port}, mem={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
