import os
import math
import random
import torch
import torch.nn as nn
from torch.nn import functional as F
from datasets import load_dataset
import tiktoken
from train import DeepSeekV3  

device = "cuda" if torch.cuda.is_available() else "cpu"

BASE_CKPT = "/workspace/checkpoints/deepseek_v3_small.pt"
SAVE_DIR  = "/workspace/checkpoints"
SFT_CKPT  = os.path.join(SAVE_DIR, "deepseek_v3_sft.pt")
os.makedirs(SAVE_DIR, exist_ok=True)


batch_size = 8            
grad_accum_steps = 4      
block_size = 512
max_steps = 2000          
lr = 2e-5                
weight_decay = 0.05

torch.set_float32_matmul_precision("high")

enc = tiktoken.get_encoding("gpt2")
PAD_ID = enc.eot_token

print(f"[INFO] Loading base model from {BASE_CKPT}...")
if not os.path.exists(BASE_CKPT):
    raise FileNotFoundError(f"Base checkpoint not found at {BASE_CKPT}. Please run train.py first.")

ckpt = torch.load(BASE_CKPT, map_location=device)
model = DeepSeekV3(enc.n_vocab).to(device)
model.load_state_dict(ckpt["model"], strict=True)
model.train()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=lr,
    weight_decay=weight_decay,
    betas=(0.9, 0.95)
)

print("[INFO] Loading and processing Alpaca dataset...")
ds = load_dataset("yahma/alpaca-cleaned", split="train")

processed_examples = []

for ex in ds:
    if ex["input"].strip():
        instruction_text = f"### Instruction:\n{ex['instruction']}\n\n### Input:\n{ex['input']}\n\n### Response:\n"
    else:
        instruction_text = f"### Instruction:\n{ex['instruction']}\n\n### Response:\n"
    
    response_text = ex['output'] + "<|endoftext|>"

    instruction_ids = enc.encode(instruction_text)
    response_ids = enc.encode(response_text)
    
    full_ids = instruction_ids + response_ids
    
    labels = ([-100] * len(instruction_ids)) + response_ids
    
    if len(full_ids) > block_size:
        full_ids = full_ids[:block_size]
        labels = labels[:block_size]
    
    processed_examples.append((full_ids, labels))

print(f"[INFO] Prepared {len(processed_examples)} examples for SFT")

def get_batch():
    indices = random.sample(range(len(processed_examples)), batch_size)
    
    x_batch = []
    y_batch = []
    
    for idx in indices:
        ids, lbls = processed_examples[idx]
        
        pad_len = block_size - len(ids)
        
        x_batch.append(ids + [PAD_ID] * pad_len)
        y_batch.append(lbls + [-100] * pad_len)

    return (
        torch.tensor(x_batch, device=device),
        torch.tensor(y_batch, device=device),
    )

start_step = 0
if os.path.exists(SFT_CKPT):
    print("[INFO] Resuming from existing SFT checkpoint...")
    sft_ckpt = torch.load(SFT_CKPT, map_location=device)
    model.load_state_dict(sft_ckpt["model"])
    start_step = sft_ckpt.get("step", 0) + 1

print(f"[INFO] Starting SFT on {device}...")

try:
    for step in range(start_step, max_steps):
        frac = step / max_steps
        curr_lr = lr * (1.0 - frac)
        for param_group in optimizer.param_groups:
            param_group['lr'] = curr_lr

        optimizer.zero_grad()
        accum_loss = 0.0

        for _ in range(grad_accum_steps):
            xb, yb = get_batch()
            
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, base_loss = model(xb)
                
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)), 
                    yb.view(-1), 
                    ignore_index=-100
                )
            scaled_loss = (loss / grad_accum_steps)
            scaled_loss.backward()
            accum_loss += scaled_loss.item()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 10 == 0:
            print(f"Step {step:4d} | Loss: {accum_loss:.4f} | LR: {curr_lr:.2e}")

        if step > 0 and step % 250 == 0:
            torch.save({
                "model": model.state_dict(),
                "step": step,
                "optimizer": optimizer.state_dict()
            }, SFT_CKPT)
            print(f"[Checkpoint] Saved to {SFT_CKPT}")

except KeyboardInterrupt:
    print("\n[WARN] Manual interrupt. Saving state...")

torch.save({
    "model": model.state_dict(),
    "step": max_steps,
}, SFT_CKPT)

print(f"[DONE] SFT Complete. Model saved to {SFT_CKPT}")