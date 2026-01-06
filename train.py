import os
import math
import random
import torch
import torch.nn as nn
from torch.nn import functional as F
from datasets import load_dataset
import tiktoken

assert torch.__version__ >= "2.8", "RTX 5090 requires PyTorch >= 2.8"

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_float32_matmul_precision("high")

SAVE_DIR = "/workspace/checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)
CKPT_PATH = os.path.join(SAVE_DIR, "deepseek_v3_small.pt")

print(f"[INFO] Checkpoints saved to {CKPT_PATH}")

n_layer = 16
n_embd  = 768
n_head  = 12
num_experts = 8
top_k = 2

context = 1024
block_size = 512
batch_size = 16
grad_accum_steps = 8
max_iters = 10000

kv_lora_rank = 128
qk_rope_head_dim = 32

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

def get_rope_embeddings(T, head_dim, device):
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=device) / head_dim))
    t = torch.arange(T, device=device)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]

def apply_rope(x, cos, sin):
    d = x.shape[-1] // 2
    return (x * cos) + (torch.cat((-x[..., d:], x[..., :d]), dim=-1) * sin)

class MLA(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.kv_down = nn.Linear(n_embd, kv_lora_rank, bias=False)
        self.kv_norm = RMSNorm(kv_lora_rank)
        self.kv_up   = nn.Linear(kv_lora_rank, n_embd * 2, bias=False)

        self.q_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.q_rope_proj = nn.Linear(n_embd, qk_rope_head_dim * n_head, bias=False)
        self.k_rope_proj = nn.Linear(kv_lora_rank, qk_rope_head_dim * n_head, bias=False)

        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape

        q_content = self.q_proj(x).view(B, T, self.n_head, self.head_dim)
        q_rope = self.q_rope_proj(x).view(B, T, self.n_head, qk_rope_head_dim)

        kv_latent = self.kv_norm(self.kv_down(x))
        kv = self.kv_up(kv_latent).view(B, T, self.n_head, 2 * self.head_dim)
        k_content, v = kv.chunk(2, dim=-1)

        k_rope = self.k_rope_proj(kv_latent).view(B, T, self.n_head, qk_rope_head_dim)

        q_rope = apply_rope(q_rope.transpose(1, 2), cos, sin)
        k_rope = apply_rope(k_rope.transpose(1, 2), cos, sin)

        q = torch.cat([q_content.transpose(1, 2), q_rope], dim=-1)
        k = torch.cat([k_content.transpose(1, 2), k_rope], dim=-1)

        v = v.transpose(1, 2)
        v = torch.cat([v, torch.zeros(B, self.n_head, T, qk_rope_head_dim, device=x.device)], dim=-1)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y[..., :self.head_dim].transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(y)

class MoE(nn.Module):
    def __init__(self, n_embd, num_experts, top_k):
        super().__init__()
        self.router = nn.Linear(n_embd, num_experts, bias=False)
        nn.init.orthogonal_(self.router.weight, gain=0.1)

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd, bias=False),
                nn.GELU(),
                nn.Linear(4 * n_embd, n_embd, bias=False),
            )
            for _ in range(num_experts)
        ])
        self.top_k = top_k

    def forward(self, x):
        B, T, C = x.shape
        flat = x.view(-1, C)

        logits = self.router(flat)
        probs = F.softmax(logits, dim=-1)
        scores, idx = torch.topk(probs, self.top_k, dim=-1)
        scores /= scores.sum(dim=-1, keepdim=True)

        out = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            mask = (idx == i)
            if mask.any():
                tok, pos = torch.where(mask)
                out[tok] += expert(flat[tok]) * scores[tok, pos].unsqueeze(-1)

        z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean() * 1e-4
        v_mask = torch.zeros_like(probs).scatter_(1, idx, 1)
        aux = (probs.mean(0) * v_mask.mean(0)).sum() * self.top_k

        return out.view(B, T, C), aux + z_loss


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = RMSNorm(n_embd)
        self.ln2 = RMSNorm(n_embd)
        self.attn = MLA(n_embd, n_head)
        self.moe = MoE(n_embd, num_experts, top_k)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        m, aux = self.moe(self.ln2(x))
        return x + m, aux


class DeepSeekV3(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.token_emb = nn.Embedding(vocab, n_embd)
        self.blocks = nn.ModuleList([Block() for _ in range(n_layer)])
        self.ln_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab, bias=False)
        self.token_emb.weight = self.lm_head.weight

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_emb(idx)
        cos, sin = get_rope_embeddings(T, qk_rope_head_dim, x.device)

        aux_total = 0
        for blk in self.blocks:
            x, aux = blk(x, cos, sin)
            aux_total += aux

        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            ) + 0.01 * aux_total
        return logits, loss
def is_muon_param(name, p):
    if p.ndim != 2:
        return False

    if "token_emb" in name or "lm_head" in name:
        return False

    if "kv_down" in name or "kv_up" in name:
        return False
    if "q_rope_proj" in name or "k_rope_proj" in name:
        return False

    if "router" in name:
        return False

    h, w = p.shape
    if abs(h - w) > 8:
        return False

    return True

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.95):
        super().__init__(params, dict(lr=lr, momentum=momentum))
    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None: continue
                st = self.state.setdefault(p, {})
                if "m" not in st:
                    st["m"] = torch.zeros_like(p.grad)
                st["m"].mul_(g["momentum"]).add_(p.grad)
                X = st["m"].to(torch.bfloat16)
                if X.ndim == 2 and X.size(0) > X.size(1):
                    X = X.T
                for _ in range(5):
                    A = X @ X.T
                    X = 3.4445 * X - 4.7750 * (A @ X) + 2.0315 * (A @ A @ X)
                if X.ndim == 2 and X.size(0) > X.size(1):
                    X = X.T
                p.add_(X.to(p.dtype), alpha=-g["lr"])


if __name__ == "__main__":
    enc = tiktoken.get_encoding("gpt2")
    
    def load_and_sample(ds_name, config, text_key, max_chars, split="train", trust_code=False):
        ds = load_dataset(
            ds_name,
            config,
            streaming=True,
            trust_remote_code=trust_code
        )

        if hasattr(ds, "keys"):
            ds = ds[split]
    
        merged = ""
        count = 0
    
        for ex in ds:
            if isinstance(ex, str):
                text = ex
            elif isinstance(ex, dict):
                text = ex.get(text_key)
                if not isinstance(text, str):
                    continue
            else:
                continue
    
            merged += text + "\n"
            count += 1
    
            if len(merged) >= max_chars:
                break
    
        print(f"[DATA] Loaded {count} samples, {len(merged):,} chars")
        return merged
    
    print("[INFO] Loading datasets...")
    owt = load_and_sample(
        "openwebtext",
        "plain_text",       
        "text",
        300_000_000
    )
    
    ts = load_and_sample(
        "roneneldan/TinyStories",
        "default",
        "text",
        120_000_000
    )
    
    wiki = load_and_sample(
        "wikimedia/wikipedia",
        "20231101.en",  
        "text",
        120_000_000
    )
    
    text = owt * 2 + ts + wiki
    del owt, ts, wiki
    
    print("[INFO] Tokenizing...")
    train_tokens = torch.tensor(enc.encode_ordinary(text), dtype=torch.long)
    
    print(f"[INFO] Total tokens: {len(train_tokens)}")
    
    assert len(train_tokens) > block_size * 2, (
        f"Dataset too small: {len(train_tokens)} tokens "
        f"(need > {block_size * 2})"
    )
    
    def get_batch():
        max_i = len(train_tokens) - block_size - 1
        assert max_i > 0, "Not enough tokens for one batch"
        i = torch.randint(0, max_i, (batch_size,))
        x = torch.stack([train_tokens[j:j+block_size] for j in i]).to(device)
        y = torch.stack([train_tokens[j+1:j+block_size+1] for j in i]).to(device)
        return x, y

    model = DeepSeekV3(enc.n_vocab).to(device)
    muon_params = []
    adam_params = []
    
    for name, p in model.named_parameters():
        if is_muon_param(name, p):
            muon_params.append(p)
        else:
            adam_params.append(p)
    
    opt_muon = Muon(muon_params, lr=0.004)
    opt_adam = torch.optim.AdamW(adam_params, lr=1.5e-4, weight_decay=0.1)
    start_iter = 0
    if os.path.exists(CKPT_PATH):
        print("[INFO] Loading checkpoint...")
        ckpt = torch.load(CKPT_PATH, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt_muon.load_state_dict(ckpt["opt_muon"])
        opt_adam.load_state_dict(ckpt["opt_adam"])
        start_iter = ckpt["iter"] + 1
    
    print("[INFO] Starting training...")
    try:
        for i in range(start_iter, max_iters):
            lr_mult = 0.5 * (1 + math.cos(math.pi * i / max_iters))
            for g in opt_muon.param_groups: g["lr"] = 0.01 * lr_mult
            for g in opt_adam.param_groups: g["lr"] = 3e-4 * lr_mult
    
            opt_muon.zero_grad(); opt_adam.zero_grad()
            for _ in range(grad_accum_steps):
                xb, yb = get_batch()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(xb, yb)
                (loss / grad_accum_steps).backward()
    
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_muon.step(); opt_adam.step()
    
            if i % 100 == 0:
                print(f"Step {i} | Loss {loss.item():.4f}")
    
            if i > 0 and i % 1000 == 0:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "opt_muon": opt_muon.state_dict(),
                        "opt_adam": opt_adam.state_dict(),
                        "iter": i,
                    },
                    CKPT_PATH
                )
                print(f"[Checkpoint] Saved at step {i}")
    
    except KeyboardInterrupt:
        print("[WARN] Interrupted — saving checkpoint...")
        torch.save(
            {
                "model": model.state_dict(),
                "opt_muon": opt_muon.state_dict(),
                "opt_adam": opt_adam.state_dict(),
                "iter": i,
            },
            CKPT_PATH
        )
        raise
    
    torch.save(
        {
            "model": model.state_dict(),
            "opt_muon": opt_muon.state_dict(),
            "opt_adam": opt_adam.state_dict(),
            "iter": max_iters,
        },
        CKPT_PATH
    )
    
    print("[DONE] Training complete.")
    

