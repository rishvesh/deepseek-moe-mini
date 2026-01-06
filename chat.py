import torch
import tiktoken
from train import DeepSeekV3

device = "cuda" if torch.cuda.is_available() else "cpu"
enc = tiktoken.get_encoding("gpt2")

CKPT = "/workspace/checkpoints/deepseek_v3_sft.pt"

print("[INFO] Loading model...")
ckpt = torch.load(CKPT, map_location=device)

model = DeepSeekV3(enc.n_vocab).to(device)
model.load_state_dict(ckpt["model"], strict=True)
model.eval()

@torch.no_grad()
def generate(
    instruction,
    max_new_tokens=200,
    temperature=0.5,
    top_k=30,
    top_p=0.9,
):
    prompt = f"""### Instruction:
{instruction}

### Response:
"""
    prompt_ids = enc.encode(prompt)
    x = torch.tensor(prompt_ids, device=device).unsqueeze(0)

    generated = []

    for _ in range(max_new_tokens):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(x)

        logits = logits[:, -1, :] / temperature

        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")

        probs = torch.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)

        cutoff = cum_probs > top_p
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        sorted_probs[cutoff] = 0.0

        total = sorted_probs.sum(dim=-1, keepdim=True)
        if total.item() == 0 or torch.isnan(total):
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            sorted_probs /= total
            next_idx = torch.multinomial(sorted_probs, 1)
            next_token = sorted_idx.gather(-1, next_idx)

        token_id = next_token.item()
        x = torch.cat([x, next_token], dim=1)

        generated.append(token_id)
        text = enc.decode(generated)

        if "### Instruction:" in text or "### Response:" in text:
            break

        if token_id == enc.eot_token:
            break

    return enc.decode(generated).strip()