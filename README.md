# DeepSeek-MoE-Mini

A compact, from-scratch PyTorch implementation of a **DeepSeek-inspired decoder-only language model** built to explore sparse Mixture-of-Experts routing, low-rank latent attention, rotary position embeddings, and hybrid optimization.

The goal of this project is not to reproduce DeepSeek-V3 exactly. Instead, it isolates several of the ideas that make modern sparse language models interesting and implements them in a small, readable training pipeline that can be studied end to end.

## Highlights

- **Sparse 2-of-8 Mixture-of-Experts (MoE)** in every transformer block
- **MLA-style low-rank KV pathway** with a compressed latent representation
- **Rotary Positional Embeddings (RoPE)** on a dedicated positional subspace
- **RMSNorm** and tied token-embedding / language-model-head weights
- **Router auxiliary loss + z-loss** for more stable expert routing
- **Custom Muon optimizer implementation** for selected matrix parameters
- **Hybrid Muon + AdamW pretraining**
- **bfloat16 autocast**, gradient accumulation, clipping, cosine LR decay, and checkpoint resume
- End-to-end **pretraining → supervised fine-tuning → interactive generation** workflow

## Architecture

The current configuration in `train.py` uses:

| Component | Configuration |
|---|---:|
| Transformer layers | 16 |
| Hidden dimension | 768 |
| Attention heads | 12 |
| Experts per MoE layer | 8 |
| Experts activated per token | 2 |
| KV latent rank | 128 |
| RoPE subspace / head | 32 |
| Training block size | 512 tokens |
| Pretraining batch size | 16 |
| Gradient accumulation | 8 |
| Effective pretraining batch | 128 sequences |
| Tokenizer | GPT-2 BPE via `tiktoken` |

With the GPT-2 vocabulary and the current configuration, the model contains approximately **672M total parameters**. Only the routed experts selected by the top-2 gate are evaluated for each token.

## Model Components

### 1. Sparse Mixture-of-Experts

Each transformer block replaces a dense feed-forward layer with eight independent experts.

For every token, a learned router computes expert probabilities and selects the top two:

```text
token
  │
  ▼
router ──► top-2 experts
            │      │
            ▼      ▼
         Expert A Expert B
            │      │
            └──┬───┘
               ▼
        weighted mixture
````

The routing objective includes:

* a load-balancing auxiliary term
* a router z-loss based on `logsumexp`

This keeps the implementation small while exposing the core mechanics of sparse expert routing.

### 2. MLA-Style Latent Attention

Instead of projecting keys and values directly from the full hidden state, the attention module first compresses the hidden representation:

```text
hidden state
     │
     ▼
 low-rank KV latent
   /          \
  ▼            ▼
content K/V   RoPE K
```

The latent KV dimension is 128, while queries use separate content and RoPE projections. Content and positional features are concatenated before PyTorch's causal scaled-dot-product attention.

This is **inspired by Multi-Head Latent Attention**, but it is intentionally a simplified research implementation rather than a faithful reproduction of DeepSeek's production MLA stack.

### 3. Hybrid Muon + AdamW Optimization

Pretraining partitions parameters into two groups.

Selected near-square matrix parameters are optimized with a custom Muon-style update that applies an iterative matrix orthogonalization step. Embeddings, routing parameters, low-rank projections, RoPE projections, and other parameters fall back to AdamW.

Both optimizers are stepped together during pretraining with cosine learning-rate decay.

## Training Pipeline

```text
OpenWebText + TinyStories + Wikipedia
                  │
                  ▼
              train.py
                  │
        base pretrained checkpoint
                  │
                  ▼
            train_sft.py
          Alpaca instruction data
                  │
                  ▼
             SFT checkpoint
                  │
                  ▼
               chat.py
```

### Pretraining Data

`train.py` streams samples from:

* `openwebtext`
* `roneneldan/TinyStories`
* English Wikipedia (`20231101.en`)

The text is tokenized with the GPT-2 tokenizer from `tiktoken` and sampled into causal next-token prediction batches.

### Supervised Fine-Tuning

`train_sft.py` loads `yahma/alpaca-cleaned` and fine-tunes the pretrained checkpoint using an instruction format:

```text
### Instruction:
...

### Input:
...

### Response:
...
```

Prompt tokens are masked from the supervised loss, so training is applied to the response portion.

### Generation

`chat.py` loads the SFT checkpoint and performs autoregressive sampling with:

* temperature scaling
* top-k filtering
* top-p / nucleus filtering

## Repository Structure

```text
deepseek-moe-mini/
├── train.py          # model, MoE/attention layers, Muon, pretraining loop
├── train_sft.py      # Alpaca supervised fine-tuning
├── chat.py           # interactive autoregressive generation
├── requirements.txt
└── README.md
```

## Setup

### Requirements

* Python 3.10+
* PyTorch 2.8+
* A CUDA-capable GPU is strongly recommended
* Enough memory for the current ~672M-parameter configuration

Install dependencies:

```bash
git clone https://github.com/rishvesh/deepseek-moe-mini.git
cd deepseek-moe-mini
pip install -r requirements.txt
```

The scripts currently save checkpoints under:

```text
/workspace/checkpoints/
```

Change `SAVE_DIR` / checkpoint paths in the scripts if your environment uses a different location.

## Run

### 1. Pretrain

```bash
python train.py
```

This produces:

```text
/workspace/checkpoints/deepseek_v3_small.pt
```

Training resumes automatically if that checkpoint already exists.

### 2. Supervised Fine-Tune

```bash
python train_sft.py
```

This loads the pretrained checkpoint and writes:

```text
/workspace/checkpoints/deepseek_v3_sft.pt
```

### 3. Chat

```bash
python chat.py
```

`chat.py` loads the SFT checkpoint and starts interactive instruction generation.

## Training Details

The default pretraining loop uses:

* 10,000 optimization steps
* batch size 16
* 8 gradient-accumulation steps
* bfloat16 autocast
* gradient norm clipping at 1.0
* cosine LR decay
* periodic checkpointing every 1,000 steps
* automatic checkpoint save on interruption

SFT uses:

* batch size 8
* 4 gradient-accumulation steps
* 2,000 steps
* AdamW
* linear learning-rate decay
* response-only supervised loss
* checkpointing every 250 steps

## What This Project Is — and Is Not

This repository is an educational / experimental implementation of ideas found in recent sparse transformer systems.

It **does implement** the model, router, experts, low-rank attention pathway, positional encoding, optimizer logic, training loop, SFT loop, and sampling code directly in PyTorch.

It **does not claim to be a faithful reimplementation of DeepSeek-V2 or DeepSeek-V3**, nor does it reproduce their full training stack, distributed systems, exact architecture, tokenizer, data mixture, or published checkpoints.

That distinction is intentional: the project is meant to make the underlying mechanisms small enough to inspect, modify, and experiment with.

## Ideas for Further Work

* Add a real autoregressive KV cache for generation
* Track per-expert routing utilization during training
* Add validation loss / perplexity evaluation
* Benchmark dense vs. MoE compute and memory
* Add capacity factors and token dropping / overflow handling
* Move architecture and training hyperparameters into a config file
* Add distributed expert parallelism
* Publish training curves and sample generations

## Acknowledgements

Architecture ideas are inspired by the DeepSeek family of models and the broader literature on sparse Mixture-of-Experts transformers, rotary position embeddings, low-rank attention, and Muon-style optimization.

This repository is an independent educational implementation and is not affiliated with DeepSeek.
