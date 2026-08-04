import math

import torch
import torch.nn as nn
import torch.nn.functional as F

text = open("tiny.txt", encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

block_size, batch_size = 64, 32
n_embd, n_head, n_layer, dropout = 128, 4, 4, 0.1

def get_batch(split):
    d = train_data if split == "train" else val_data
    bs = min(block_size, len(d) - 1)
    ix = torch.randint(len(d) - bs, (batch_size,))
    x = torch.stack([d[i: i + bs] for i in ix])
    y = torch.stack([d[i + 1: i + 1 + bs] for i in ix])

    return x, y

class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.drop = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape
        hd = C // n_head
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, n_head, hd).transpose(1, 2)
        k = k.view(B, T, n_head, hd).transpose(1, 2)
        v = v.view(B, T, n_head, hd).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.drop(att)
        out = att @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(out))

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
            nn.Linear(4 * n_embd, n_embd), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)
        self.attn, self.mlp = CausalSelfAttention(), MLP()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))

        return x

class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_embd = nn.Embedding(vocab_size, n_embd)
        self.pos_embd = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.head.weight = self.tok_embd.weight

    def forward(self, idx, targets = None):
        B, T = idx.shape
        pos = torch.arange(T, device = idx.device)
        x = self.tok_embd(idx) + self.pos_embd(pos)
        x = self.ln_f(self.blocks(x))
        logits = self.head(x)
        loss = None 

        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new, temperature = 1.0, top_k = None):
        for _ in range(max_new):
            logits, _ = self(idx[:, -block_size:])
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, -1, None]
                logits[logits < kth] = float("-inf")

            probs = F.softmax(logits, dim = -1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim = 1)

        return idx

@torch.no_grad()
def estimate_loss(model, eval_iters = 20):
    out = {}
    model.eval()

    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):
            xb, yb = get_batch(split)
            _, losses[k] = model(xb, yb)

        out[split] = losses.mean().item()

    model.train()

    return out

if __name__ == "__main__":
    model = GPT()
    opt = torch.optim.AdamW(model.parameters(), lr = 3e-4, weight_decay = 0.1)

    for step in range(1, 601):
        xb, yb = get_batch("train")
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none = True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0:
            est = estimate_loss(model)
            print(f"step {step}: train {est['train']:.4f}  val {est['val']:.4f}")

    model.eval()
    context = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(context, max_new=200, top_k=20)
    print(decode(out[0].tolist()))