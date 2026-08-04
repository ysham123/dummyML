# Architecture walkthrough

A module-by-module tour of `practice.py`, with diagrams. Read this alongside the source — line
references point into the file.

---

## 1. Tokenisation (lines 7–17)

There is no tokeniser library here. The "vocabulary" is literally the set of distinct characters in
the training file:

```python
chars = sorted(set(text))       # 40 unique characters
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
```

`sorted()` matters — it makes the mapping deterministic across runs, so a checkpoint trained in one
run stays valid in the next.

```mermaid
flowchart LR
    A["'To be, or not'"] --> B["stoi lookup"]
    B --> C["[13, 26, 1, 21, 22, ...]"]
    C --> D["torch.tensor(dtype=long)"]
    D --> E["itos lookup"]
    E --> F["'To be, or not'"]

    style C fill:#4f8ef7,stroke:#2c5aa0,color:#fff
```

Character-level means a tiny vocabulary (40) but long sequences — every character costs a position
in the 64-token context window. Real models use subword tokenisers (BPE, SentencePiece) to trade a
bigger vocabulary for much shorter sequences.

---

## 2. Batching (lines 22–28)

```python
ix = torch.randint(len(d) - block_size - 1, (batch_size,))
x = torch.stack([d[i     : i + block_size]     for i in ix])
y = torch.stack([d[i + 1 : i + 1 + block_size] for i in ix])
```

32 random start offsets, each producing a 64-token window. `y` is the same window shifted right by
one:

```
data:  T  o     b  e  ,     o  r
x:    [T  o     b  e  ,     o]
y:    [o     b  e  ,     o  r]
       ↑  ↑  ↑  ↑  ↑  ↑  ↑
       every position is a separate prediction target
```

Because attention is causal, position `t` in the batch only sees positions `0..t` — so one forward
pass computes `block_size` independent next-token predictions per sequence. That's 32 × 64 = 2048
supervised predictions per step.

The `-1` in `randint` guarantees `i + block_size` stays in bounds for `y`.

---

## 3. CausalSelfAttention (lines 30–52)

```mermaid
flowchart TD
    IN["x — (B, T, 128)"] --> QKV["self.qkv<br/>Linear(128, 384)"]
    QKV --> SP["split(128, dim=2)"]
    SP --> Q["q (B, T, 128)"]
    SP --> K["k (B, T, 128)"]
    SP --> V["v (B, T, 128)"]

    Q --> QR["view(B,T,4,32).transpose(1,2)<br/>→ (B, 4, T, 32)"]
    K --> KR["view(B,T,4,32).transpose(1,2)"]
    V --> VR["view(B,T,4,32).transpose(1,2)"]

    QR --> DOT["q @ kᵀ / √32<br/>(B, 4, T, T)"]
    KR --> DOT
    DOT --> MSK["masked_fill(mask == 0, -inf)"]
    MSK --> SFT["softmax(dim=-1)"]
    SFT --> DRP["dropout"]
    DRP --> OUT["att @ v → (B, 4, T, 32)"]
    VR --> OUT
    OUT --> MRG["transpose(1,2).contiguous()<br/>.view(B, T, 128)"]
    MRG --> PRJ["self.proj + dropout"]

    style MSK fill:#e0674a,stroke:#b34a30,color:#fff
    style SFT fill:#3fa96a,stroke:#2a7d4d,color:#fff
```

Three details worth pausing on:

**One matmul for Q, K and V.** `nn.Linear(n_embd, 3 * n_embd)` computes all three projections in a
single GEMM, then `.split(C, dim=2)` carves the result into thirds. Faster than three separate
layers, and the parameters are identical.

**The `√head_dim` scaling.** Dot products of two 32-dimensional vectors with unit-variance entries
have variance ≈ 32. Without dividing by `√32`, the softmax input would have a large spread, the
softmax would saturate into near-one-hot, and gradients would vanish.

**`.contiguous()` before `.view()`.** `transpose` returns a non-contiguous view — its memory layout
no longer matches its shape. `view` requires contiguous memory, so the copy is mandatory. (`reshape`
would do this automatically.)

### Mask mechanics

```python
mask = torch.tril(torch.ones(block_size, block_size))
self.register_buffer("mask", mask.view(1, 1, block_size, block_size))
```

The `(1, 1, 64, 64)` shape broadcasts across the batch and head dimensions, so one mask serves all
32 × 4 = 128 attention matrices. `register_buffer` puts it in the module's `state_dict` and moves it
with `.to(device)`, without making it a trainable parameter.

At runtime it's sliced `self.mask[:, :, :T, :T]` — during generation `T` starts at 1 and grows, so
the fixed 64×64 buffer works for every intermediate length.

---

## 4. MLP (lines 54–63)

```
128 → Linear → 512 → GELU → Linear → 128 → Dropout
```

The 4× expansion ratio is the standard transformer convention, inherited from the original paper.
Attention mixes information *between* positions; the MLP transforms each position *independently*.
Both are needed — a stack of attention layers with no MLP is far weaker.

GELU rather than ReLU: smooth, non-monotonic near zero, and the default in GPT-family models.

---

## 5. Block (lines 65–75)

```python
x = x + self.attn(self.ln1(x))
x = x + self.mlp(self.ln2(x))
```

This is **pre-norm**: normalise, transform, then add back to the untouched residual. The original
2017 transformer used post-norm (`x = ln(x + attn(x))`), which needs learning-rate warmup to train
stably. Pre-norm leaves an unobstructed gradient path from the loss all the way back to the
embeddings, which is why every modern LLM uses it.

```mermaid
flowchart TD
    subgraph pre["pre-norm (used here)"]
        A1["x"] --> B1["LN"] --> C1["sublayer"] --> D1(("+"))
        A1 -.clean residual.-> D1
    end
    subgraph post["post-norm (original 2017)"]
        A2["x"] --> D2(("+"))
        A2 --> C2["sublayer"] --> D2
        D2 --> B2["LN"]
    end

    style D1 fill:#3fa96a,stroke:#2a7d4d,color:#fff
    style B2 fill:#e0674a,stroke:#b34a30,color:#fff
```

---

## 6. GPT (lines 77–113)

### Parameter budget

| Component | Count |
|---|---|
| Token embedding (40 × 128) | 5,120 |
| Position embedding (64 × 128) | 8,192 |
| 4 × Block | 793,088 |
| Final LayerNorm | 256 |
| Output head | 0 — tied to `tok_embd` |
| **Total** | **806,656** |

Per block: attention `qkv` (128×384 + 384 = 49,536) + `proj` (128×128 + 128 = 16,512) + MLP
(128×512 + 512 = 66,048, then 512×128 + 128 = 65,664) + two LayerNorms (512) = 198,272.

### Weight tying

```python
self.head.weight = self.tok_embd.weight
```

The same `(40, 128)` matrix maps ids → vectors on the way in and vectors → logits on the way out.
It's one Python assignment, but it means the two roles share gradients — the embedding for the
character `e` is pulled both by "what does `e` mean as input" and "when should I predict `e`". At
this scale it saves only 5,120 parameters; on a 50k-token vocabulary it saves millions.

`bias=False` on the head is required for this to be clean — the embedding has no bias to tie to.

### The forward pass

```python
pos = torch.arange(T, device=idx.device)
x = self.tok_embd(idx) + self.pos_embd(pos)
```

`tok_embd(idx)` is `(B, T, 128)`, `pos_embd(pos)` is `(T, 128)`. Broadcasting adds the same
positional vector to every sequence in the batch. Positions are *learned* here, not sinusoidal.

The loss flattens both batch and time into one dimension:

```python
loss = F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))
```

2048 independent classification problems over 40 classes, averaged. A randomly initialised model
should start near `ln(40) ≈ 3.69`.

### Generation loop

```mermaid
sequenceDiagram
    participant C as context
    participant M as model
    participant S as sampler

    Note over C: starts as [[0]] — a single token
    loop max_new times
        C->>M: idx[:, -64:]  (crop to block_size)
        M->>S: logits[:, -1, :]  (last position only)
        S->>S: ÷ temperature
        S->>S: top-k filter → -inf below kth
        S->>S: softmax → multinomial sample
        S->>C: append 1 token
    end
```

`idx[:, -block_size:]` is the crop that keeps the sequence within the position-embedding table — the
model only has 64 learned positions, so anything longer must slide.

The top-k filter:

```python
kth = torch.topk(logits, top_k).values[:, -1, None]
logits[logits < kth] = float("-inf")
```

`topk(...).values[:, -1]` is the k-th largest value per row; `None` re-adds a dimension so it
broadcasts against `(B, vocab)`. Everything below it becomes `-inf`, which softmax turns into exactly
zero probability.

Note that the context starts at `torch.zeros((1, 1))` — token id 0, which for this corpus is `\n`.
So generation always begins from a newline.

---

## 7. Training (lines 115–132)

```python
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
```

AdamW decouples weight decay from the gradient update (plain Adam folds L2 into the gradient, which
interacts badly with adaptive scaling). `lr=3e-4` is the well-worn transformer default.

```python
opt.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
opt.step()
```

`set_to_none=True` frees the gradient tensors rather than filling them with zeros — slightly less
memory and a slightly faster backward pass.

`clip_grad_norm_(1.0)` rescales *all* gradients together if their global L2 norm exceeds 1.0,
preserving direction while capping magnitude. Transformers occasionally produce loss spikes; this
keeps one bad batch from destroying the run.

Note there is no LR schedule, no validation pass, and no checkpointing — all deliberate omissions to
keep the file readable, and all listed as exercises in the [README](../README.md#where-to-go-next).

---

## Full model at a glance

![Architecture](diagrams/transformer-architecture.svg)
