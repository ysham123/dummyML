<div align="center">

# dummyML

**A minimal character-level GPT built from scratch in ~130 lines of PyTorch.**

![PyTorch](https://img.shields.io/badge/PyTorch-From_Scratch-0F172A?style=flat-square&logo=pytorch&logoColor=EE4C2C)
![Params](https://img.shields.io/badge/Parameters-806K-0F172A?style=flat-square)
[![License: MIT](https://img.shields.io/badge/license-MIT-0F172A?style=flat-square)](LICENSE)

[Quick start](#quick-start) · [Architecture](#architecture) · [Tensor shapes](#tensor-shapes-at-a-glance) · [Training loop](#training-loop) · [Generation](#generation) · [Bugs fixed](#bugs-fixed)

</div>

---

No `nn.Transformer`, no HuggingFace, no tokenizer library — just embeddings, causal self-attention, an MLP, and a training loop you can read top to bottom in one sitting.

It trains on a 603-character snippet of Hamlet's soliloquy (`tiny.txt`) and generates text. It will **not** produce good Shakespeare — the point is that every line of the architecture is visible and hackable.

```
practice.py    152 lines
parameters     806,656 (~0.81M)
vocab          40 characters
training data  603 characters (Hamlet)
```

## Quick start

```bash
pip install torch
python practice.py
```

An actual run (numbers and text will vary — the model is randomly initialised and sampling is
stochastic):

```
step 100: train 2.3544  val 3.0482
step 200: train 1.9538  val 3.2660
step 300: train 1.6029  val 3.6743
step 400: train 1.1598  val 4.3892
step 500: train 0.6461  val 5.6405
step 600: train 0.3059  val 7.8656

No sleep, perchance tham—ayy ce come,
When we thave shuffff shis s mofl morthil,
Mufe tor tal sle p direagh o tof to dreay s we we we he har
Thavof s s oufliort cof ous cke, tagatags outis t tuffeses
```

Training runs 600 steps on CPU in about half a minute.

**Watch the two numbers diverge.** Train loss falls to 0.31 while val loss *climbs* from 3.05 to
7.87 — a textbook overfitting curve. An 807K-parameter model against 603 characters of text has more
than enough capacity to memorise the entire training set verbatim, and that's exactly what it does.
You can see it in the samples: intact fragments like `perchance`, `When we` and `shuffl` are lifted
straight out of `tiny.txt`, stitched together with noise.

That's the honest result for a dataset this small, and it's the most useful thing this repo
demonstrates. Point it at a real corpus (see [Where to go next](#where-to-go-next)) and the val curve
starts behaving.

---

## Architecture

The whole model, end to end:

```mermaid
flowchart TD
    A["idx — token ids<br/>(B, T)"] --> B["Token Embedding<br/>nn.Embedding(40, 128)"]
    A2["pos = arange(T)"] --> C["Position Embedding<br/>nn.Embedding(64, 128)"]
    B --> D(("+"))
    C --> D
    D --> E["Block 1"]
    E --> F["Block 2"]
    F --> G["Block 3"]
    G --> H["Block 4"]
    H --> I["LayerNorm (ln_f)"]
    I --> J["Linear head → vocab<br/>weights tied to tok_embd"]
    J --> K["logits<br/>(B, T, 40)"]
    K --> L["cross_entropy vs targets"]

    style D fill:#4f8ef7,stroke:#2c5aa0,color:#fff
    style K fill:#3fa96a,stroke:#2a7d4d,color:#fff
    style L fill:#e0674a,stroke:#b34a30,color:#fff
```

Note the **weight tying** on line 85 — `self.head.weight = self.tok_embd.weight`. The output
projection reuses the input embedding matrix, saving `vocab_size × n_embd` parameters and usually
helping small models.

### Inside one Block

Pre-norm residual design: LayerNorm happens *before* each sublayer, and the residual path stays
clean all the way from input to output. This is what makes deep stacks trainable.

```mermaid
flowchart TD
    X["x"] --> LN1["LayerNorm 1"]
    LN1 --> ATT["Causal Self-Attention"]
    ATT --> ADD1(("+"))
    X --> ADD1
    ADD1 --> LN2["LayerNorm 2"]
    LN2 --> MLP["MLP<br/>128 → 512 → GELU → 128"]
    MLP --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> OUT["x out"]

    style ADD1 fill:#4f8ef7,stroke:#2c5aa0,color:#fff
    style ADD2 fill:#4f8ef7,stroke:#2c5aa0,color:#fff
```

### Causal self-attention

One fused `nn.Linear` produces Q, K and V at once, then they're split and reshaped into 4 heads of
32 dimensions each.

```mermaid
flowchart LR
    X["x (B, T, 128)"] --> QKV["Linear 128 → 384"]
    QKV --> SPLIT["split into Q, K, V<br/>each (B, T, 128)"]
    SPLIT --> HEADS["reshape → (B, 4, T, 32)"]
    HEADS --> SCORE["Q @ Kᵀ / √32<br/>(B, 4, T, T)"]
    SCORE --> MASK["mask upper triangle<br/>→ -inf"]
    MASK --> SM["softmax"]
    SM --> DROP["dropout 0.1"]
    DROP --> AV["@ V → (B, 4, T, 32)"]
    AV --> MERGE["merge heads → (B, T, 128)"]
    MERGE --> PROJ["Linear 128 → 128 + dropout"]

    style MASK fill:#e0674a,stroke:#b34a30,color:#fff
    style SM fill:#3fa96a,stroke:#2a7d4d,color:#fff
```

### The causal mask

`torch.tril` builds a lower-triangular matrix of ones. Positions where it is 0 get filled with
`-inf` before the softmax, so a token can never attend to the future:

```
        key →   t0   t1   t2   t3
query
  t0            ✓    ✗    ✗    ✗
  t1            ✓    ✓    ✗    ✗
  t2            ✓    ✓    ✓    ✗
  t3            ✓    ✓    ✓    ✓
```

The mask is a registered buffer, so it moves with `.to(device)` but is not a learnable parameter.
It's sliced to `[:, :, :T, :T]` at runtime so shorter sequences (like during generation) work fine.

---

## Tensor shapes at a glance

With the defaults `B=32`, `T=64`, `n_embd=128`, `n_head=4`, `head_dim=32`, `vocab=40`:

| Stage | Shape |
|---|---|
| `idx` (input ids) | `(32, 64)` |
| after embeddings | `(32, 64, 128)` |
| `qkv` output | `(32, 64, 384)` |
| Q / K / V per head | `(32, 4, 64, 32)` |
| attention matrix | `(32, 4, 64, 64)` |
| attention output (merged) | `(32, 64, 128)` |
| MLP hidden | `(32, 64, 512)` |
| `logits` | `(32, 64, 40)` |

---

## Data pipeline

```mermaid
flowchart LR
    T["tiny.txt<br/>603 chars"] --> V["sorted(set(text))<br/>40 unique chars"]
    V --> S["stoi / itos<br/>char ↔ int"]
    S --> E["encode(text)<br/>→ LongTensor"]
    E --> SPL["90 / 10 split"]
    SPL --> TR["train_data<br/>542 tokens"]
    SPL --> VA["val_data<br/>61 tokens"]
    VA --> B
    TR --> B["get_batch()<br/>bs = min(64, len(d)-1)<br/>x = d[i : i+bs]<br/>y = d[i+1 : i+1+bs]"]
    B --> M["model(x, y)"]

    style B fill:#4f8ef7,stroke:#2c5aa0,color:#fff
```

`y` is `x` shifted one position left, so every position in the sequence supplies a training signal:
predicting token 1 from token 0, token 2 from tokens 0–1, and so on. That's `block_size` predictions
per sample, not one.

---

## Training loop

```mermaid
flowchart TD
    S["step 1 … 600"] --> GB["get_batch('train')"]
    GB --> FW["forward → loss"]
    FW --> ZG["opt.zero_grad(set_to_none=True)"]
    ZG --> BW["loss.backward()"]
    BW --> CL["clip_grad_norm_(1.0)"]
    CL --> ST["AdamW step<br/>lr 3e-4, wd 0.1"]
    ST --> LOG{"step % 100 == 0?"}
    LOG -->|yes| P["estimate_loss()<br/>eval() → 20 batches each<br/>of train + val → train()"]
    LOG -->|no| S
    P --> S

    style CL fill:#e0674a,stroke:#b34a30,color:#fff
```

Gradient clipping at norm 1.0 keeps a single bad batch from blowing up the weights — cheap insurance
that costs one line.

---

## Generation

```mermaid
flowchart LR
    C["context (1, 1)<br/>starts as zeros"] --> F["forward on last 64 tokens"]
    F --> L["take logits[:, -1, :]"]
    L --> TMP["÷ temperature"]
    TMP --> TK["top-k filter<br/>(k=20 → rest set to -inf)"]
    TK --> SM["softmax → probs"]
    SM --> MN["torch.multinomial<br/>sample 1 token"]
    MN --> CAT["append to context"]
    CAT --> F

    style MN fill:#3fa96a,stroke:#2a7d4d,color:#fff
```

Three knobs control the output:

- **`temperature`** — divides the logits. Below 1.0 sharpens the distribution (safer, more
  repetitive); above 1.0 flattens it (more chaotic).
- **`top_k`** — keeps only the k most likely tokens and zeroes the tail, cutting off the long
  low-probability tail that produces garbage.
- **sampling vs argmax** — `multinomial` samples, so the output differs every run. Swap in
  `argmax` for deterministic (and very repetitive) output.

The `@torch.no_grad()` decorator means no autograd graph is built during generation.

---

## Hyperparameters

All defined at the top of `practice.py` as module-level globals — change them there and rerun.

| Name | Value | What it does |
|---|---|---|
| `block_size` | 64 | Context window: how many tokens the model can look back |
| `batch_size` | 32 | Sequences per training step |
| `n_embd` | 128 | Embedding / residual stream width |
| `n_head` | 4 | Attention heads (head_dim = 128/4 = 32) |
| `n_layer` | 4 | Stacked transformer blocks |
| `dropout` | 0.1 | Applied to attention weights and both projections |
| `lr` | 3e-4 | AdamW learning rate |
| `weight_decay` | 0.1 | AdamW weight decay |

---

## Bugs fixed

Three real defects were found and fixed while writing these docs:

**1. `get_batch("val")` crashed.** `val_data` holds 61 tokens but `block_size` is 64, so
`len(d) - block_size - 1` came out negative and `torch.randint` rejected it outright. Any validation
pass would have died on its first call. The window length is now clamped to what the split can
actually supply:

```python
bs = min(block_size, len(d) - 1)
ix = torch.randint(len(d) - bs, (batch_size,))
```

The model handles the shorter `T` transparently — `pos_embd` is indexed by `arange(T)` and the
causal mask is already sliced to `[:, :, :T, :T]`. This also fixed an off-by-one that made the
original unable to ever sample the final training window.

**2. Dropout was active during generation.** `model.generate(...)` was called while the model was
still in train mode, so all three `nn.Dropout` layers kept randomly zeroing 10% of the attention
weights and MLP activations *at sampling time* — silently degrading every sample. `@torch.no_grad()`
disables gradients, but it does **not** disable dropout; only `model.eval()` does. Added before
generation, with `estimate_loss` toggling `eval()`/`train()` around its own measurements.

**3. `top_k` larger than the vocabulary crashed.** `torch.topk(logits, top_k)` raises when `top_k`
exceeds `logits.size(-1)`. Harmless at the default `top_k=20` against a 40-character vocab, but any
larger value — or a smaller corpus — would break it. Now clamped with
`min(top_k, logits.size(-1))`.

Validation loss reporting was added alongside these, so the repaired `val` path is actually
exercised on every run rather than sitting untested.

## Remaining quirks

Deliberate simplifications, left in place — each one is a decent exercise:

1. **The val split is a single window.** With 61 val tokens and a 60-token window there is exactly
   one valid offset, so `estimate_loss` measures the same slice 20 times. The number is directionally
   honest (it climbs, hard) but it is not a real held-out estimate. More data fixes this.
2. **Config lives in globals.** The modules read `n_embd`, `n_head`, `dropout` and `block_size`
   straight from module scope instead of taking them as constructor arguments. Fine at this size,
   the first thing to change if you grow it.
3. **Attention is written out by hand** rather than using `F.scaled_dot_product_attention`. That's
   deliberate — the manual version is the whole point — but the fused kernel is much faster for real
   work.
4. **No LR schedule and no checkpointing.** Constant `3e-4` throughout, and the trained weights are
   thrown away when the process exits.
5. **The dataset is a toy.** 603 characters is far too little to learn anything general — hence the
   overfitting curve above. Drop in a larger `tiny.txt` (e.g. the full Tiny Shakespeare, ~1MB) and
   the same code produces markedly better samples.

---

## Files

| Path | What it is |
|---|---|
| `practice.py` | The entire model, training loop, eval and sampler |
| `tiny.txt` | Training corpus — 603 characters of Hamlet |
| `docs/architecture.md` | Deeper diagram walkthrough, module by module |
| `docs/diagrams/` | Standalone SVG of the full architecture |
| `docs/Machine Learning and Modern AI - Zero to Hero Focused Guide.pdf` | Reference guide this practice code was written against |

---

## Where to go next

- Swap `tiny.txt` for a larger corpus and raise `n_layer` / `n_embd` — the single highest-impact
  change, and the one that makes the val curve meaningful
- Replace the manual attention with `F.scaled_dot_product_attention` and compare speed
- Add a learning-rate warmup + cosine decay schedule
- Save and reload checkpoints with `torch.save(model.state_dict(), ...)`
- Move the globals into a `@dataclass` config object
- Try RoPE instead of learned positional embeddings

## License

MIT — see [LICENSE](LICENSE).
