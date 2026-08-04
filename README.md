# dummyML — a toy GPT in ~130 lines

A minimal, dependency-light character-level GPT written from scratch in PyTorch. No `nn.Transformer`,
no HuggingFace, no tokenizer library — just embeddings, causal self-attention, an MLP, and a training
loop you can read top to bottom in one sitting.

It trains on a 603-character snippet of Hamlet's soliloquy (`tiny.txt`) and generates text. It will
**not** produce good Shakespeare — the point is that every line of the architecture is visible and
hackable.

```
practice.py    132 lines
parameters     806,656 (~0.81M)
vocab          40 characters
training data  603 characters
```

---

## Quick start

```bash
pip install torch
python practice.py
```

An actual run (numbers and text will vary — the model is randomly initialised and sampling is
stochastic):

```
step 100: loss 2.9123
step 200: loss 2.1886
step 300: loss 1.8144
step 400: loss 1.4116
step 500: loss 0.9818
step 600: loss 0.6252

garmmoutly The we we d. To deandie,
Or sleep; and atond ncom—anco and ble, thea t t she't t tiep theshereat thof ms d matind
Whe h matly, chen o p toto ssuf toiend thendrede thand sure;
The athat o a
```

Training runs 600 steps on CPU in about half a minute. Loss dropping to 0.63 on 603 characters is
memorisation, not generalisation — you can see it in the output: real words like `sleep`, `The` and
`that` bleed through from the source text, glued together by nonsense.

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
    TR --> B["get_batch()<br/>x = d[i : i+64]<br/>y = d[i+1 : i+65]"]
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
    LOG -->|yes| P["print loss"]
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

## Known quirks

This is a learning repo, and a few rough edges are worth knowing about — some are good exercises to
fix yourself:

1. **`get_batch("val")` will crash.** `val_data` is only 61 tokens but `block_size` is 64, so
   `len(d) - block_size - 1` is negative and `torch.randint` rejects it. The training loop never
   calls it, so the script runs fine — but add a validation pass and you'll hit it. Fix: use more
   data, or shrink `block_size`.
2. **No validation loss is tracked.** You can't tell whether the model is learning or memorising 603
   characters. (It's memorising.)
3. **Config lives in globals.** The modules read `n_embd`, `n_head`, `dropout` and `block_size`
   straight from module scope instead of taking them as constructor arguments. Fine at this size,
   the first thing to change if you grow it.
4. **Attention is written out by hand** rather than using
   `F.scaled_dot_product_attention`. That's deliberate — the manual version is the whole point — but
   the fused kernel is much faster for real work.
5. **The dataset is a toy.** 603 characters is far too little to learn anything general. Drop in a
   larger `tiny.txt` (e.g. the full Tiny Shakespeare, ~1MB) and the same code will produce
   noticeably better samples.

---

## Files

| Path | What it is |
|---|---|
| `practice.py` | The entire model, training loop and sampler |
| `tiny.txt` | Training corpus — 603 characters of Hamlet |
| `docs/architecture.md` | Deeper diagram walkthrough, module by module |
| `docs/diagrams/` | Standalone SVG of the full architecture |

---

## Where to go next

- Swap `tiny.txt` for a larger corpus and raise `n_layer` / `n_embd`
- Add a validation loop with `@torch.no_grad()` and an averaged loss estimate
- Replace the manual attention with `F.scaled_dot_product_attention` and compare speed
- Add a learning-rate warmup + cosine decay schedule
- Move the globals into a `@dataclass` config object
- Try RoPE instead of learned positional embeddings

## License

MIT — see [LICENSE](LICENSE).
