## Project Plan: Speculative Decoding from Scratch

---

### Phase 0: Foundations & Environment Setup (3–5 days)

Before writing any speculative decoding code, you want a clean baseline to measure against.

**Goals:**
- Get vanilla autoregressive inference running in pure PyTorch (no HuggingFace `generate()` — write the token loop yourself)
- Build your benchmarking harness now, not later

**Concrete tasks:**
1. Pick your model pair. A good starting combo for an M3:
   - Draft: `TinyLlama-1.1B` or `Llama-3.2-1B`
   - Target: `Llama-3.2-3B`
   - Same tokenizer, same vocabulary — this is a hard requirement for vanilla speculative decoding
2. Write a `generate()` loop from scratch:
```python
def generate(model, input_ids, max_new_tokens, temperature):
    past_kv = None
    for _ in range(max_new_tokens):
        logits, past_kv = model(input_ids, past_kv)
        next_token = sample(logits[:, -1, :], temperature)
        input_ids = torch.cat([input_ids, next_token], dim=-1)
    return input_ids
```
3. Build your benchmark harness around this baseline. Measure:
   - Wall-clock tokens/sec
   - Time-to-first-token
   - Memory usage

The reason you do this first: every speculative decoding speedup claim is meaningless without a clean baseline from the same codebase. HuggingFace's `generate()` has a lot of overhead that inflates your apparent speedup if you compare against it naively.

---

### Phase 1: Vanilla Speculative Decoding (1–2 weeks)

This is the DeepMind/Google Brain paper (Leviathan et al. 2023, Chen et al. 2023). Implement the pure form before touching EAGLE.

**The rejection sampling algorithm:**

```python
def speculative_step(draft_model, target_model, input_ids, K, temperature):
    # Step 1: Draft model generates K candidate tokens autoregressively
    draft_tokens, draft_probs = draft_model.generate_k(input_ids, K)
    # draft_probs shape: [K, vocab_size] — probability of each token at each position

    # Step 2: Target model scores the full sequence in one forward pass
    target_probs = target_model.score(input_ids, draft_tokens)
    # target_probs shape: [K+1, vocab_size] — +1 for the bonus token

    # Step 3: Rejection sampling
    accepted = []
    for i in range(K):
        q = draft_probs[i, draft_tokens[i]]   # draft probability of this token
        p = target_probs[i, draft_tokens[i]]  # target probability of this token
        acceptance_prob = min(1.0, p / q)
        if random() < acceptance_prob:
            accepted.append(draft_tokens[i])
        else:
            # Resample from corrected distribution and stop
            corrected = relu(target_probs[i] - draft_probs[i])
            corrected /= corrected.sum()
            token = sample(corrected, temperature)
            accepted.append(token)
            return input_ids, accepted  # early exit on rejection

    # Step 4: If all K accepted, take bonus token from target
    bonus_token = sample(target_probs[K], temperature)
    accepted.append(bonus_token)
    return input_ids, accepted
```

**Key implementation details to get right:**

- **KV cache truncation on rejection**: When a draft token is rejected at position $i$, you need to truncate the target model's KV cache back to position $i$ before continuing. If you don't implement this, you'll get correctness bugs on the next iteration.
- **Temperature handling**: The acceptance ratio `min(1, p/q)` assumes greedy/temperature=1 sampling. For temperature $\tau \neq 1$, you apply temperature to both distributions before computing the ratio.
- **Numerical stability**: `p/q` can blow up if `q` is near zero. Clamp or handle this explicitly — in practice you mask out tokens where the draft assigns near-zero probability.

**What to measure after Phase 1:**
- Acceptance rate $\alpha$ per token position (does it drop as you go deeper in the draft window?)
- Speedup vs. $K$ — plot wall-clock speedup as you sweep $K \in \{1, 2, 4, 6, 8\}$
- Acceptance rate vs. task type: try on code completion, prose, and structured JSON — you'll likely see very different $\alpha$ values

---

### Phase 2: Benchmarking Suite (3–5 days, overlaps with Phase 1)

Build this in parallel as you go. You want it solid before Phase 3 since EAGLE's value is entirely empirical.

**Tasks suite** — use a fixed, reproducible set:

| Task | Dataset | Metric |
|---|---|---|
| Code completion | HumanEval (first 50 prompts) | tokens/sec, acceptance rate |
| Open-ended prose | WritingPrompts subset | tokens/sec, acceptance rate |
| Structured output | JSON schema completion (hand-curated) | tokens/sec, acceptance rate |
| Summarization | CNN/DailyMail (first 50) | tokens/sec, acceptance rate |

**Instrumentation to add inside your generate loop:**
```python
@dataclass
class SpecDecodeStats:
    total_draft_tokens: int = 0
    total_accepted_tokens: int = 0
    total_target_calls: int = 0
    wall_clock_seconds: float = 0.0

    @property
    def acceptance_rate(self):
        return self.total_accepted_tokens / self.total_draft_tokens

    @property
    def tokens_per_target_call(self):
        return (self.total_accepted_tokens + self.total_target_calls) / self.total_target_calls

    @property
    def tokens_per_second(self):
        return self.total_accepted_tokens / self.wall_clock_seconds
```

This gives you the full picture: theoretical efficiency (tokens per target call) vs. actual wall-clock efficiency (tokens/sec), which can diverge due to memory bandwidth.

---

### Phase 3: EAGLE-Style Draft Model (2–3 weeks)

Now that you have vanilla working, EAGLE is the natural next step — and given that you've read both EAGLE and EAGLE-3, you have the right background.

The key insight of EAGLE vs. vanilla: instead of a fully independent small model as the draft, EAGLE uses a **single transformer layer that operates on the target model's feature space**, taking the target model's second-to-last hidden states as input. This means:

- The draft model doesn't need to relearn language from scratch — it's already working with rich features
- The draft model is tiny (one layer + a shared embedding)
- Acceptance rates are dramatically higher because the draft is conditioned on the target's own representations

**Conceptual architecture:**
```
Target model forward pass → hidden states h_t
                                     ↓
               EAGLE draft head (1 transformer layer)
                                     ↓
               Draft token proposals t̂_{t+1}, ..., t̂_{t+K}
                                     ↓
               Target model verifies in one pass
```

**Implementation steps:**

1. **Instrument the target model** to expose intermediate hidden states (the layer just before the LM head). In HuggingFace models this is usually `model.model.layers[-1]` output before the final norm.

2. **Build the EAGLE draft head**: one transformer decoder layer + a projection to vocabulary. Input is `(h_t, embedding(t̂_t))` — the concatenation of the target hidden state and the embedding of the previous token.

3. **Training the draft head**: EAGLE's draft head is *trained*, not just initialized randomly. You need a dataset of `(hidden_state, next_token)` pairs from the target model. Practically:
   - Run the target model on a text corpus (ShareGPT works well, or any instruction dataset)
   - Save `(h_t, t_{t+1})` pairs
   - Train the draft head to predict `t_{t+1}` from `h_t` with cross-entropy loss
   - This is cheap — one layer trains fast even on an M3

4. **EAGLE-3 specific**: If you want to go further, EAGLE-3's key addition is training with a **consistency loss** — the draft head is also trained to be consistent with multi-step rollouts, not just one-step prediction. This raises acceptance rates significantly at $K > 3$.

**Practical training setup for M3:**
```
corpus: ShareGPT 10K examples (small enough to process locally)
target model: Llama-3.2-3B in bf16
hidden state extraction: batch size 4, gradient checkpointing off (you're just extracting, not training)
draft head training: AdamW, lr=1e-4, 3 epochs, ~30 min on M3
```

---

### Phase 4: Self-Speculative Decoding (1 week, optional)

This is the most elegant variant and requires no separate draft model at all. The idea: use the first $L' < L$ layers of the target model as the draft. You run a partial forward pass (say, first 16 of 28 layers), get a draft token from an early exit head, then run the full model to verify.

This is worth implementing because:
- No separate model to maintain or train
- Surprisingly competitive acceptance rates because the early layers already encode most of the prediction signal
- Interesting ablation: at which layer does accuracy saturate? That's a finding in itself.

The catch: your KV cache management gets more complex because the "draft" and "verify" stages share the same model, so you need to handle the partial-vs-full forward pass carefully without recomputing the first $L'$ layers twice.

---

### Project Structure

```
speculative-decoding/
├── models/
│   ├── base_inference.py       # your handwritten generate() loop
│   └── kv_cache.py             # KV cache with truncation support
├── speculative/
│   ├── vanilla.py              # Phase 1: rejection sampling
│   ├── eagle_head.py           # Phase 3: EAGLE draft head
│   ├── eagle_train.py          # Phase 3: training loop
│   └── self_spec.py            # Phase 4: early exit variant
├── benchmark/
│   ├── tasks.py                # HumanEval, WritingPrompts, etc.
│   ├── metrics.py              # SpecDecodeStats and reporters
│   └── run_benchmark.py        # sweep over K, methods, tasks
├── notebooks/
│   └── analysis.ipynb          # acceptance rate plots, speedup curves
└── README.md                   # your benchmark results table
```

---

### Suggested Milestones

| Week | Goal |
|---|---|
| 1 | Baseline inference working, benchmark harness in place |
| 2 | Vanilla spec decoding working, first acceptance rate numbers |
| 3 | EAGLE hidden state extraction + dataset generation |
| 4 | EAGLE draft head trained and integrated |
| 5 | Full benchmark run across all tasks and methods |
| 6 | Write-up, README, and ablation analysis |