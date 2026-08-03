# Takehome — clean start

Empty by design. Environment is ready; no code to untangle.

## Environment

    cd ~/takehome
    source .venv/bin/activate        # standard venv, works as you expect
    python whatever.py

    # or without activating:
    ./.venv/bin/python whatever.py

Installing more (uv is ~10x faster than pip, but plain `pip install` works once activated):

    uv pip install <package>

Python 3.12.2 · torch 2.13.0 · transformers 5.14.1 · datasets 5.0.1 · numpy 2.5.1
· scikit-learn 1.9.0 · pandas · matplotlib · seaborn · scipy · einops · jupyter · pytest

Exact pins in `requirements-lock.txt`. To rebuild from scratch:

    uv venv --python 3.12 .venv && VIRTUAL_ENV=.venv uv pip sync requirements-lock.txt

## Hardware

Apple M3 Max, 16 cores, 128 GB. `torch` uses 12 threads by default.
**MPS is available and ~1.7x faster than CPU** even on small models. If the brief says
"CPU only" it most likely means "no CUDA required" — but if it demands reproducible
CPU numbers, stay on CPU (MPS has minor numerical differences).

## Gotchas that cost real time

**1. transformers is v5. Most examples online are v4.** Renames that bite:

| v4 | v5 |
|---|---|
| `evaluation_strategy=` | `eval_strategy=` |
| `no_cuda=True` | `use_cpu=True` |
| `Trainer(tokenizer=...)` | `Trainer(processing_class=...)` |

If the takehome ships its own `requirements.txt` pinning v4, build a **separate** venv
rather than mutating this one.

**2. Left padding silently corrupts activations.** Only matters if you extract hidden
states (`output_hidden_states=True`) with `padding_side="left"`. HF defaults
`position_ids` to `arange(padded_len)`, so pad tokens shift every real token's index —
and the shift depends on the longest sequence in the batch, so the *same input gives
different vectors depending on its batchmates*. The attention mask does **not** fix
this: it hides the pads' content, not their count. Pass positions explicitly:

    pos = attention_mask.cumsum(-1) - 1
    pos = pos.masked_fill(attention_mask == 0, 0)
    model(**enc, position_ids=pos, output_hidden_states=True)

`model.generate()` handles this internally; a raw `model(**enc)` does not. So it appears
exactly when you switch from *using* a model to *probing* one. Applies to RoPE models
(Llama/Qwen/Mistral) too.

**Sanity check for any extraction pipeline:** run one input alone, then batched with a
longer one. The outputs must be identical. Three lines, catches a whole class of silent bugs.

**3. HF cache is global** (`~/.cache/huggingface`, 72 GB). `gpt2` and friends are already
downloaded — `from_pretrained` loads in ~1.5s offline.

## Working habits that paid off

- Group-disjoint splits, not random. Hold out whole *entities*, not rows.
- **Baseline before optimizing.** Ask what a trivial method gets. A probe that doesn't
  beat output logprobs found nothing — worth knowing at hour 1, not hour 4.
- Controls with *exact* predictions ("must be 0.500") catch leaks; "should be lower" doesn't.
- Watch n vs d. Train accuracy of 1.000 means memorization, not success.
- 3+ seeds and error bars before believing any gap.

## Practice work

Everything from the dry run is in `~/practice_takehome/` — a from-scratch char-LM
training pipeline (`lm_training/`) and an activation-probing pipeline (`probing/`),
both with their own READMEs. Copy from there if useful; `smoke_test.py` there verifies
the whole stack end to end.
