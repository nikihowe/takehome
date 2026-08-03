# Working notes

## Environment
- Use `./.venv/bin/python` (Python 3.12.2). Do not use system/conda python.
- Installed: torch 2.13.0, transformers 5.14.1, datasets 5.0.1, numpy 2.5.1,
  scikit-learn, pandas, matplotlib, seaborn, scipy, einops, jupyter, pytest.
  Exact pins in `requirements-lock.txt`.
- Install more with `uv pip install <pkg>` (fast); plain `pip` works once activated.
- Machine: Apple M3 Max, 16 cores, 128 GB. MPS is available and ~1.7x faster than
  CPU on small models — use `--device mps` unless CPU-reproducible numbers are required.
- HF cache is global at `~/.cache/huggingface`; many models are already downloaded.

## Style
- Direct and concise. Lead with the answer, then the reasoning.
- Show real output over describing it. Don't claim something works without running it.
- Flag uncertainty explicitly rather than hedging everything.
- Don't over-engineer: this is timed exploratory work, not production.

## Method
- Run the trivial baseline before optimizing anything.
- Seeds + error bars before believing any gap.
- Say when a result is null or a hypothesis died — don't quietly tune until it looks good.

## Gotchas
- `transformers` is v5, most online examples are v4: `evaluation_strategy`→`eval_strategy`,
  `no_cuda`→`use_cpu`, `Trainer(tokenizer=)`→`Trainer(processing_class=)`.

<!-- TOMORROW: append task-specific facts here once the brief is known -->
