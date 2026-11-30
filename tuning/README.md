# QLoRA tuning of the generator (Qwen2.5-7B-Instruct)

Trains a LoRA adapter on the answer step (`tuning/export.py` writes the examples), merges it and serves
it from Ollama as `web-rag-llm-ft`. Everything large lives on the external SSD:

```bash
ROOT="/Volumes/ADATA SD700/web-rag-tuning"
```

1. The 4-bit base to train on (~4.3 GB; training on a frozen 4-bit base is what makes it QLoRA) and the
   full-precision one (~15 GB) to merge into:
   ```bash
   HF_HUB_CACHE="$ROOT/hf-cache" uv run hf download mlx-community/Qwen2.5-7B-Instruct-4bit --local-dir "$ROOT/base-4bit"
   HF_HUB_CACHE="$ROOT/hf-cache" uv run hf download Qwen/Qwen2.5-7B-Instruct --local-dir "$ROOT/base"
   ```
2. Split, grouped by source passage:
   ```bash
   uv run python -m tuning.split --tokenizer "$ROOT/base-4bit" --out "$ROOT/data"
   ```
3. Train with `tuning.train`, not `mlx_lm.lora` directly. Plain `mlx_lm.lora` locks 12.7 GB of 16 GB for
   the GPU, and on 2026-11-27 that hung macOS until the watchdog restarted the laptop. The wrapper takes
   the same arguments, locks at most 6 GB, computes the loss in 512-token pieces, and exits (code 3) when
   macOS has under 15% memory free. A step on a 3k-token row uses ~7 GB (MLX peak) and left 16% free.

   Before a run, quit everything except one terminal: Ollama (`brew services stop ollama`), Docker, the
   dashboard, VS Code and browsers. `sysctl kern.memorystatus_level` should say 80 or more. Keep the laptop
   on power with the lid open, and don't use it heavily while it trains.

   Smoke run (about 15 minutes; it should print 20 loss lines and save `adapters-smoke/adapters.safetensors`):
   ```bash
   caffeinate -i uv run python -m tuning.train -c tuning/lora.yaml --model "$ROOT/base-4bit" --data "$ROOT/data" --adapter-path "$ROOT/adapters-smoke" --iters 20 --steps-per-eval 1000
   ```
   Full run (settings in `tuning/lora.yaml`; ~14 hours on an M1 at ~13 ms per token; an adapter is saved every 50 steps):
   ```bash
   caffeinate -i uv run python -m tuning.train -c tuning/lora.yaml --model "$ROOT/base-4bit" --data "$ROOT/data" --adapter-path "$ROOT/adapters" 2>&1 | tee "$ROOT/train.log"
   ```
   If it stops on the memory guard, resume from the last checkpoint with
   `--resume-adapter-file "$ROOT/adapters/NNNNNNN_adapters.safetensors" --iters <remaining>`.
   To use an earlier checkpoint (validation loss rose later), copy `NNNNNNN_adapters.safetensors` over `adapters.safetensors`.
   **Or on a CUDA GPU** (Colab, or a Windows PC with an NVIDIA card): `tuning/colab_sft.py` runs the same
   settings with TRL and PEFT on every layer, takes rows up to 4096 tokens (split with `--max-tokens 4096`)
   and saves a PEFT adapter, not an MLX one. A 7B 4-bit base needs ~8.5 GB of GPU memory. On a Colab T4
   (fp16) it takes ~4 hours. `tuning/data-4k` is that split, committed so a training machine needs only a
   clone. Windows steps, start to finish: [WINDOWS.md](WINDOWS.md). The result is either `run\adapter` or,
   with 32 GB of RAM, `fused-q4_k_m.gguf`, which goes to `$ROOT/fused-q4_k_m.gguf`, then step 6.
4. Merge the adapter two ways, to compare them. Both outputs are unquantized (~15 GB each), as the GGUF converter needs:
   - `fused`: into the full-precision base, so the final quantization starts from clean weights;
   - `fused4`: into the 4-bit base it was trained on, so the weights are rounded to 4 bits twice.
   ```bash
   uv run mlx_lm.fuse --model "$ROOT/base" --adapter-path "$ROOT/adapters" --save-path "$ROOT/fused"
   uv run mlx_lm.fuse --model "$ROOT/base-4bit" --adapter-path "$ROOT/adapters" --save-path "$ROOT/fused4" --de-quantize
   ```
5. GGUF, then the same 4-bit level as today's model (`Q4_K_M`), for each merge:
   ```bash
   brew install llama.cpp
   git clone --depth 1 https://github.com/ggml-org/llama.cpp "$ROOT/llama.cpp"
   for m in fused fused4; do
     uv run python "$ROOT/llama.cpp/convert_hf_to_gguf.py" "$ROOT/$m" --outtype bf16 --outfile "$ROOT/$m-bf16.gguf"
     llama-quantize "$ROOT/$m-bf16.gguf" "$ROOT/$m-q4_k_m.gguf" Q4_K_M
   done
   ```
6. Register it in Ollama (copies ~4.7 GB to the internal disk; `FROM` is `fused-q4_k_m.gguf` in the repo root). The
   GGUF brings the HF Jinja chat template, which Ollama doesn't render, so `tuning/Modelfile` pins the base model's:
   ```bash
   ollama create web-rag-llm-ft -f tuning/Modelfile
   diff <(ollama show web-rag-llm --template) <(ollama show web-rag-llm-ft --template) && echo same
   ```
   For a `fused4` merge, the same with `FROM` changed, as `web-rag-llm-ft4`.
7. Compare: judged `run_eval` on `golden.jsonl` and `golden_et.jsonl` with `--model reason=web-rag-llm-ft` (the tuned
   model writes only the answers; with `LLM_MODEL` it would also run the policy check and the search queries it wasn't trained on), against the current `web-rag-llm` runs in the dashboard's Compare models page.

## Result of adapter v1 (2026-11-28): not the default

Trained with `colab_sft.py` on 1,312 rows (r 16, alpha 32, all linear layers of all 28 blocks: 40.4M trainable
parameters). Judged with `--model reason=web-rag-llm-ft` against the base, so retrieval is identical:

| | English | Estonian |
|---|---|---|
| Factual correctness | 0.57 → 0.61 | 0.42–0.46 → 0.50 |
| Off-corpus questions answered | 0.04 → 0 | 0.17 → 0.11 |
| Faithfulness | 0.80–0.81 → 0.77 | 0.82–0.85 → 0.75 |
| Answers with a `[n]` marker | 0.90 → 0.79 | 0.96 → 0.86 |

Results files: base `2026-11-28T15-11-59Z` / `2026-11-29T02-22-19Z` (EN), `2026-11-28T15-26-14Z` / `2026-11-29T04-21-24Z` (ET);
tuned `2026-11-28T18-07-39Z` (EN), `2026-11-29T01-36-59Z` (ET). Tuning every node (`LLM_MODEL`) also hurt retrieval
through the decomposer (EN hit@6 0.88 → 0.81), hence the answer-only swap.

Reading the answers showed:
- About half the large faithfulness drops are the judge: a correct refusal scores 0, identical claims score differently.
- **Estonian negations inverted**: "Looduslik vee tuleb kohe juua" (drink natural water right away) and "anna
  kannatanule juua" where the passage says "Ära anna" (do not give). 5 of 5 repeats at temperature 0; base 0 of 5.
  Whether the adapter or the Q4_K_M quantization causes it is untested (needs the unquantized merge).
- A habitual closing "the passages do not cover …" sentence, sometimes false: `writer.py`'s `_STRICT` asks for it, and
  most English training answers end with one.

So `web-rag-llm` stays `LLM_MODEL`; `web-rag-llm-ft` is only selectable through `LLM_EXTRA_MODELS`. Before the next
adapter: an eval check for answers that contradict a "do not" / "Ära …" in their passages, refusals scored apart
from faithfulness, and the closing sentence dropped from `_STRICT` and the data.
