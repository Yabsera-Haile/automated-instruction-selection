# W7 — compute, LoRA size, software versions, base-model held-out perplexity (Appendix E / ARR checklist)

## (a) GPU-hours: 1,229 in total (507 logged + 722 estimated) on NVIDIA RTX A5000 24 GB, one GPU per job
Per-step table: `gpu_hours_by_step.csv` (step, model, kind, jobs, hours, basis, logged/estimated). Code: `python -m audit.paper.compute_budget`.

| block | GPU-h | how |
|---|---|---|
| training, all steps | 627 | 368 logged (training JSON logs, trainer logs, B3/B6/B6b `run_times.csv`); 259 estimated |
| evaluation, all steps | 602 | 140 logged (B3/B6/B6b); 462 estimated |
| Stage A scoring + GlotLID labelling | **not counted** | no timing logged anywhere; not estimated |

- **Logged:** Stage B R2/R3, Round 4 pilot / matrix / seed completion, cross-model Aya and Llama, B3, B6, B6b, plus the 7 + 1 + 9 + 4 Stage C cells whose trainer logs were collected. No failed jobs appear in any `run_times.csv`.
- **Estimated training (259 h):**
  - The Stage C Phase 1 / Phase 2 / necessity-arm / Part B cells without logs, the gate-ablation cells, Stage B R1 (Qwen2.5-7B) and one known unlogged rerun (the perplexity-high skill-absolute seed-1 reseed).
  - Method: optimizer steps (`ceil(n/64)·3`) times a fit to logged runs of the same model. Gemma-3-4B: −16 s + 42.9 s/step, from 34 logged runs. 7–8B: 54 s/step, from the 46 Llama/Aya runs.
- **Estimated evaluation (462 h):**
  - Measured twins from B3/B6/B6b: full Stage C language eval 2.86 h, held-out-ppl-only 0.33 h, skill eval (GSM8K / IFEval / MBPP) 0.77 h, Round 4 eval 1.64 h.
  - Stage B R1–R3, Part B (HumanEval / XSTest) and cross-model evals have no measured twin. They use proxies (a fraction or multiple of a twin) and are marked as proxies in the CSV; treat them as ±50%.
- **Not included:** debugging runs, interrupted jobs that were never logged, and local CPU work.

## (b) LoRA trainable parameters (printed by PEFT in every training log)
| model | trainable | total | share | LoRA modules |
|---|---|---|---|---|
| Gemma-3-4B (`google/gemma-3-4b-pt`) | 119,209,984 | 4,419,289,456 | 2.70% | 238 (language tower only; 0 vision) |
| Llama-3.1-8B | 167,772,160 | 8,198,033,408 | 2.05% | 224 |

Config (`audit/configs/stageb_train.yaml`): rank 64, alpha 32, dropout 0.05, on q/k/v/o/gate/up/down projections; bf16; 3 epochs; effective batch 64; LR 1e-4, cosine, 3% warm-up; max length 1,024. The counts match r·(d_in + d_out) per projection: Gemma 34 layers × 3,506,176; Llama 32 layers × 5,242,880.

## (c) Software versions
The training and evaluation environment (conda `mmft`) is on the server. One command prints everything:
```bash
conda activate mmft && python -c "import sys,importlib.metadata as M;v={d.metadata['Name'].lower().replace('-','_'):d.version for d in M.distributions()};print('python',sys.version.split()[0]);[print(p,v.get(p.replace('-','_'),'not installed')) for p in ['torch','transformers','peft','datasets','accelerate','lm_eval','sacrebleu','fasttext','fasttext-wheel','vllm','huggingface_hub']]" && python -c "import torch;print('cuda',torch.version.cuda,'|',torch.cuda.get_device_name(0))" && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
```
- **Training and evaluation environment** (server, conda `mmft`, printed 2026-12-04):

  | package | version |
|---|---|
  | python | 3.12.7 |
  | torch | 2.5.1+cu121 (CUDA 12.1) |
  | transformers | 4.57.6 |
  | peft | 0.19.1 |
  | datasets | 3.2.0 |
  | accelerate | 1.14.0 |
  | lm_eval | 0.4.12 |
  | sacrebleu | 2.6.0 |
  | fasttext-wheel | 0.9.2 |
  | huggingface_hub | 0.36.2 |
  | vllm | 0.23.0 (installed, not used) |

  Hardware: 3 × NVIDIA RTX A5000 (24 GB), driver 535.309.01; one GPU per job.
- **vLLM is installed but not used.** The judge scores with batched `transformers` generation (`run_quality.py`); vLLM appears only in upstream `minimal_multitask` eval scripts that the audit never calls.
- **Local CPU environment** (labelling, tables, bootstrap; not used for training): python 3.11.6, torch 2.5.1+cu121, transformers 4.47.0, datasets 3.2.0, sacrebleu 2.6.0, fasttext-wheel 0.9.2 (GlotLID v3), scipy 1.17.1, pandas 2.2.3, numpy 2.4.0.

## (d) Base-model held-out perplexity uses the chat template
`audit/stageb/heldout_ppl.py` scores every condition, including the untuned base, inside the same chat wrapping; only the sentence tokens are scored:
```python
# build_labels (lines 41-46)
prefix_text = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                      tokenize=False, add_generation_prompt=True)
prefix_ids = tok(prefix_text, add_special_tokens=False).input_ids
full_ids = tok(prefix_text + text, add_special_tokens=False).input_ids
# load_model_for_scoring (lines 100-102)
tok_src = adapter or base_model
tok = AutoTokenizer.from_pretrained(tok_src)
ensure_chat_template(tok, base_model)
```
`ensure_chat_template` (`audit/common.py`) gives a `-pt` tokenizer, which has no template, the family's official Gemma (or Llama-3) chat template. So the base's held-out perplexity is computed **with** the chat template, and is comparable across all conditions. The lm-eval tasks are different: Belebele and chrF++ score the base **raw** (`apply_ct = adapter is not None` in `run_round4_eval.eval_condition`). The template is also neutral in content: the prompt is a fixed empty string, and the template tokens are masked out of the NLL.
