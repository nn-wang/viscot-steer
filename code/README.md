<h1 align="center">viscot-steer</h1>
<p align="center"><strong>Disentangling and Transferring Visual Chain-of-Thought via Activation Steering</strong></p>
<p align="center">
  <a href="https://arxiv.org/abs/2611.11209"><img alt="Paper" src="https://img.shields.io/badge/arXiv-2611.11209-b31b1b"></a>
  <a href="https://nn-wang.github.io/viscot-steer/"><img alt="Project page" src="https://img.shields.io/badge/Project-Website-2366a8"></a>
  <a href="https://huggingface.co/datasets/craigwu/vstar_bench"><img alt="V* benchmark" src="https://img.shields.io/badge/Benchmark-V%2A-f5be45"></a>
</p>

Viscot-steer transfers visual chain-of-thought from **DeepEyes-7B** to **Qwen3-VL-4B-Instruct** through activation steering. It extracts separate grounding and reasoning directions and routes each direction to the relevant generation phase. This repository provides the reproduction commands for V* and the vector ablations.

| Source capability | Prompt contrast | DeepEyes layer | Qwen3-VL layer | Generation phase |
| --- | --- | ---: | ---: | --- |
| Grounding | Visual CoT vs. reasoning without zoom | 12 | 9 | Tool-call generation |
| Reasoning | Visual CoT vs. zoom or answer without reasoning | 22 | 20 | Prefill and reasoning |

Layer indices are zero-based. The default strength is `beta=0.5`. Extraction averages the paired activation differences at the final prompt token. Evaluation uses in-memory FFT/IFFT to align hidden dimensions and preserves the vector norm. The hook adds the aligned direction at the final prompt token or current decode token and rescales the updated activation to its original norm.

[Quickstart](#quickstart) · [Ablations](#ablations) · [Scoring and reference results](#scoring) · [Citation](#citation)

## Quickstart

Use Python 3.10+ and one CUDA GPU that supports BF16. The reproduction environment uses PyTorch 2.6.0, CUDA 12.4 and Transformers 4.57.6.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python prepare_data.py
export CUDA_VISIBLE_DEVICES=0
bash scripts/extract_vectors.sh
bash scripts/eval_base.sh
bash scripts/eval_steered.sh --vector-dir vectors
```

`prepare_data.py` downloads the V* category directories and reconstructs the extraction images from the upstream [DeepEyes training data](https://huggingface.co/datasets/ChenShawn/DeepEyes-Datasets-47k). The bundled [manifest](data/extraction/manifest.jsonl) contains the exact 1,000 extraction rows and image references: 475 V*-style training samples, 290 chart samples, and 235 ThinkLite Eureka samples. The source Parquet downloads total about 4.8 GB. The V* test set contains 191 examples, with the DeepEyes evaluation annotations placing the correct option first.

Pass `--model` for a local checkpoint, `--image-root` for an existing extraction directory containing `images/`, or `--vstar-root` for an existing V* dataset. To rebuild extraction images from local Parquets, run `python prepare_data.py --dataset extraction --parquet-root /path/to/parquets`. A custom `--limit` selects a smoke-test prefix. Use a separate `--vector-dir` for smoke extraction. To change layers, pass `--grounding-source-layer` and `--reasoning-source-layer` to extraction and evaluation. Evaluation also accepts `--grounding-target-layer` and `--reasoning-target-layer`.

## Ablations

Use the same model and test set for every condition:

```bash
bash scripts/eval_steered.sh --mode grounding --vector-dir vectors
bash scripts/eval_steered.sh --mode reasoning --vector-dir vectors
python extract_unified.py --layers 6 12 22 --vector-dir vectors
python eval_unified.py --schedule all-steps --vector-dir vectors --source-layer 6 --target-layer 17
python eval_unified.py --schedule non-answer --vector-dir vectors \
  --grounding-source-layer 12 --grounding-target-layer 9 \
  --reasoning-source-layer 22 --reasoning-target-layer 20
```

The unified extraction contrasts the full visual-CoT prompt with a direct-answer prompt. `all-steps` injects the unified vector at the selected layer during prefill and every decoding step. `non-answer` uses the unified contrast at the same source and target layers as the full method, matches each direction's norm to its capability-specific reference, and applies the same phase routing as the full method.

`bash scripts/reproduce.sh` runs extraction and all six evaluation variants sequentially. It accepts `SOURCE_MODEL`, `TARGET_MODEL`, `EXTRACTION_ROOT`, `VSTAR_ROOT`, `OUTPUT_ROOT`, and `PYTHON` environment overrides.

## Scoring

Each evaluation writes `config.json`, `predictions.jsonl` and rule-only `metrics.json` under `runs/`. Metrics include overall, attribute and spatial accuracy, tool-call rate, and mean IoU over first tool-call boxes with annotations.

The paper uses the DeepEyes rule followed by an LLM judge for responses the rule does not accept. Serve [Qwen2.5-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct) with an OpenAI-compatible server, then run:

```bash
# In a vLLM environment
vllm serve Qwen/Qwen2.5-32B-Instruct --max-model-len 8192 --enforce-eager

# In the viscot-steer environment
python -m viscot_steer.judge runs/{base,both,grounding,reasoning,unified-all-steps,unified-non-answer}
```

The fallback writes `metrics.judged.json` and caches judgments. For `scripts/reproduce.sh`, set `JUDGE_API_URL` and optionally `JUDGE_MODEL` to score at the end of the run. Set `JUDGE_CHECKPOINT` instead to start a local vLLM server on the same GPU after evaluation exits; `VLLM` can point to a separate vLLM environment.

| V* paper reference | Overall | Attributes | Spatial |
| --- | ---: | ---: | ---: |
| Base | 86.39 | 89.57 | 81.58 |
| Grounding only | 86.91 | 89.56 | 82.90 |
| Reasoning only | 92.15 | 95.65 | 86.84 |
| Unified, all steps | 88.48 | 90.44 | 85.53 |
| Unified, non-answer | 88.48 | 89.57 | 86.84 |
| **Viscot-steer** | **92.67** | **93.91** | **90.79** |

Percentages are rounded from reference prediction counts. Fresh runs can vary with the processor, GPU software stack, and judge deployment.

## Citation

```bibtex
@article{wang2026viscotsteer,
  title   = {Viscot-steer: Disentangling and Transferring Visual Chain-of-Thought via Activation Steering},
  author  = {Wang, Ningning and Zhu, Beier and Zhu, Xingyu and Yang, Kaiyun and Yang, Xun},
  journal = {arXiv preprint arXiv:2611.11209},
  year    = {2026}
}
```

The code is provided under [Apache 2.0](LICENSE). The prompts and V* scoring protocol follow [DeepEyes](https://github.com/Visual-Agent/DeepEyes). V* is maintained by the [V* authors](https://github.com/penghao-wu/vstar). Model checkpoints and dataset images are distributed by their upstream projects.
