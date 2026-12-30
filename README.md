<h1 align="center">🔎 MultiSearch: Dynamic Search Tool Orchestration for Intelligent Agents</h1>

<div align="center">

<!-- [![Paper](https://img.shields.io/badge/Paper-arXiv-b5212f.svg?logo=arxiv)](https://arxiv.org/abs/2504.21776)
[![Paper](https://img.shields.io/badge/Paper-Hugging%20Face-yellow?logo=huggingface)](https://huggingface.co/papers/2504.21776) -->
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=white)](#installation)
[![License](https://img.shields.io/badge/LICENSE-MIT-green.svg)](https://opensource.org/licenses/MIT)

</div>

<p align="center">
🤗 <a href="https://huggingface.co/datasets/Captain-cats/MultiSearch-Bench" target="_blank">MultiSearch-Bench</a> |
🤗 <a href="https://huggingface.co/Captain-cats/Qwen3-4B" target="_blank">MultiSearch-R-4B</a> |
🤗 <a href="https://huggingface.co/Captain-cats/Qwen3-8B" target="_blank">MultiSearch-R-8B</a> |
🤗 <a href="https://huggingface.co/Captain-cats/Qwen3-14B" target="_blank">MultiSearch-R-14B</a>
</p>

> **Search is not only about what to ask, but also where to look.**<br>
> MultiSearch studies how agents select, query, and coordinate specialized search sources as their information needs evolve.

This repository accompanies **MultiSearch: Dynamic Search Tool Orchestration for Intelligent Agents**. It provides **MultiSearch-Bench**, a source-aware search benchmark, and **MultiSearch-R**, an iterative search framework trained with multi-granularity RL.

<a id="benchmark"></a>
## 🧩 MultiSearch-Bench

MultiSearch-Bench evaluates fine-grained selection among 319 search sources with overlapping functionality and diverse content coverage.

<p align="center">
  <a href="figures/benchmark_workflow.png"><img src="figures/benchmark_workflow.png" alt="Benchmark construction: source repository curation, single-source intra-domain tree exploration, multi-source inter-domain scenario synthesis, and task/reference generation." width="100%"></a>
</p>
<p align="center"><em>Two construction paths produce 800 single-source and 200 multi-source tasks.</em></p>

- **Source Repository Curation:** 30 categories and 77 subcategories, with source names, domains, descriptions, and root URLs.
- **Single Source Intra-domain Tree Exploration:** it collects related evidence within a source, including single webpage and multi webpages.
- **Multi Source Inter-domain Scenario Synthesis** it combines evidence from several sources, with each webpage originating from a different domain.
- **Task & Reference Generation:** final-answer quality, tool selection, query formulation, and resource usage.

The detailed structure of **MultiSearch-Bench** is as follows:

| Split | Single | Multi | Total |
| :--- | :---: | :---: | :---: |
| Train | 640 | 160 | 800 |
| Validation | 80 | 20 | 100 |
| Test | 80 | 20 | 100 |
| **Total** | **800** | **200** | **1,000** |

<a id="framework"></a>
## ✨ The MultiSearch-R Framework

<p align="center">
  <a href="figures/framework.png"><img src="figures/framework.png" alt="MultiSearch-R pipeline: requirement analysis, tool retrieval, decision making, and iterative information synthesis." width="100%"></a>
</p>
<p align="center"><em>Reason about the information need, select the source, gather evidence, and iterate.</em></p>

Many search tools have similar content coverage. MultiSearch-R separates describing the information need from choosing and executing a concrete search action:

1. **Requirement Analysis:** planning to generate abstract tool descriptions.
2. **Tool Retrieval:** mapping these descriptions to concrete candidates.
3. **Decision Making:** performing tool selection and query formulation simultaneously.
4. **Information Synthesis:** executing searches and summarizing retrieved content for reasoning and final answer generation.

### 💫 Multi-granularity reinforcement learning

GRPO training uses three types of multi-granularity signals and corresponding stage-specific examples, mixed in equal proportions:

| Stage | Training signal |
| :--- | :--- |
| Planning | F1 score between retrieved sources and reference sources. |
| Execution | Selected-source F1 and evidence-target semantic similarity. |
| Response | Average normalized accuracy, completeness, and relevance. |

<a id="results"></a>
## 📊 Main Results

The manuscript reports the **Final Answer Average Score**, ranging from 0 to 1 and integrates accuracy, completeness, and relevance. Higher scores indicate better performance.

| Method | Qwen3-4B | Qwen3-8B | Qwen3-14B |
| :--- | :---: | :---: | :---: |
| Single Search | 0.4363 | 0.4407 | 0.4410 |
| Multi Search Full | 0.3543 | 0.3243 | 0.3197 |
| Multi Search Filter | 0.3820 | 0.3790 | 0.3830 |
| Search-o1-Qwen3 | 0.4373 | 0.3990 | 0.4577 |
| WebThinker-Qwen3 | — | 0.3627 | 0.3760 |
| MultiSearch-R Base | 0.4397 | 0.5567 | 0.5160 |
| **MultiSearch-R** | **0.5543** | **0.5677** | **0.5300** |

MultiSearch-R improves over its Base counterpart at all three scales. The experiments also highlight a **“High Recall, Low Quality”** phenomenon: stronger reference-tool matching does not necessarily translate into better final answers. Source selection needs to be evaluated together with evidence acquisition and synthesis.

<a id="installation"></a>
## 🔧 Installation

### 1. Create an environment

Download the repository snapshot and run these commands from its root:

```bash
conda create -n multisearch python=3.10 -y
conda activate multisearch
```

The inspected research environment uses **Python 3.10.16**, **PyTorch 2.7.1 with CUDA 12.6**, **Transformers 4.55.4**, and **vLLM 0.10.0**.

### 2. Install inference and evaluation dependencies

For a Linux/NVIDIA setup using the CUDA 12.6 PyTorch wheel:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
    --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip check
```

Choose a PyTorch build compatible with your driver and hardware.

### 3. Add training dependencies

Skip this step if you only need inference or evaluation:

```bash
python -m pip install -r requirements-train.txt
```

Install a FlashAttention build matching your Python/PyTorch/CUDA stack. The inspected version is **flash-attn 2.8.3**. Source builds require a compatible CUDA toolkit and compiler. With those prerequisites in place:

```bash
python -m pip install packaging ninja
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -m pip check
```

The training requirements honor bundled verl's `numpy<2` constraint and pin a compatible OpenCV release. Use a fresh environment and validate it before a long training run.

<a id="quick-start"></a>
## 🚀 Quick Start

### Explore the benchmark without API calls

From the repository root:

```python
import json
from pathlib import Path

data_dir = Path("SearchAPI/data")
sources = json.loads((data_dir / "search_api.json").read_text(encoding="utf-8"))
test_set = json.loads((data_dir / "test_data.json").read_text(encoding="utf-8"))

print(f"Search sources: {len(sources)}")  # 319
print(f"Test tasks: {len(test_set)}")     # 100
print(test_set[0]["task"])
print(test_set[0]["reference_apis"])
```

### Configure models and services

Before inference:

1. Configure Serper and Jina credentials in [SearchAPI/config.yaml](SearchAPI/config.yaml).
2. Configure the required LLM clients and endpoints in [SearchAPI/utils.py](SearchAPI/utils.py).
3. Provide BGE-M3, the chosen backbone/checkpoint, and the URL-cache path.
4. Set a new `logging.results_dir` to keep new runs separate from released outputs.

Local backbone inference is not fully offline. Search, webpage reading, summarization, and judging use external services. Keep credentials out of commits and shared logs.

### Run inference

After configuration, choose one entry point:

```bash
cd SearchAPI

# API-backed backbone configured in config.yaml and utils.py
python evaluation.py

# Local base backbone; Qwen3-4B and Qwen3-14B are also supported
python evaluation_local.py --model Qwen3-8B --max-new-tokens 2048

# Local RL checkpoint; choose the scale in config.yaml
python evaluation_rl.py
```

### Score outputs

From `SearchAPI/`, after configuring the scorer's model and cache paths:

```bash
python score.py
```

The scorer reports tool selection, query quality, final-answer quality, and resource usage.

<a id="training"></a>
## 🧠 GRPO Training

After installing the training stack, update model paths, GPU count, tensor parallelism, and batch sizes in the chosen `GRPO/config-*.yaml`. Supply `SERPER_API_KEY` and `JINA_API_KEY` in the process environment and configure the LLM clients in [GRPO/utils.py](GRPO/utils.py).

For the 8B configuration, start from the repository root:

```bash
cd GRPO
export PYTHONPATH="$PWD/verl:${PYTHONPATH:-}"
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

python -m verl.trainer.main_ppo \
    --config-path "$PWD" \
    --config-name config-8b
```

Use `config-4b` or `config-14b` for the other scales after adapting resources. The `run-*.sh` files are launcher templates and require credential configuration.

## 📁 Repository Structure

```text
.
├── README.md
├── LICENSE                      # Original project code: MIT
├── requirements.txt             # Search, inference, and evaluation
├── requirements-train.txt       # Optional GPU-training dependencies
├── figures/
│   ├── framework.png
│   └── benchmark_workflow.png
├── SearchAPI/
│   ├── data/                    # Source catalog, task collections, and splits
│   ├── prompts/                 # Construction and orchestration prompts
│   ├── results/                 # Recorded model outputs
│   ├── config.yaml              # Services, paths, and search limits
│   ├── evaluation.py            # API-backed inference
│   ├── evaluation_local.py      # Local base-model inference
│   ├── evaluation_rl.py         # Local RL-checkpoint inference
│   └── score.py                 # Evaluation metrics
└── GRPO/
    ├── data/                    # Training and validation examples
    ├── prompts/                 # Stage-specific prompts
    ├── prepare_data.py
    ├── reward_function.py
    ├── insite_search.py
    ├── config-{4b,8b,14b}.yaml
    ├── run-{4b,8b,14b}.sh
    └── verl/                    # Bundled training framework: Apache-2.0
```

## 📄 License

This project is released under the [MIT License](LICENSE). Model weights retain their model-card licenses. MultiSearch-R checkpoints use **Apache-2.0**. Bundled third-party code, including [verl](https://github.com/verl-project/verl), retains its original license and notices.
