# Empirical Analysis of EQR Across Retrieval Mechanisms and LLM Scales

This repository contains the code, data, and results for our TU Delft DSAIT4050 Information Retrieval project. We extend the [Elaborative Subtopic Query Reformulation (EQR)](https://arxiv.org/abs/2410.01598) framework by evaluating it across dense, sparse, and hybrid retrieval architectures and comparing GPT-4o against Qwen3-8B as reformulation backends.

**Paper**: *Empirical Analysis of EQR Across Retrieval Mechanisms and LLM Scales* — Group 13, TU Delft 2026

**Repository**: https://github.com/NawmiNujhat/IR-Group-13

---

## Research Questions

| RQ | Question |
|---|---|
| RQ1 | Does retrieval architecture moderate the effectiveness of query reformulation methods? |
| RQ2 | Does elaborative reformulation (EQR-12) provide stronger improvements than simpler variants? |
| RQ3 | Can Qwen3-8B replace GPT-4o as the reformulation backend without significant degradation? |

---

## Repository Structure

```
.
├── data/                        # Datasets (TravelDest, TripAdvisor_Hotel, Yelp_Restaurant)
├── src/
│   ├── Embedder/                # Sentence-transformer embedding
│   ├── Evaluator/               # MAP, NDCG, Recall, Precision evaluators
│   ├── LLM/                     # GPT-4o and Qwen3-8B reformulation backends
│   ├── QueryProcessor/          # QR method runners (none, gqr, q2e, q2d, eqr_12)
│   └── Retriever/               # Dense, sparse, and hybrid retrievers
├── scripts/
│   ├── run_experiment.sh        # Single experiment runner
│   ├── run_all_experiments.sh   # Runs dense + sparse + hybrid
│   ├── run_all_datasets.sh      # Runs all datasets
│   ├── experiment_dense.sh      # Dense-only shortcut
│   ├── experiment_sparse.sh     # Sparse-only shortcut
│   ├── experiment_hybrid.sh     # Hybrid-only shortcut
│   ├── rq1_grouped_bar.py       # Figure: grouped bar chart (RQ1)
│   ├── rq1_line_plot.py         # Figure: line plot with tables (RQ1)
│   └── rq2_heatmap.py           # Figure: heatmap (RQ2)
├── rq3_graph.py                 # Figure: GPT-4o vs Qwen3-8B bar chart (RQ3)
├── results_only/                # Metric JSON files only (lightweight, for sharing)
├── figures/                     # Generated figures
├── docker-compose.yml
├── Dockerfile
├── requirements.txt             # Linux/general dependencies
├── requirements_mac.txt         # macOS dependencies
└── config_template.py           # API key template
```

---
## Dataset and Ground Truth
We introduce the **TravelDest dataset**, curated specifically to support our study. It is located in `data/Traveldest/`, which contains:
- `queries.txt`: Query set used for query reformulation and retrieval.
- `ground_truth/gt_cities.json`: Ground-truth relevance labels for `cities`.
- `corpus/cities/`: Destination text corpus (one file per city).

## Setup

### 1. Configure API key
```bash
cp config_template.py config.py
# Edit config.py and set your OpenAI API key
```

### 2. Install dependencies

**Linux / general:**
```bash
pip install -r requirements.txt
docker compose run --rm eqr python -m src.Retriever.retrieverRunner \
  --retriever_type hybrid \
  --query_path output/Traveldest/hybrid/eqr_12/cities/processed_query_eqr_12.pkl \
  --chunks_dir data/Traveldest/embeddings/cities/chunks/section \
  --embedding_dir data/Traveldest/embeddings/cities/section \
  --emb_type st \
  --emb_name all-MiniLM-L6-v2 \
  --alpha 0.6 \
  --output_dir output/Traveldest/hybrid/eqr_12/cities_30 \
  --num_chunks 30
```

### Example: Run NDCG Evaluation in Docker
```bash
docker compose run --rm eqr python -m src.Evaluator.evaluatorRunner \
  -e ndcg -k 10 \
  -j output/Traveldest/hybrid/eqr_12/cities_30/ranked_list.json \
  -g data/Traveldest/ground_truth/gt_cities.json \
  -o output/Traveldest/hybrid/eqr_12/cities_30/results_eqr_12/ndcg_at10.json
```

**macOS:**
```bash
pip install -r requirements_mac.txt
```

### 3. Qwen3-8B setup (for open-source backend)

Qwen3-8B is served locally via [Ollama](https://ollama.com):
## Running the Project
Execute the main script using the command below. By default it runs the configured experiment pipeline and saves outputs in the `output` directory:
```bash
ollama pull qwen3:8b
ollama serve          # starts on localhost:11434
```

---

## Running Experiments

### Quick start — run all methods and retrievers
```bash
bash run.sh
```

### Run by retriever type
```bash
bash scripts/experiment_dense.sh
bash scripts/experiment_sparse.sh
bash scripts/experiment_hybrid.sh
```

### Key environment variables

| Variable | Default | Description |
|---|---|---|
| `DOMAIN` | `TripAdvisor_Hotel` | Dataset name |
| `CITY` | `chicago` | City/corpus split |
| `MODES` | `none q2e q2d eqr_5` | QR methods to run |
| `RETRIEVER_TYPE` | `dense` | `dense`, `sparse`, or `hybrid` |
| `QUERY_LLM_PROVIDER` | `gpt` | `gpt` or `qwen7b` |
| `QUERY_LLM_MODEL` | `gpt-4o-2024-08-06` | Model identifier |
| `RETRIEVAL_KS` | `10 30` | Top-k cutoffs for retrieval |
| `EVAL_KS` | `10 30 50 100` | Top-k cutoffs for evaluation |
| `EVALUATORS` | `rprecision recall map ndcg` | Metrics to compute |
| `ALPHA` | `0.6` | Hybrid fusion weight (dense contribution) |

### Example: TravelDest with Qwen3-8B, EQR-12, hybrid retrieval
```bash
DOMAIN=Traveldest \
CITY=cities \
MODES="none gqr q2e q2d eqr_12" \
RETRIEVER_TYPE=hybrid \
QUERY_LLM_PROVIDER=qwen7b \
QUERY_LLM_MODEL=qwen3:8b \
ALPHA=0.6 \
bash scripts/run_experiment.sh
```

### Example: TravelDest with GPT-4o, EQR-12, dense retrieval
```bash
DOMAIN=Traveldest \
CITY=cities \
MODES="eqr_12" \
RETRIEVER_TYPE=dense \
QUERY_LLM_PROVIDER=gpt \
QUERY_LLM_MODEL=gpt-4o-2024-08-06 \
bash scripts/run_experiment.sh
```

---

## Docker Setup

```bash
# Set API key (GPT-based runs only)
export OPENAI_API_KEY="your_key_here"

# Build image
docker compose build

# Start interactive shell
docker compose run --rm eqr

# Run a command directly
docker compose run --rm eqr python -m src.Retriever.retrieverRunner --help
DOMAIN=Traveldest CITY=cities MODES="none gqr q2e q2d eqr_12" RETRIEVAL_KS="10 30" bash scripts/experiment_hybrid.sh
```

Paper-aligned minimal run (EQR only, top-10/top-30, proposal metrics):

```bash
DOMAIN=Traveldest CITY=cities MODES="eqr_12" RETRIEVAL_KS="10 30" EVAL_KS="10 30" EVALUATORS="precision recall map ndcg" bash scripts/experiment_dense.sh
```

Qwen3-8B via Ollama inside Docker requires Ollama running on the host — the container connects to `http://host.docker.internal:11434` automatically.

---

## Generating Figures

Activate your virtual environment first, then:

```bash
# RQ1: Grouped bar chart (reformulation methods × retriever)
python scripts/rq1_grouped_bar.py

# RQ1: Line plot with value tables
python scripts/rq1_line_plot.py

# RQ2: Heatmap (EQR-12 vs simpler methods)
python scripts/rq2_heatmap.py

# RQ3: GPT-4o vs Qwen3-8B bar chart (requires both output folders)
python rq3_graph.py \
  --gpt-root output/qwen7b_qwen3:8b/Traveldest_output_live \
  --qwen-root output/qwen7b_qwen3:8b/Traveldest \
  --output figures/rq3_backend_comparison.png
```

Figures are saved to `figures/`.

---

## Results

Pre-computed metric results (MAP, NDCG, Recall at k=10 and k=30) are available in `results_only/`, mirroring the full `output/` directory structure but containing only the small JSON metric files (no ranked lists or embeddings).

Output path structure:
```
output/{llm_tag}/{domain}/{retriever}/{method}/cities_{k}/results_{method}/{metric}_at{k}.json
```

Example:
```
output/qwen7b_qwen3:8b/Traveldest/dense/eqr_12/cities_10/results_eqr_12/map_at10.json
```

---
Available environment variables:
- `PYTHON_BIN` (default: `python`)
- `DOMAIN` (default: `Traveldest` in Docker launcher scripts)
- `CITY` (default: `cities` in Docker launcher scripts)
- `MODES` (default: `none gqr q2e q2d eqr_12`)
- `QUERY_LLM_PROVIDER` (default: `gpt`, options: `gpt`, `qwen7b`)
- `QUERY_LLM_MODEL` (default: `gpt-4o-2024-08-06`)
- `RETRIEVAL_KS` (default: `10 30`)
- `EVAL_KS` (default: `10 30 50 100`)
- `EVALUATORS` (default: `precision rprecision recall map ndcg`)
- `EMB_TYPE` (default: `st`)
- `EMB_NAME` (default: `all-MiniLM-L6-v2`)
- `ALPHA` (hybrid only, default: `0.6`)

## Experiment Outputs
Large experiment artifacts are shared via external storage:

- Output folder (SharePoint):
  https://tud365-my.sharepoint.com/:f:/g/personal/emasujster_tudelft_nl/IgDWHoG-qPiiSLhZj9yS_EpGAa4-0IfyVnNnhBd5xit4W4U?e=bBtgMf

## Citation

If you use the original EQR framework or TravelDest dataset, please cite:

```bibtex
@inproceedings{wen2024elaborative,
  title     = {Elaborative Subtopic Query Reformulation for Broad and Indirect
               Queries in Travel Destination Recommendation},
  author    = {Wen, Qianfeng and Liu, Yifan and Zhang, Joshua and Saad, George
               and Korikov, Anton and Sambale, Yury and Sanner, Scott},
  booktitle = {Proceedings of the ROEGEN Workshop at RecSys 2024},
  year      = {2024},
  url       = {https://arxiv.org/abs/2410.01598}
}
```
