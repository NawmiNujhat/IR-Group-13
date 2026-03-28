# Elaborative Subtopic Query Reformulation for Broad and Indirect Queries in Travel Destination Recommendation

This repository provides the code and data accompanying our paper titled **"Elaborative Subtopic Query Reformulation for Broad and Indirect Queries in Travel Destination Recommendation"**.

## News
Our paper has been accepted to **The 1st Workshop on Risks, Opportunities, and Evaluation of Generative Models in Recommender Systems (ROEGEN@RecSys 2024)**. You can read the paper on [arXiv](https://arxiv.org/abs/2410.01598).

## Dataset and Ground Truth
We introduce the **TravelDest dataset**, curated specifically to support our study. It is located in the `data/` directory, which contains:
- **`data/ground_truth`**: A JSON file with the ground truth answers for each query listed in `data/general_queries.txt`.
- **`data/wikivoyage_data_clean`**: Cleaned metadata files sourced from Wikivoyage for reference and further analysis.

## Setup
To get started, follow these steps:
1. **Configure API Key**: Copy the template configuration file and insert your OpenAI API key:
    ```bash
    cp config_template.py config.py
    # Open `config.py` and replace "YOUR_API_KEY" with your actual API key.
    ```
2. **Environment Setup**: Install the required Python packages:
    ```bash
    pip install -r requirements.txt
    ```

## Docker Setup (Recommended)
If you want a reproducible environment without local dependency issues, use Docker.

1. **Set your OpenAI key in the shell (optional, only needed for GPT-based query reformulation):**
  ```bash
  export OPENAI_API_KEY="your_key_here"
  ```
  On Windows PowerShell:
  ```powershell
  $env:OPENAI_API_KEY="your_key_here"
  ```

2. **Build the image:**
  ```bash
  docker compose build
  ```

3. **Start an interactive container shell:**
  ```bash
  docker compose run --rm eqr
  ```

4. **Run project commands inside the container (examples):**
  ```bash
  python -m src.Retriever.retrieverRunner --help
  python -m src.Evaluator.evaluatorRunner --help
  ```

### Example: Run Hybrid Retrieval in Docker
```bash
docker compose run --rm eqr python -m src.Retriever.retrieverRunner \
  --retriever_type hybrid \
  --query_path output/TripAdvisor_Hotel/q2e/chicago/processed_query_q2e.pkl \
  --chunks_dir data/TripAdvisor_Hotel/embeddings/chicago/chunks/section \
  --embedding_dir data/TripAdvisor_Hotel/embeddings/chicago/section \
  --emb_type st \
  --emb_name all-MiniLM-L6-v2 \
  --alpha 0.6 \
  --output_dir output/TripAdvisor_Hotel/hybrid/q2e/chicago_30 \
  --num_chunks 30
```

### Example: Run NDCG Evaluation in Docker
```bash
docker compose run --rm eqr python -m src.Evaluator.evaluatorRunner \
  -e ndcg -k 10 \
  -j output/TripAdvisor_Hotel/hybrid/q2e/chicago_30/ranked_list.json \
  -g data/TripAdvisor_Hotel/ground_truth/gt_chicago.json \
  -o output/TripAdvisor_Hotel/hybrid/q2e/chicago_30/results_q2e/ndcg_at10.json
```

Notes:
- The repository is mounted into the container, so outputs remain on your host machine.
- `docker compose run --rm eqr ...` is the easiest pattern for one-off commands.

This README is the source of truth for Docker usage in this project.

## Running the Project
Execute the main script using the command below. The script processes `data/general_queries.txt` and saves the results in the `output` directory:
```bash
bash run.sh
```

### Separate Experiment Scripts
You can now run each retrieval family separately:

```bash
bash scripts/experiment_dense.sh
bash scripts/experiment_sparse.sh
bash scripts/experiment_hybrid.sh
```

### Run All Experiments Together
To execute dense + sparse + hybrid in one shot:

```bash
bash scripts/run_all_experiments.sh
```

When a script starts, it prints the metric setup used for that run (including the NDCG variant).
Current NDCG is `ndcg@k` with binary relevance (relevant = 1, non-relevant = 0) and `log2` discount.

`run.sh` now calls `scripts/run_all_experiments.sh`, so `bash run.sh` remains the default all-in-one entrypoint.

### Optional Configuration via Environment Variables
Override defaults without editing scripts:

```bash
DOMAIN=TripAdvisor_Hotel CITY=chicago MODES="none q2e q2d eqr_5" RETRIEVAL_KS="10 30" bash scripts/experiment_hybrid.sh
```

You can also select the query-reformulation LLM backend:

### How You Use It Now
GPT run:

```bash
QUERY_LLM_PROVIDER=gpt QUERY_LLM_MODEL=gpt-4o-2024-08-06 bash scripts/experiment_dense.sh
```

Qwen selection path (will currently stop with explicit placeholder message until teammate implements):

```bash
QUERY_LLM_PROVIDER=qwen7b QUERY_LLM_MODEL=qwen-7b bash scripts/experiment_dense.sh
```

`qwen7b` is selectable in the pipeline, but its class is currently a placeholder for team implementation.

Available environment variables:
- `PYTHON_BIN` (default: `python`)
- `DOMAIN` (default: `TripAdvisor_Hotel`)
- `CITY` (default: `chicago`)
- `MODES` (default: `none q2e q2d eqr_5`)
- `QUERY_LLM_PROVIDER` (default: `gpt`, options: `gpt`, `qwen7b`)
- `QUERY_LLM_MODEL` (default: `gpt-4o-2024-08-06`)
- `RETRIEVAL_KS` (default: `10 30`)
- `EVAL_KS` (default: `10 30 50 100`)
- `EVALUATORS` (default: `rprecision recall map ndcg`)
- `EMB_TYPE` (default: `st`)
- `EMB_NAME` (default: `all-MiniLM-L6-v2`)
- `ALPHA` (hybrid only, default: `0.6`)

## Citation
```
@article{wen2024elaborative,
  title={Elaborative Subtopic Query Reformulation for Broad and Indirect Queries in Travel Destination Recommendation},
  author={Wen, Qianfeng and Liu, Yifan and Zhang, Joshua and Saad, George and Korikov, Anton and Sambale, Yury and Sanner, Scott},
  journal={arXiv preprint arXiv:2410.01598},
  year={2024}
}
```
