#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DOMAIN="${DOMAIN:-Traveldest}"
CITY="${CITY:-cities}"

MODES="${MODES:-none gqr q2e q2d eqr_12}"
RETRIEVAL_KS="${RETRIEVAL_KS:-10 30}"
EVAL_KS="${EVAL_KS:-10 30 50 100}"
EVALUATORS="${EVALUATORS:-rprecision recall map ndcg}"

RETRIEVER_TYPE="${RETRIEVER_TYPE:-dense}"
QUERY_RETRIEVER_TYPE="${QUERY_RETRIEVER_TYPE:-dense}"
QUERY_LLM_PROVIDER="${QUERY_LLM_PROVIDER:-gpt}"
QUERY_LLM_MODEL="${QUERY_LLM_MODEL:-gpt-4o-2024-08-06}"
LLM_TAG="${QUERY_LLM_PROVIDER}_${QUERY_LLM_MODEL//\//_}"

EMB_TYPE="${EMB_TYPE:-st}"
EMB_NAME="${EMB_NAME:-all-MiniLM-L6-v2}"
ALPHA="${ALPHA:-0.6}"
AUTO_GENERATE_EMBEDDINGS="${AUTO_GENERATE_EMBEDDINGS:-true}"

data_root_folder="data/${DOMAIN}"
query_path="${data_root_folder}/queries.txt"
ground_truth_path="${data_root_folder}/ground_truth/gt_${CITY}.json"
corpus_dir="${data_root_folder}/corpus/${CITY}"
chunks_dir="${data_root_folder}/embeddings/${CITY}/chunks/section"
embedding_dir="${data_root_folder}/embeddings/${CITY}/section"

if [ ! -f "$query_path" ]; then
    echo "Query file not found: $query_path"
    exit 1
fi

if [ ! -f "$ground_truth_path" ]; then
    echo "Ground truth file not found: $ground_truth_path"
    exit 1
fi

if [ ! -d "$corpus_dir" ]; then
    echo "Corpus directory not found: $corpus_dir"
    exit 1
fi

need_generate=false
if [ ! -d "$chunks_dir" ]; then
    need_generate=true
fi

if [ "$RETRIEVER_TYPE" = "dense" ] || [ "$RETRIEVER_TYPE" = "hybrid" ]; then
    if [ ! -d "$embedding_dir" ]; then
        need_generate=true
    fi
fi

if [ "$AUTO_GENERATE_EMBEDDINGS" = "true" ] && [ "$need_generate" = "true" ]; then
    echo "Missing embeddings/chunks detected. Generating embeddings from corpus: $corpus_dir"
    "$PYTHON_BIN" -m src.Embedder.embedderRunner \
        --data_path "$corpus_dir" \
        --output_dir "${data_root_folder}/embeddings/${CITY}" \
        --emb_type "$EMB_TYPE" \
        --emb_name "$EMB_NAME"
fi

if [ ! -d "$chunks_dir" ]; then
    echo "Chunks directory not found: $chunks_dir"
    exit 1
fi

if [ "$RETRIEVER_TYPE" = "dense" ] || [ "$RETRIEVER_TYPE" = "hybrid" ]; then
    if [ ! -d "$embedding_dir" ]; then
        echo "Embedding directory not found: $embedding_dir"
        exit 1
    fi
fi

echo "============================================================"
echo "Experiment configuration"
echo "  retriever_type: ${RETRIEVER_TYPE}"
echo "  query_retriever_type: ${QUERY_RETRIEVER_TYPE}"
echo "  domain/city: ${DOMAIN}/${CITY}"
echo "  modes: ${MODES}"
echo "  query llm provider/model: ${QUERY_LLM_PROVIDER}/${QUERY_LLM_MODEL}"
echo "  auto_generate_embeddings: ${AUTO_GENERATE_EMBEDDINGS}"
echo "  retrieval top-k values: ${RETRIEVAL_KS}"
echo "  evaluation metrics: ${EVALUATORS}"
echo "  evaluation k values (k-based metrics): ${EVAL_KS}"
echo "Metric definitions used:"
for metric in $EVALUATORS; do
    case "$metric" in
        precision)
            echo "  - precision@k: Precision at k (fraction of top-k results that are relevant)."
            ;;
        rprecision)
            echo "  - rprecision: Precision at R, where R is number of ground-truth relevant items."
            ;;
        recall)
            echo "  - recall@k: Recall at k (fraction of relevant items retrieved in top-k)."
            ;;
        map)
            echo "  - map@k: Mean Average Precision at k."
            ;;
        ndcg)
            echo "  - ndcg@k: Normalized Discounted Cumulative Gain at k with binary relevance (1/0), log2 discount."
            ;;
        *)
            echo "  - ${metric}: custom/unknown metric in runner."
            ;;
    esac
done
echo "============================================================"

for mode in $MODES; do
    output_root_folder="output/${LLM_TAG}/${DOMAIN}/${RETRIEVER_TYPE}/${mode}/${CITY}"
    output_query_path="${output_root_folder}/processed_query_${mode}.pkl"

    echo "Processing queries: mode=${mode}, retriever_type=${QUERY_RETRIEVER_TYPE}"
    "$PYTHON_BIN" -m src.QueryProcessor.queryProcessorRunner \
        --input_path "$query_path" \
        --output_dir "$output_root_folder" \
        --retriever_type "$QUERY_RETRIEVER_TYPE" \
        --llm_provider "$QUERY_LLM_PROVIDER" \
        --llm_model "$QUERY_LLM_MODEL" \
        --mode "$mode"

    for retrieval_k in $RETRIEVAL_KS; do
        retriever_output_dir="${output_root_folder}_${retrieval_k}"

        cmd=(
            "$PYTHON_BIN" -m src.Retriever.retrieverRunner
            --query_path "$output_query_path"
            --chunks_dir "$chunks_dir"
            --retriever_type "$RETRIEVER_TYPE"
            --output_dir "$retriever_output_dir"
            --num_chunks "$retrieval_k"
        )

        if [ "$RETRIEVER_TYPE" = "dense" ] || [ "$RETRIEVER_TYPE" = "hybrid" ]; then
            cmd+=(--embedding_dir "$embedding_dir" --emb_type "$EMB_TYPE" --emb_name "$EMB_NAME")
        fi

        if [ "$RETRIEVER_TYPE" = "hybrid" ]; then
            cmd+=(--alpha "$ALPHA")
        fi

        echo "Running retrieval: type=${RETRIEVER_TYPE}, mode=${mode}, topk=${retrieval_k}"
        "${cmd[@]}"

        ranked_list_path="${retriever_output_dir}/ranked_list.json"
        results_dir="${retriever_output_dir}/results_${mode}"

        for eval_metric in $EVALUATORS; do
            if [ "$eval_metric" = "rprecision" ]; then
                echo "Evaluating: ${eval_metric}"
                "$PYTHON_BIN" -m src.Evaluator.evaluatorRunner \
                    -e "$eval_metric" \
                    -j "$ranked_list_path" \
                    -g "$ground_truth_path" \
                    -o "${results_dir}/${eval_metric}.json"
            else
                for eval_k in $EVAL_KS; do
                    echo "Evaluating: ${eval_metric}@${eval_k}"
                    "$PYTHON_BIN" -m src.Evaluator.evaluatorRunner \
                        -e "$eval_metric" \
                        -k "$eval_k" \
                        -j "$ranked_list_path" \
                        -g "$ground_truth_path" \
                        -o "${results_dir}/${eval_metric}_at${eval_k}.json"
                done
            fi
        done
    done
done

echo "Completed experiment: retriever_type=${RETRIEVER_TYPE}"