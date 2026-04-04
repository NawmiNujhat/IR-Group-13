param(
    [string]$OpenAIApiKey = $env:OPENAI_API_KEY,
    [string]$Modes = $(if ($env:MODES) { $env:MODES } else { "none gqr q2e q2d eqr_12" }),
  [string]$RetrievalKs = $(if ($env:RETRIEVAL_KS) { $env:RETRIEVAL_KS } else { "10 30" }),
  [string]$EvalKs = $(if ($env:EVAL_KS) { $env:EVAL_KS } else { "10 30 50 100" }),
  [string]$Evaluators = $(if ($env:EVALUATORS) { $env:EVALUATORS } else { "precision rprecision recall map ndcg" })
)

if (-not $OpenAIApiKey) {
    Write-Error "OPENAI_API_KEY is not set. Pass -OpenAIApiKey or set `$env:OPENAI_API_KEY first."
    exit 1
}

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$env:OPENAI_API_KEY = $OpenAIApiKey

$cmd = @'
bash scripts/experiment_sparse.sh
'@

docker compose run --rm `
  -e OPENAI_API_KEY `
  -e DOMAIN=Traveldest `
  -e CITY=cities `
    -e MODES="$Modes" `
  -e QUERY_LLM_PROVIDER=gpt `
  -e QUERY_LLM_MODEL=gpt-4o-2024-08-06 `
  -e AUTO_GENERATE_EMBEDDINGS=true `
    -e RETRIEVAL_KS="$RetrievalKs" `
  -e EVAL_KS="$EvalKs" `
  -e EVALUATORS="$Evaluators" `
  eqr bash -lc $cmd
