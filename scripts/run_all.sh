#!/usr/bin/env bash
# Runs every configuration in the report. Safe to re-run: finished questions are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
JUDGE=${JUDGE:-claude-cli:opus}
W=${WORKERS:-8}
python3 -m legal_eval retrieval > /dev/null
run() { python3 -m legal_eval run --judge "$JUDGE" --workers "$W" "$@" > /dev/null; }
run --model claude-cli:haiku  --retriever none
run --model claude-cli:haiku  --retriever bm25
run --model claude-cli:haiku  --retriever dense
run --model claude-cli:haiku  --retriever hybrid
run --model claude-cli:haiku  --retriever hybrid-bi --translate-query
run --model claude-cli:sonnet --retriever none
run --model claude-cli:sonnet --retriever hybrid-bi --translate-query
python3 -m legal_eval report
