#!/usr/bin/env bash
# Run the experiment from cleaned posts through evaluation.
#
#   bin/run.sh
#   bin/run.sh clean latex2eng
#
# Steps, in order:
#   clean       src.preprocessing.clean
#   latex2eng   PyDetex, then Gemma, on answers and topics
#   latex2sem   gloss from the formulas, then gloss with the surrounding post
#   finetune    all-mpnet-base-v2 on the 2020 and 2021 answers
#   encode      dense indexes of the original posts
#   index       the six lexical inverted indexes
#   evaluate    TF-IDF, BM25, and both dense retrievers on the 2022 topics
#
# finetune and encode are here because evaluate.py loads both dense indexes.
# src/retrieval/grid-search.py is not called. BM25 uses k1=1.2 and b=0.75
# for every representation.
#
# The script activates the cos487-final conda environment when conda is
# available. Gemma and fine-tuning need a GPU. A full run skips fine-tuning
# when models/finetuned_model already exists; bin/run.sh finetune trains again.
# Lexical and dense indexes are left in place when their files already exist.

set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

if command -v conda >/dev/null 2>&1; then
  set +u
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate cos487-final
  set -u
fi

explicit=0
if [[ $# -eq 0 ]]; then
  steps=(clean latex2eng latex2sem finetune encode index evaluate)
else
  explicit=1
  steps=("$@")
fi

clean() {
  python -m src.preprocessing.clean
}

latex2eng() {
  python -m src.preprocessing.latex2eng --detex
  python -m src.preprocessing.latex2eng --llm
}

latex2sem() {
  python -m src.preprocessing.latex2sem
  python -m src.preprocessing.latex2sem --context
}

finetune() {
  if [[ "$explicit" -eq 0 && -d "$root/models/finetuned_model" ]]; then
    echo "skip  finetune (models/finetuned_model exists)"
    return
  fi
  python -m src.baseline.finetune
}

encode() {
  python -m src.baseline.index
}

index() {
  python -m src.retrieval.index
}

evaluate() {
  python -m src.retrieval.evaluate
}

for step in "${steps[@]}"; do
  case "$step" in
    clean|latex2eng|latex2sem|finetune|encode|index|evaluate)
      echo "== $step"
      "$step"
      ;;
    *)
      echo "Unknown step: $step" >&2
      echo "Steps: clean latex2eng latex2sem finetune encode index evaluate" >&2
      exit 1
      ;;
  esac
done
