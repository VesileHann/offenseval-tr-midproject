#!/usr/bin/env bash
# Work outside the archive for all new training and inference.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
PY=${PYTHON:-"$root/.venv/bin/python"}
if [[ ! -x "$PY" ]]; then PY=$(command -v "${PYTHON:-python}"); fi
mode=${1:-cpu}
case "$mode" in
  verify)
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    for version in v2 v3; do
      suffix=""
      if [[ $version == v3 ]]; then suffix=_v3; fi
      "$PY" scripts/evaluate_test.py --scoring "$version" --out "$scratch/summary.json"
      cmp "$scratch/summary.json" "results/test_summary$suffix.json"
    done
    echo "Both frozen summaries verified"
    exit 0 ;;
  cpu|gpu|fresh|resume) ;;
  *) echo 'Usage: reproduce.sh [verify|cpu|fresh|gpu|resume] [run-directory]' >&2; exit 2 ;;
esac
if [[ $mode != cpu ]]; then
  : "${HF_TOKEN:?set HF_TOKEN for gated models}"
fi
work=${2:-"$root/runs/$(date -u +%Y%m%d-%H%M%S)"}
if [[ $mode == resume ]]; then
  [[ -f "$work/.offenseval-run" ]] || { echo 'Supply a previous isolated run directory' >&2; exit 2; }
else
  mkdir -p "$(dirname "$work")"
  mkdir "$work"
  touch "$work/.offenseval-run"
fi
cd "$work"
echo "Output directory: $PWD"
if [[ -f "$root/offenseval2020-turkish.zip" && ! -f offenseval2020-turkish.zip ]]; then
  cp "$root/offenseval2020-turkish.zip" .
fi
run_script() { local file=$1; shift; "$PY" "$root/scripts/$file" "$@"; }
# Resume at completed stages. Interrupted stages run again, with existing
# encoder runs reused by run_finetune.py.
stage() {
  local marker=".done-$1"
  shift
  if [[ $mode == resume && -f $marker ]]; then return 0; fi
  run_script "$@"
  touch "$marker"
}
stage baseline run_baseline.py --curve
stage test-baseline run_test_baseline.py
stage errors extract_errors.py
if [[ $mode != cpu ]]; then
  stage berturk run_finetune.py --model berturk --sizes 250 2000 6000 30000 --threshold fixed
  stage cv run_finetune.py --model berturk --sizes 750 --threshold cv
  stage xlmr run_finetune.py --model xlmr-base --sizes 750 --threshold fixed
  for model in qwen3-8b gemma-2-9b qwen3-14b gemma-4-12b gemma-4-26b-a4b; do
    batch=4
    if [[ $model == gemma-4-26b-a4b ]]; then batch=16; fi
    stage "$model-zero" run_llm.py --model "$model" --mode zeroshot --runs 1 --batch "$batch" --scoring v1
    stage "$model-format" contamination_check.py --models "$model" --limit 100 --batch "$batch"
    for version in v2 v3; do
      stage "$model-$version" run_llm.py --model "$model" --runs 3 --batch "$batch" --scoring "$version"
      stage "$model-$version-test" run_llm_test.py --model "$model" --runs 1 2 3 --batch "$batch" --scoring "$version"
    done
    if [[ $model == gemma-2-9b ]]; then
      stage english run_llm.py --model "$model" --runs 3 --batch "$batch" --scoring v2 --instruction-language en
    fi
  done
  run_script evaluate_test.py
  run_script evaluate_test.py --scoring v3
  run_script paper_analysis.py
fi
run_script collect_results.py
