#!/usr/bin/env bash
# Reproduce the experiments.
#   bash run_all.sh                          final results            -> results/final/
#   QI_RUN=full bash run_all.sh              development run (no QI post-filter) -> results/history/full_unfiltered/
#   QI_RUN=feasibility254 bash run_all.sh    development run on 254 documents    -> results/history/feasibility_254/
#
# Needs: the TAB corpus at $TAB (default ../tab) and a DeepSeek API key in DEEPSEEK_API_KEY.
# Every LLM output is cached in data/llm_cache/; decompress it first (gunzip -k data/llm_cache/*.gz) and a rerun
# reproduces all numbers without new API calls.
set -euo pipefail
TAB=${TAB:-../tab}
export QI_RUN=${QI_RUN:-final}
ONLY_EVAL=("sage_k5" "suppress_k5" "ours_o2_k5" "ours_o3_k5")

case "$QI_RUN" in
  final|full) SPLITS="train dev test"; SUF=_full ;;
  feasibility254) SPLITS="dev test"; SUF= ;;
  *) echo "unknown QI_RUN=$QI_RUN"; exit 1 ;;
esac
OUT=$(python -c "from pipeline import paths; print(paths.RESULTS)")
CORPORA=$(python -c "from pipeline import paths; print(paths.CORPORA)")
GRAPHS=$(python -c "from pipeline import paths; print(paths.GRAPHS)")
QI=$(python -c "from pipeline import paths; print(paths.QI)")
mkdir -p "$OUT"

# 1. SAGE rewriting and QI extraction (QI tagger validated on TAB test)
python -m pipeline.sage --tab_dir "$TAB" --splits $SPLITS --out data/sage/sage_echr$SUF.jsonl
python -m pipeline.qi_extract validate --tab_dir "$TAB" --out data/qi/validation
python -m pipeline.qi_extract tag --tab_dir "$TAB" --inp data/sage/sage_echr$SUF.jsonl --out data/qi/sage_qi$SUF.jsonl
if [ "$QI_RUN" = "final" ]; then                     # rule-based post-filter (TAB guidelines)
  python -m pipeline.qi_filter stats
  python -m pipeline.qi_filter validate
  python -m pipeline.qi_filter apply --inp data/qi/sage_qi_full.jsonl --out "$QI"
fi

# 2. generalisation ladders, then all methods x k0
python -m pipeline.ladders --inp data/qi/sage_qi$SUF.jsonl --out data/generalisation/llm_ladders$SUF.json
python -m pipeline.run_main --inp "$QI" --ladders data/generalisation/llm_ladders$SUF.json \
  --out "$OUT" --corpora "$CORPORA" --graphs "$GRAPHS"
python -m pipeline.higher_order

# 3. evaluation
if [ "$QI_RUN" = "final" ]; then
  python -m pipeline.evaluate residual --only "ours_o3_k5" --out "$OUT/residual_o3.csv"
  python -m pipeline.evaluate utility --qa tab200 --only "ours_o3_k5" --out "$OUT/utility_tab200_o3.csv"
  python -m pipeline.evaluate utility --qa tab200 --only "ours_o2_k5" "suppress_k5" --out "$OUT/utility_tab200_o2_suppress.csv"
  # SAGE / original-text rows come from the development run (identical texts): run QI_RUN=full first
  python -m pipeline.summarize_final
  python -m pipeline.plot_doc_graph --method ours_o3 --k0 5
elif [ "$QI_RUN" = "full" ]; then
  python -m pipeline.evaluate residual --out "$OUT/residual.csv" \
    --only "sage_k5" "suppress_k5" "rarity_k5" "ours_o2_k5" "ours_o3_k(2|5|10)" "random_budget_o3_k5" "rg_degree_o3_k5"
  python -m pipeline.evaluate utility --qa tab200 --only "${ONLY_EVAL[@]}" --out "$OUT/utility_tab200.csv"
  python -m pipeline.robustness; python -m pipeline.analysis; python -m pipeline.utility_diagnostics
else
  python -m pipeline.evaluate residual --out "$OUT/residual.csv" --with_original \
    --only "sage_k5" "suppress_k5" "rarity_k(2|5|10)" "ours_o2_k(2|5|10)" "ours_o3_k(2|5|10)" "random_budget_o3_k(2|5|10)" "rg_degree_o3_k5"
  python -m pipeline.evaluate utility --out "$OUT/utility.csv" \
    --only "sage_k5" "suppress_k5" "rarity_k(2|5|10)" "ours_o2_k(2|5|10)" "ours_o3_k(2|5|10)" "random_budget_o3_k(2|5|10)" "rg_degree_o3_k5"
  python -m pipeline.robustness; python -m pipeline.analysis; python -m pipeline.figures
fi
python -m pipeline.export_prompts
