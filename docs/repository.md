# Repository guide

**English** | [简体中文](repository.zh-CN.md)

```
.
├── README.md / README.zh-CN.md   overview, key results, quick start
├── run_all.sh                     reproduce every experiment
├── requirements.txt
│
├── qi_gen/                        core algorithm (CPU only)
├── pipeline/                      full pipeline: SAGE, QI extraction, evaluation, figures (uses an LLM)
├── run_experiments.py, run_extra.py   pilot directly on the TAB gold annotations
├── prompts/                       every LLM prompt, verbatim
│
├── data/                          generated datasets and intermediate data (large files gzipped)
├── results/
│   ├── final/                     ★ final results (cite these)
│   └── history/                   development runs, kept for traceability
│
└── docs/
    ├── index.html, assets/        project web page (English / 中文)
    ├── method(.zh-CN).md          method
    ├── results(.zh-CN).md         final results
    ├── repository(.zh-CN).md      this guide
    └── dev-notes/                 development log (Chinese)
```

## Code

### `qi_gen/` — the method

| File | Contents |
|---|---|
| `core.py` | value canonicalisation, rule-based generalisation ladders, risk graph, greedy cover, iterative generalisation loop, privacy metrics, text rendering |
| `io.py` | loaders for TAB annotations and the common JSONL format (text + QI spans) |

### `pipeline/` — end-to-end experiments

| File | Step | LLM calls |
|---|---|---|
| `sage.py` | 0 · SAGE rewriting (re-implementation for ECHR) | yes |
| `qi_extract.py` | 1 · QI extraction; validation against TAB gold | yes |
| `qi_filter.py` | 1 · rule-based post-filter; evidence from TAB gold; validation | no |
| `ladders.py` | 4 · LLM generalisation ladders (once per value, cached) | yes |
| `run_main.py` | 2–4 · all methods × k₀ on the SAGE corpus: main table, generalised corpora, risk graphs | no |
| `evaluate.py` | residual original QIs; RAG utility; free BM25 retrieval proxy | yes / no |
| `higher_order.py` | risk of 4- and 5-value combinations | no |
| `summarize_final.py` | final summary tables and figures | no |
| `plot_doc_graph.py` | before/after risk graph of one document | no |
| `robustness.py`, `analysis.py`, `utility_diagnostics.py`, `figures.py` | subgroup, descriptive and diagnostic analyses of development runs | no |
| `llm.py` | DeepSeek client with an on-disk cache | — |
| `paths.py` | paths of each run (`QI_RUN`) | — |
| `prompts.py`, `export_prompts.py` | prompt definitions, exported to `prompts/` | — |

## Runs

| `QI_RUN` | Documents | QI extraction | Results |
|---|---|---|---|
| `final` (default) | 1,266 | tagger + post-filter | `results/final/` |
| `full` | 1,266 | tagger only | `results/history/full_unfiltered/` |
| `feasibility254` | 254 (TAB dev + test) | tagger only | `results/history/feasibility_254/` |

## Results

### `results/final/` — final results

| Path | Contents |
|---|---|
| `summary/main_table.csv` | combination risk and information loss for every method and k₀ |
| `summary/higher_order_risk.csv` | risk of 2–5-value combinations |
| `summary/residual.csv` | residual original QIs |
| `summary/utility.csv` | RAG QA score, retrieval hit rate, paired-bootstrap CI vs SAGE |
| `summary/qi_extraction.json` | QI tagger and post-filter validation, few-shot ablation, evidence for the filter |
| `summary/sage_facts.json` | SAGE statistics; safe vs not-safe documents |
| `figures/` | figures used in the paper, README and web page |
| `raw/` | raw outputs: `results.csv`, round logs, per-question answers, LLM judgements, logs; `raw/qi_filter/` |

### `results/history/` — development runs

| Directory | Contents |
|---|---|
| `full_unfiltered/` | 1,266 documents without the post-filter (the run that revealed the over-extraction) |
| `feasibility_254/`, `feasibility_254_sensitivity/` | first feasibility study on 254 documents; sensitivity to treating common values as safe |
| `tab_gold_pilot/` | the method applied directly to the TAB gold annotations |
| `archive_*` | superseded versions of the above |

## Data (`data/`)

Large files are stored gzip-compressed; run `gunzip -k <file>.gz` before use.

| Path | Contents |
|---|---|
| `sage/sage_echr_full.jsonl.gz` | **SAGE rewrites** of 1,266 documents: original, rewrite, attributes, every review round, safe flag |
| `qi/sage_qi_full_filtered.jsonl.gz` | QIs on the SAGE text after the post-filter (final) |
| `qi/validation*/` | QI tagger validation on TAB test (2-shot = final; `_shots{0,4,8}` = ablation) |
| `generalisation/llm_ladders_full.json` | LLM-built generalisation ladders |
| `corpora_full_filtered/` | **generalised corpora**, one file per method and k₀ (`<method>_k<k₀>`) |
| `graphs_full_filtered/` | **risk graphs** per document (`risk_graphs_k{2,5,10}`) and QI co-occurrence graphs |
| `utility/tab200/` | evaluation questions: 200 cases × 5, with reference answers and evidence spans |
| `human_eval/` | human agreement study kit (annotation sheet, texts, κ script) |
| `llm_cache/` | every LLM call (input, output, model, tokens); reruns hit the cache and make no API calls |
| other `corpora*`, `graphs*`, `qi/sage_qi*.jsonl.gz`, `sage/sage_echr.jsonl.gz` | inputs/outputs of the development runs |

### Naming of corpus versions

`<method>_k<k₀>`, e.g. `ours_o3_k5`.

| Name | Method |
|---|---|
| `sage` | SAGE output, no generalisation |
| `suppress` | all QIs replaced by type placeholders |
| `rarity` | single-value rarity only |
| `random_budget_o2`, `random_budget_o3` | same number of steps as ours, assigned at random |
| `rg_random_o2`, `rg_betweenness_o2`, `rg_degree_o2/o3`, `rg_cost_o2/o3`, `rg_lookahead_o2` | risk graph with other node-selection rules (ablations) |
| **`ours_o2`, `ours_o3`** | **our method**, order 2 / order 3 |
