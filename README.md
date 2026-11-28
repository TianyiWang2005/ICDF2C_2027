<div align="center">

# Hidden Quasi-Identifiers in Synthetic RAG Corpora

**Finding and generalising the quasi-identifiers that survive LLM-based synthetic rewriting**

**English** | [简体中文](README.zh-CN.md) · [Project page](https://tianyiwang2005.github.io/icdf2c_2027/)

![python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![data](https://img.shields.io/badge/data-TAB%20%C2%B7%20ECHR%20judgments-6f42c1)
![LLM](https://img.shields.io/badge/LLM-DeepSeek-1f6feb)
![status](https://img.shields.io/badge/status-research%20code-lightgrey)

</div>

---

SAGE (EMNLP 2025) protects a retrieval-augmented generation (RAG) corpus by rewriting every document into synthetic
text. We show that the rewritten corpus still leaks through **hidden quasi-identifiers (QIs)**: values such as
*"early 1950s"*, *"a state security court"*, *"lawyer"* that are harmless alone but **unique in combination**. We
measure this risk with corpus-level k-anonymity and remove it with an iterative, **risk-graph-guided
generalisation**.

<p align="center"><img src="results/final/figures/fig1_pair_risk.png" width="620" alt="Hidden-QI risk after each method"></p>

## Key results

1,266 ECHR judgments from the [TAB](https://github.com/NorskRegnesentral/text-anonymization-benchmark) corpus, k₀ = 5.

| | SAGE | Ours (order 2) | Ours (order 3) |
|---|---|---|---|
| Documents singled out by a QI pair | 97.3% | **0%** | **0%** |
| … by a QI triple | 97.3% | 63.3% | **0%** |
| … by 4 / 5 QI values | 95.4% / 92.3% | 72.9% / 63.0% | **8.8% / 16.3%** |
| Original QIs still recoverable | 3.07% | – | **0.69%** |
| Information loss of QIs | 0% | 58.8% | 70.7% |
| RAG QA score (original text: 79.5) | 49.2 | 44.6 | 44.6 |

- Generalising only rare single values leaves **94.8%** of documents at risk; the same number of generalisation steps
  assigned at random leaves **90.1%** — *which* values are generalised matters, not how many.
- SAGE's own "safe" verdict does not track risk: documents it marks safe keep more original QIs (3.5%) than those it
  gives up on (0.7%).

Full tables and figures: **[docs/results.md](docs/results.md)** · method: **[docs/method.md](docs/method.md)**.

## Method in one picture

```mermaid
flowchart LR
    A[SAGE corpus] --> B[QI extraction<br/>LLM + rule post-filter]
    B --> C[risk graph<br/>edges = QI combinations<br/>shared by &lt; k₀ documents]
    C --> D[greedy cover<br/>pick values]
    D --> E[raise one level on the<br/>generalisation ladder]
    E -->|unsafe left| C
    E -->|none left| F[generalised corpus]
```

## Quick start

```bash
pip install -r requirements.txt
git clone https://github.com/NorskRegnesentral/text-anonymization-benchmark.git ../tab
gunzip -k data/llm_cache/*.gz        # cached LLM outputs: reruns make no API calls
export DEEPSEEK_API_KEY=...          # only needed for calls not in the cache
QI_RUN=full bash run_all.sh          # development run (provides SAGE / original-text rows)
bash run_all.sh                      # final results -> results/final/
```

Only the core algorithm, on the TAB gold annotations (CPU, no API):

```bash
python run_experiments.py --tab_dir ../tab --out results/history/tab_gold_pilot --k0 2 5 10
```

## Repository

| | |
|---|---|
| `qi_gen/` | core algorithm (risk graph, greedy cover, generalisation ladders) |
| `pipeline/` | SAGE re-implementation, QI extraction, evaluation, figures |
| `data/` | SAGE rewrites, QI annotations, generalised corpora, risk graphs, evaluation questions, LLM cache |
| `results/final/` | final tables (`summary/`), figures (`figures/`), raw outputs (`raw/`) |
| `results/history/` | development runs |
| `docs/` | method, results, repository guide, project page |

Details: **[docs/repository.md](docs/repository.md)**.
