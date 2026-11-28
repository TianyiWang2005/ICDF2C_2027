# Method

**English** | [简体中文](method.zh-CN.md)

## Problem

SAGE (Zeng et al., EMNLP 2025) protects a retrieval-augmented generation (RAG) corpus by rewriting every document
into synthetic text with an LLM; a privacy agent reviews each rewrite until it judges it safe. SAGE measures leakage
only as verbatim extraction.

A rewritten document can still contain **hidden quasi-identifiers (QIs)**: values such as *"early 1950s"*,
*"a state security court"*, *"lawyer"*. Each is harmless on its own, but **their combination is unique in the
corpus** and singles the document out.

**Threat model.** The attacker holds the whole synthetic corpus and combines the explicit QIs inside it.
Linking back to external sources (e.g. the public judgment database) and query-based attacks are out of scope.

**Risk definition (k-anonymity).** A QI value, or a combination of values, is *unsafe* when fewer than k₀
documents of the corpus contain it. A document is *at risk* if it has any unsafe combination of the checked size.

## Pipeline

```mermaid
flowchart TD
    A[("TAB corpus<br/>ECHR judgments")] --> S0
    subgraph S0["0 · SAGE rewriting (the system we audit)"]
        B["attribute extraction → generation"] --> C["privacy agent ⇄ rewriter<br/>(≤ 5 rounds, until THISISSAFE)"]
    end
    C --> D[("synthetic corpus")]
    D --> E
    subgraph S1["1 · QI extraction"]
        E["2-shot LLM tagger<br/>(TAB annotation guidelines)"] --> F["rule-based post-filter<br/>drop generic institutions,<br/>procedures, official roles"]
    end
    F --> G
    subgraph LOOP["2–4 · iterative generalisation (corpus statistics recomputed every round)"]
        G["2 · risk graph per document<br/>nodes = QI values<br/>edges = combinations shared by &lt; k₀ documents"] --> H["3 · greedy cover<br/>pick values until every unsafe<br/>edge has a picked endpoint"]
        H --> I["4 · raise each picked value one level<br/>on its generalisation ladder"]
        I --> J{"unsafe<br/>combination left?"}
        J -- yes --> G
    end
    J -- no --> K[("generalised corpus")]
    K --> L["evaluation: combination risk · information loss ·<br/>residual original QIs · RAG question answering"]
```

### 0 · SAGE rewriting
Re-implemented from the official code for the ECHR domain (`pipeline/sage.py`): attribute extraction, generation
from the attributes, then a privacy agent and a rewriting agent iterate for at most five rounds. If the agent never
says *THISISSAFE*, the last rewrite is kept, as in the official implementation. LLM: DeepSeek.

### 1 · QI extraction
A 2-shot LLM tagger (`pipeline/qi_extract.py`) marks DIRECT and QUASI identifiers in each rewritten document,
following the TAB annotation guidelines; the two examples come from the TAB training split. A rule-based
post-filter (`pipeline/qi_filter.py`) then relabels **generic** mentions of public institutions, legal
procedures/benefits and official roles (no proper name, no number) as non-identifying. The rule is grounded in the
TAB gold annotations: annotators mask generic institution mentions in only 4.5% of cases, versus 48.1% when a
proper name is present.

### 2 · Risk graph
For every document: nodes are its current QI values; an edge joins two values whose combination occurs in fewer
than k₀ documents of the corpus (weight 1/k). Values raised to a type placeholder (e.g. `[DATETIME]`) reveal only
that such an entity exists and are no longer counted. Values are canonicalised first (e.g. *Türkiye* = *Turkey*,
*the middle of the 1990s* = *mid-1990s*).

### 3 · Greedy cover
Values are picked greedily until every unsafe edge (and unsafe single value) has a picked endpoint. The main
method picks the **rarest** value first; risk-weighted degree, cost-aware degree, look-ahead and betweenness
centrality are evaluated as ablations and differ by at most 2 percentage points.

### 4 · Generalisation
Each picked value moves one level up its **generalisation ladder**, e.g.

| type | ladder |
|---|---|
| date | 6 February 1993 → February 1993 → 1993 → 1990s → 20th century → `[DATETIME]` |
| place | Şanlıurfa → a place in Turkey → `[LOC]` |
| organisation | Hilvan prison → a detention facility → `[ORG]` |
| other (LLM-built, once per value) | lawyer → a legal professional → a professional → `[DEM]` |

Ladders for dates, places and organisations are rules; for values the rules cannot handle, an LLM writes the
ladder once and it is cached, so the loop is deterministic and the same value is always generalised the same way
in every document — required for the corpus-level counts to converge.

### Loop and privacy levels
After each round, the corpus statistics are recomputed and the loop repeats until no unsafe combination is left.
**Order 2** checks values and pairs; **order 3** additionally checks triples. k₀ ∈ {2, 5, 10}.

## Evaluation

| Metric | What it measures | How |
|---|---|---|
| Pair / triple risk | share of documents with an unsafe QI pair / triple | corpus counts (`qi_gen/core.py`) |
| Higher-order risk | the same for 4 and 5 values (sampled, lower bound) | `pipeline/higher_order.py` |
| Information loss | mean position of each QI on its ladder (0 = original, 100 = placeholder) | `qi_gen/core.py` |
| Residual original QIs | share of the gold QIs of the *original* text still recoverable from the rewritten text | LLM judge (`pipeline/evaluate.py residual`) |
| RAG utility | QA score on 1,000 evidence-backed questions (200 cases × 5), BM25 top-2 retrieval over all documents, LLM answer and LLM grading | `pipeline/evaluate.py utility --qa tab200` |
| QI extraction quality | recall / precision against the TAB gold annotations | `pipeline/qi_extract.py validate`, `pipeline/qi_filter.py validate` |

**Baselines.** SAGE output; suppress all QIs; single-value rarity (generalise rare values only); the same number of
generalisation steps as ours assigned at random; risk graph with random node choice.
