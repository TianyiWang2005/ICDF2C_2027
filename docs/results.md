# Results

**English** | [简体中文](results.zh-CN.md)

Setting: 1,266 ECHR judgments (all 1,268 TAB documents minus the 2 few-shot examples of the QI tagger); SAGE
re-implemented with DeepSeek; QI extraction with the rule-based post-filter; k₀ = 5 unless stated.
All numbers come from `results/final/summary/` (built by `python -m pipeline.summarize_final`).

## Key findings

| Question | Finding |
|---|---|
| Does SAGE output contain hidden QIs? | **Yes.** 97.3% of documents are singled out by a pair of QI values; 82.4% of the 7,076 distinct QI values occur in one document only. |
| Is SAGE's own privacy check reliable? | **No.** Documents it marks *safe* keep more original QIs (3.5%) than those it gives up on (0.7%). |
| Is handling single rare values enough? | **No.** After single-value generalisation 94.8% of documents remain at risk. |
| Amount or choice of generalisation? | **Choice.** The same number of steps assigned at random leaves 90.1% at risk; ours: 0%. |
| Privacy of our method | Order 3: pair and triple risk 0%; 4-value 8.8%, 5-value 16.3% (SAGE 95.4%, 92.3%); residual original QIs 3.07% → 0.69%. |
| Cost | Information loss 59% (order 2) / 71% (order 3); RAG QA −4.7 points vs SAGE (95% CI −6.8 to −2.5). |
| Which component matters? | The risk-graph cover. Node-selection rules differ by ≤ 2 points; the QI post-filter halves the utility loss. |

![Hidden-QI risk after each method](../results/final/figures/fig1_pair_risk.png)

## Combination risk and information loss

Each cell: pair risk / triple risk / information loss (%). File: `summary/main_table.csv`.

| Method | k₀ = 2 | k₀ = 5 | k₀ = 10 |
|---|---|---|---|
| SAGE | 96.2 / 96.7 / 0 | 97.3 / 97.3 / 0 | 97.6 / 97.3 / 0 |
| Suppress all QIs | 0 / 0 / 100 | 0 / 0 / 100 | 0 / 0 / 100 |
| Single-value rarity | 93.3 / 94.2 / 25.3 | 94.8 / 94.6 / 31.8 | 94.2 / 94.2 / 36.8 |
| Random, same budget (o2) | 93.6 / 92.2 / 54.5 | 94.1 / 90.2 / 62.2 | 94.0 / 87.6 / 68.1 |
| Random, same budget (o3) | 88.6 / 85.0 / 69.2 | 90.1 / 82.3 / 73.8 | 90.4 / 80.1 / 76.0 |
| Risk graph + random node | 0 / 17.4 / 85.9 | 0 / 7.2 / 91.3 | 0 / 8.0 / 93.1 |
| Risk graph + betweenness | 0 / 66.7 / 54.9 | 0 / 60.1 / 62.6 | 0 / 50.6 / 68.8 |
| Risk graph + weighted degree | 0 / 68.5 / 51.7 | 0 / 64.1 / 59.1 | 0 / 51.7 / 66.0 |
| Risk graph + cost-aware | 0 / 69.2 / 52.4 | 0 / 59.6 / 61.5 | 0 / 48.4 / 68.4 |
| Risk graph + look-ahead | 0 / 65.9 / 55.9 | 0 / 50.9 / 65.6 | 0 / 32.9 / 71.2 |
| **Ours (order 2)** | **0 / 68.2 / 51.2** | **0 / 63.3 / 58.8** | **0 / 59.9 / 65.1** |
| Weighted degree (order 3) | 0 / 0 / 65.7 | 0 / 0 / 70.7 | 0 / 0 / 73.9 |
| Cost-aware (order 3) | 0 / 0 / 66.6 | 0 / 0 / 72.5 | 0 / 0 / 75.2 |
| **Ours (order 3)** | **0 / 0 / 65.8** | **0 / 0 / 70.7** | **0 / 0 / 73.0** |

![Privacy-information loss trade-off](../results/final/figures/fig3_tradeoff.png)

**What "0%" means.** The loop stops only when no unsafe combination of the checked size remains, so 0% holds by
construction and only (i) for the extracted QIs, (ii) up to the checked order, (iii) in the k-anonymity sense
(each combination is shared by at least k₀ documents). Larger combinations keep some risk:

| Version | 2 values | 3 values | 4 values | 5 values |
|---|---|---|---|---|
| SAGE | 97.3 | 97.3 | 95.4 | 92.3 |
| Ours (order 2) | 0 | 63.2 | 72.9 | 63.0 |
| Ours (order 3) | 0 | 0 | **8.8** | **16.3** |

![Risk by size of the QI combination](../results/final/figures/fig2_higher_order_risk.png)

## Residual original quasi-identifiers

| Version | Residual rate | Documents with any residual |
|---|---|---|
| SAGE | 3.07% | 30.2% |
| Ours (order 3), no post-filter | 0.55% | 11.6% |
| **Ours (order 3)** | **0.69%** | 13.4% |
| Suppress all QIs (no post-filter, lower bound) | 0.46% | 9.5% |

What remains are mostly demographic attributes and event descriptions, the two QI types the tagger recalls least.

## Utility: RAG question answering

1,000 questions with verbatim evidence (200 cases × 5), retrieval over all 1,266 documents.

| Version | QA score | Retrieval hit@2 | vs SAGE (95% CI, paired bootstrap) |
|---|---|---|---|
| Original text | 79.5 | 68.4 | +30.2 [+27.0, +33.7] |
| SAGE | 49.2 | 54.7 | — |
| Ours (order 2) | 44.6 | 51.3 | −4.7 [−7.0, −2.5] |
| **Ours (order 3)** | **44.6** | 51.0 | **−4.7 [−6.8, −2.5]** |
| Suppress all QIs | 44.6 | 50.8 | −4.7 [−6.9, −2.4] |
| Ours (order 3), no post-filter | 39.6 | 48.9 | −9.7 [−12.2, −7.1] |

![RAG question answering](../results/final/figures/fig4_utility.png)

- Most utility is lost in SAGE's rewriting itself (−30.2); generalising the hidden QIs costs a further 4.7 points.
- The post-filter is essential: +5.0 points [+3.0, +7.0] at almost no privacy cost (+0.14 points residual).
- Ours and *suppress all* reach the same QA score: QA utility depends on *which* content is treated as a QI, not
  on how far it is generalised. Ours keeps intermediate values (*1990s*, *a higher court*): information loss
  59–71% instead of 100%.

## QI extraction

| | DIRECT recall | QUASI recall | char. precision | char. F1 |
|---|---|---|---|---|
| LLM tagger (2-shot) | 97.8 | 87.8 | 65.5 | 74.5 |
| + post-filter (final) | 97.8 | 87.6 | 69.3 | 76.6 |

Few-shot examples, QUASI recall: 0 → 76.5, 2 → 87.8, 4 → 88.5, 8 → 84.5. Estimated recall on SAGE text: 87.2%.

## Example

Risk graph of document 001-83927 before (SAGE) and after ours (order 3): 7 QI values with 7 unsafe pairs, one of
them unique in the corpus → no unsafe pair; every remaining pair is shared by at least 27 documents.

![Risk graph before and after](../results/final/figures/risk_graph_001-83927_ours_o3_k5.png)

## Limitations

1. Only explicit QIs found by the tagger are covered (recall ≈ 87%; lower for demographic and event QIs).
2. k-anonymity is guaranteed up to the checked combination size; larger combinations keep some risk.
3. Identification through the case narrative itself, and linkage to external sources, are out of scope.
4. The post-filter lets through a few generic mentions that TAB annotators did mask (≈ 4.5% for institutions).
5. SAGE is a re-implementation with DeepSeek (the original used GPT-3.5).
6. Residual and utility scores are LLM judgements; a human agreement study (Cohen's κ) is prepared in `data/human_eval/`.
