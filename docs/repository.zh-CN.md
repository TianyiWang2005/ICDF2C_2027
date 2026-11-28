# 仓库说明

[English](repository.md) | **简体中文**

```
.
├── README.md / README.zh-CN.md   项目简介、主要结果、快速上手
├── run_all.sh                     一键复现全部实验
├── requirements.txt
│
├── qi_gen/                        核心算法（只用 CPU）
├── pipeline/                      完整流水线：SAGE、QI 抽取、评估、画图（会调用大模型）
├── run_experiments.py, run_extra.py   直接在 TAB 人工标注上运行的 pilot
├── prompts/                       所有大模型 prompt 原文
│
├── data/                          生成的数据集和中间数据（大文件为 gzip 压缩）
├── results/
│   ├── final/                     ★ 最终结果（论文引用这里）
│   └── history/                   开发过程中的各轮实验，留作追溯
│
└── docs/
    ├── index.html, assets/        项目网页（English / 中文）
    ├── method(.zh-CN).md          方法
    ├── results(.zh-CN).md         最终结果
    ├── repository(.zh-CN).md      本说明
    └── dev-notes/                 开发记录（中文）
```

## 代码

### `qi_gen/`：方法本身

| 文件 | 内容 |
|---|---|
| `core.py` | 取值规范化、规则泛化层级、风险图、贪心覆盖、迭代泛化循环、隐私指标、文本渲染 |
| `io.py` | 读取 TAB 标注，以及通用 JSONL 格式（文本 + QI 位置） |

### `pipeline/`：完整实验流程

| 文件 | 步骤 | 是否调用大模型 |
|---|---|---|
| `sage.py` | 0 · SAGE 改写（ECHR 版复现） | 是 |
| `qi_extract.py` | 1 · QI 抽取；对照 TAB 人工标注验证 | 是 |
| `qi_filter.py` | 1 · 规则后处理；TAB 标注依据统计；验证 | 否 |
| `ladders.py` | 4 · 大模型生成泛化层级（每个值一次，已缓存） | 是 |
| `run_main.py` | 2–4 · 在 SAGE 语料上运行所有方法 × k₀：主表、泛化后的语料、风险图 | 否 |
| `evaluate.py` | 原文 QI 残留率；RAG 效用；免费的 BM25 检索指标 | 是 / 否 |
| `higher_order.py` | 4、5 个值组合的风险 | 否 |
| `summarize_final.py` | 最终汇总表和图 | 否 |
| `plot_doc_graph.py` | 单篇文档处理前后的风险图 | 否 |
| `robustness.py`、`analysis.py`、`utility_diagnostics.py`、`figures.py` | 开发阶段的分组、描述性和诊断分析 | 否 |
| `llm.py` | DeepSeek 调用与本地缓存 | — |
| `paths.py` | 各轮实验的路径（`QI_RUN`） | — |
| `prompts.py`、`export_prompts.py` | prompt 定义，导出到 `prompts/` | — |

## 三轮实验

| `QI_RUN` | 文档数 | QI 抽取 | 结果目录 |
|---|---|---|---|
| `final`（默认） | 1,266 | 大模型标注 + 后处理 | `results/final/` |
| `full` | 1,266 | 只有大模型标注 | `results/history/full_unfiltered/` |
| `feasibility254` | 254（TAB dev + test） | 只有大模型标注 | `results/history/feasibility_254/` |

## 结果

### `results/final/`：最终结果

| 路径 | 内容 |
|---|---|
| `summary/main_table.csv` | 各方法、各 k₀ 的组合风险与信息损失 |
| `summary/higher_order_risk.csv` | 2–5 个值组合的风险 |
| `summary/residual.csv` | 原文 QI 残留率 |
| `summary/utility.csv` | RAG 问答得分、检索命中率、相对 SAGE 的配对 bootstrap 置信区间 |
| `summary/qi_extraction.json` | QI 标注器与后处理的验证、few-shot 消融、后处理规则的依据 |
| `summary/sage_facts.json` | SAGE 统计；safe 与不 safe 文档的对比 |
| `figures/` | 论文、README、网页使用的图 |
| `raw/` | 原始输出：`results.csv`、每轮日志、逐题回答、大模型判断、运行日志；`raw/qi_filter/` |

### `results/history/`：开发过程

| 目录 | 内容 |
|---|---|
| `full_unfiltered/` | 1,266 篇、无后处理（发现"多标"问题的那一轮） |
| `feasibility_254/`、`feasibility_254_sensitivity/` | 254 篇的可行性验证；"常见值视为安全"的敏感性分析 |
| `tab_gold_pilot/` | 直接在 TAB 人工标注上运行方法 |
| `archive_*` | 以上实验被取代的旧版本 |

## 数据（`data/`）

大文件以 gzip 压缩保存，使用前运行 `gunzip -k <文件>.gz`。

| 路径 | 内容 |
|---|---|
| `sage/sage_echr_full.jsonl.gz` | **SAGE 改写后的数据集**（1,266 篇）：原文、改写结果、属性摘要、每轮审查意见、safe 标记 |
| `qi/sage_qi_full_filtered.jsonl.gz` | SAGE 文本上的 QI（后处理后，最终版） |
| `qi/validation*/` | QI 标注器在 TAB test 上的验证（2-shot 为最终版；`_shots{0,4,8}` 为消融） |
| `generalisation/llm_ladders_full.json` | 大模型生成的泛化层级 |
| `corpora_full_filtered/` | **各方法处理后的语料**，每种方法、每个 k₀ 一个文件（`<方法>_k<k₀>`） |
| `graphs_full_filtered/` | 每篇文档的**风险图**（`risk_graphs_k{2,5,10}`）和 QI 共现图 |
| `utility/tab200/` | 效用评估题库：200 篇 × 5 题，含参考答案和原文出处 |
| `human_eval/` | 人工一致性研究材料（标注表、文本、κ 计算脚本） |
| `llm_cache/` | 所有大模型调用记录（输入、输出、模型、token 数）；重跑时命中缓存，不再调用 API |
| 其余 `corpora*`、`graphs*`、`qi/sage_qi*.jsonl.gz`、`sage/sage_echr.jsonl.gz` | 开发阶段各轮实验的输入和输出 |

### 语料版本命名

`<方法>_k<k₀>`，例如 `ours_o3_k5`。

| 名称 | 方法 |
|---|---|
| `sage` | SAGE 原始输出，不泛化 |
| `suppress` | 所有 QI 换成类型占位符 |
| `rarity` | 只按单值稀有度泛化 |
| `random_budget_o2`、`random_budget_o3` | 与 ours 相同的泛化步数，随机分配 |
| `rg_random_o2`、`rg_betweenness_o2`、`rg_degree_o2/o3`、`rg_cost_o2/o3`、`rg_lookahead_o2` | 风险图 + 其他选点规则（消融） |
| **`ours_o2`、`ours_o3`** | **本文方法**，order 2 / order 3 |
