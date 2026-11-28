<div align="center">

# 合成 RAG 语料中的隐藏准标识符

**发现并泛化大模型合成改写后仍然残留的准标识符**

[English](README.md) | **简体中文** · [项目网页](https://tianyiwang2005.github.io/icdf2c_2027/)

![python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![data](https://img.shields.io/badge/data-TAB%20%C2%B7%20ECHR%20judgments-6f42c1)
![LLM](https://img.shields.io/badge/LLM-DeepSeek-1f6feb)
![status](https://img.shields.io/badge/status-research%20code-lightgrey)

</div>

---

SAGE（EMNLP 2025）把 RAG（检索增强生成）文档库逐篇改写成合成文本来保护隐私。我们发现，改写后的语料仍会通过**隐藏的准标识符（QI）**泄露信息。这些 QI 是 *"early 1950s"*、*"a state security court"*、*"lawyer"* 这类取值：单独看无害，**组合起来却是唯一的**。我们用语料层面的 k-匿名来衡量这种风险，并提出一种**风险图引导的迭代泛化**方法来消除它。

<p align="center"><img src="results/final/figures/fig1_pair_risk.png" width="620" alt="各方法处理后的隐藏 QI 风险"></p>

## 主要结果

数据为 [TAB](https://github.com/NorskRegnesentral/text-anonymization-benchmark) 语料中的 1,266 篇欧洲人权法院判决书，k₀ = 5。

| | SAGE | ours（order 2） | ours（order 3） |
|---|---|---|---|
| 能被一对 QI 定位的文档 | 97.3% | **0%** | **0%** |
| 能被三个 QI 定位的文档 | 97.3% | 63.3% | **0%** |
| 能被 4 / 5 个 QI 定位的文档 | 95.4% / 92.3% | 72.9% / 63.0% | **8.8% / 16.3%** |
| 仍可恢复的原文 QI | 3.07% | – | **0.69%** |
| QI 信息损失 | 0% | 58.8% | 70.7% |
| RAG 问答得分（原文为 79.5） | 49.2 | 44.6 | 44.6 |

- 只泛化稀有的单个值，仍有 **94.8%** 的文档有风险；同样的泛化步数随机分配，仍有 **90.1%**。说明关键在于泛化*哪些*值，而不是泛化多少。
- SAGE 自己的"安全"判断与真实风险不符：被判为安全的文档残留的原文 QI（3.5%），反而多于被放弃的文档（0.7%）。

完整的表和图见 **[docs/results.zh-CN.md](docs/results.zh-CN.md)**，方法见 **[docs/method.zh-CN.md](docs/method.zh-CN.md)**。

## 方法示意

```mermaid
flowchart LR
    A[SAGE 语料] --> B[QI 抽取<br/>大模型 + 规则后处理]
    B --> C[风险图<br/>边 = 出现文档数 &lt; k₀<br/>的 QI 组合]
    C --> D[贪心覆盖<br/>选点]
    D --> E[沿泛化层级<br/>上升一层]
    E -->|仍有不安全组合| C
    E -->|全部消除| F[泛化后的语料]
```

## 快速上手

```bash
pip install -r requirements.txt
git clone https://github.com/NorskRegnesentral/text-anonymization-benchmark.git ../tab
gunzip -k data/llm_cache/*.gz        # 大模型调用缓存：重跑时不再调用 API
export DEEPSEEK_API_KEY=...          # 只有缓存里没有的调用才需要
QI_RUN=full bash run_all.sh          # 开发阶段的一轮（提供 SAGE / 原文的对照数据）
bash run_all.sh                      # 最终结果 -> results/final/
```

只运行核心算法、直接作用于 TAB 人工标注（只用 CPU，不调用 API）：

```bash
python run_experiments.py --tab_dir ../tab --out results/history/tab_gold_pilot --k0 2 5 10
```

## 仓库结构

| | |
|---|---|
| `qi_gen/` | 核心算法（风险图、贪心覆盖、泛化层级） |
| `pipeline/` | SAGE 复现、QI 抽取、评估、画图 |
| `data/` | SAGE 改写结果、QI 标注、泛化后的语料、风险图、评估题库、大模型缓存 |
| `results/final/` | 最终的汇总表（`summary/`）、图（`figures/`）、原始输出（`raw/`） |
| `results/history/` | 开发过程中的各轮实验 |
| `docs/` | 方法、结果、仓库说明、项目网页 |

详细说明见 **[docs/repository.zh-CN.md](docs/repository.zh-CN.md)**。
