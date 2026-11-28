"""Build the final summary tables and figures from the raw outputs (no LLM calls).

usage: python -m pipeline.summarize_final
  -> results/final/summary/*.csv|json   paper-ready tables
  -> results/final/figures/*.png        paper / README / website figures

Inputs: results/final/raw (final run), plus SAGE / original-text rows from results/history/full_unfiltered
(SAGE and the original text are the same in both runs; only the post-filter differs).
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RAW, HIST = "results/final/raw", "results/history/full_unfiltered"
SUM, FIG = "results/final/summary", "results/final/figures"
K0 = 5

# validated categorical palette (fixed order, see dataviz palette): colour follows the entity
C = {"ours_o3": "#257de0", "sage": "#f47230", "ours_o2": "#00b894", "rarity": "#f2a600",
     "random_budget_o3": "#ee7fac", "suppress": "#008a17", "original": "#8c8c8c", "ours_o3_nofilter": "#9dc8f7"}
NAME = {"original": "Original text", "sage": "SAGE", "suppress": "Suppress all QIs",
        "rarity": "Single-value rarity", "random_budget_o2": "Random, same budget (o2)",
        "random_budget_o3": "Random, same budget (o3)", "rg_random_o2": "Risk graph + random node",
        "rg_betweenness_o2": "Risk graph + betweenness", "rg_degree_o2": "Risk graph + weighted degree",
        "rg_cost_o2": "Risk graph + cost-aware", "rg_lookahead_o2": "Risk graph + look-ahead",
        "ours_o2": "Ours (order 2)", "rg_degree_o3": "Risk graph + weighted degree (o3)",
        "rg_cost_o3": "Risk graph + cost-aware (o3)", "ours_o3": "Ours (order 3)",
        "ours_o3_nofilter": "Ours (order 3), no post-filter"}
INK, INK2, GRID = "#1f2328", "#59636e", "#e6e8eb"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def bars(ax, labels, values, colors, fmt="{:.1f}", err=None):
    x = range(len(values))
    ax.bar(x, values, color=colors, width=0.62, edgecolor="white", linewidth=2, yerr=err,
           error_kw=dict(ecolor=INK2, lw=1, capsize=3) if err is not None else None)
    for i, v in enumerate(values):  # direct value labels (contrast relief)
        ax.text(i, v + max(values) * 0.015, fmt.format(v), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8, color=INK2)
    style(ax)


def main():
    os.makedirs(SUM, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    res = pd.read_csv(f"{RAW}/results.csv")

    # ---------------------------------------------------------------- main table
    rows = []
    for key in ["sage", "suppress", "rarity", "random_budget_o2", "random_budget_o3", "rg_random_o2",
                "rg_betweenness_o2", "rg_degree_o2", "rg_cost_o2", "rg_lookahead_o2", "ours_o2", "rg_degree_o3",
                "rg_cost_o3", "ours_o3"]:
        r = {"method": NAME[key], "key": key}
        for k in (2, 5, 10):
            s = res[(res.key == key) & (res.k0 == k)].iloc[0]
            r[f"pair_risk_k{k}_%"] = round(s[f"docs_k<{k}_%"], 1)
            r[f"triple_risk_k{k}_%"] = round(s[f"triple_k<{k}_%"], 1)
            r[f"info_loss_k{k}_%"] = round(s["info_loss_%"], 1)
        rows.append(r)
    main = pd.DataFrame(rows)
    main.to_csv(f"{SUM}/main_table.csv", index=False)

    # ---------------------------------------------------------------- higher order, residual, utility
    ho = json.load(open(f"{RAW}/higher_order_risk.json"))
    hot = pd.DataFrame([{"version": NAME[k.rsplit("_k", 1)[0]], **{f"{m}_values_%": round(v[f"order_{m}_%"], 1)
                                                                    for m in (2, 3, 4, 5)}} for k, v in ho.items()])
    hot.to_csv(f"{SUM}/higher_order_risk.csv", index=False)

    rh = pd.read_csv(f"{HIST}/residual.csv").set_index("corpus")
    rf = pd.read_csv(f"{RAW}/residual_o3.csv").set_index("corpus")
    resid = pd.DataFrame([
        {"version": NAME["sage"], "residual_rate_%": rh.loc["sage_k5", "residual_rate_%"],
         "docs_with_any_residual_%": rh.loc["sage_k5", "docs_with_any_residual_%"]},
        {"version": NAME["ours_o3_nofilter"], "residual_rate_%": rh.loc["ours_o3_k5", "residual_rate_%"],
         "docs_with_any_residual_%": rh.loc["ours_o3_k5", "docs_with_any_residual_%"]},
        {"version": NAME["ours_o3"], "residual_rate_%": rf.loc["ours_o3_k5", "residual_rate_%"],
         "docs_with_any_residual_%": rf.loc["ours_o3_k5", "docs_with_any_residual_%"]},
        {"version": NAME["suppress"] + " (no post-filter, lower bound)", "residual_rate_%": rh.loc["suppress_k5", "residual_rate_%"],
         "docs_with_any_residual_%": rh.loc["suppress_k5", "docs_with_any_residual_%"]}]).round(2)
    resid.to_csv(f"{SUM}/residual.csv", index=False)

    u = json.load(open(f"{RAW}/utility_summary.json"))
    ukeys = [("original", "original"), ("sage", "sage"), ("ours_o2_filtered", "ours_o2"), ("ours_o3_filtered", "ours_o3"),
             ("suppress_filtered", "suppress"), ("ours_o3_unfiltered", "ours_o3_nofilter")]
    util = pd.DataFrame([{"version": NAME[n], "key": n, "qa_score_%": u["score_%"][k], "retrieval_hit@2_%": u["hit@2_%"][k],
                          "diff_vs_sage": (u["vs_sage"][k][0] if k != "sage" else 0.0),
                          "ci95_low": (u["vs_sage"][k][1][0] if k != "sage" else None),
                          "ci95_high": (u["vs_sage"][k][1][1] if k != "sage" else None)} for k, n in ukeys])
    util.to_csv(f"{SUM}/utility.csv", index=False)

    # ---------------------------------------------------------------- QI extraction & SAGE facts
    v2 = json.load(open("data/qi/validation/summary.json"))
    vf = json.load(open(f"{RAW}/qi_filter/validate.json"))
    shots = {n: json.load(open(f"data/qi/validation_shots{n}/summary.json")) for n in (0, 4, 8)}
    shots[2] = v2
    qi = {"post_filter_validation": vf, "post_filter_evidence_tab_gold": json.load(open(f"{RAW}/qi_filter/stats.json")),
          "few_shot_ablation_QUASI_entity_recall_%": {n: round(100 * shots[n]["QUASI_entity_recall"], 1) for n in (0, 2, 4, 8)},
          "recall_by_type_2shot_%": {t: round(100 * v["recall"], 1) for t, v in v2["QUASI_entity_recall_by_type"].items()}}
    json.dump(qi, open(f"{SUM}/qi_extraction.json", "w"), indent=1)
    sage = json.load(open(f"{HIST}/sage_stats.json"))
    rob = json.load(open(f"{HIST}/robustness.json"))["subgroups_full_corpus"]
    facts = {"sage": sage, "sage_safe_vs_not": {"docs": rob["docs"], "pair_risk_k5_%": rob["pair_risk_k5_%"]["sage"],
                                                  "residual_rate_%": rob["residual_rate_%"]["sage_k5"]}}
    json.dump(facts, open(f"{SUM}/sage_facts.json", "w"), indent=1)

    # ---------------------------------------------------------------- figures
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titlesize": 10, "axes.titleweight": "bold"})

    # 1. headline: who removes the combination risk (k0 = 5)
    keys = ["sage", "rarity", "random_budget_o3", "ours_o2", "ours_o3"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    vals = [main.set_index("key").loc[k, f"pair_risk_k{K0}_%"] for k in keys]
    bars(ax, ["SAGE", "Single-value\nrarity", "Random,\nsame budget", "Ours\n(order 2)", "Ours\n(order 3)"], vals,
         [C[k] for k in keys])
    ax.set_ylabel("Documents identifiable by a QI pair (%)", fontsize=8, color=INK2)
    ax.set_ylim(0, 110)
    ax.set_title(f"Hidden-QI risk after each method (k0 = {K0})", color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig1_pair_risk.png", dpi=220)
    plt.close(fig)

    # 2. higher-order risk
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    w = 0.26
    for j, k in enumerate(["sage", "ours_o2", "ours_o3"]):
        v = ho[f"{k}_k{K0}"]
        ys = [v[f"order_{m}_%"] for m in (2, 3, 4, 5)]
        xs = [i + (j - 1) * w for i in range(4)]
        ax.bar(xs, ys, width=w, color=C[k], edgecolor="white", linewidth=2, label=NAME[k])
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.2, f"{y:.0f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["2 values", "3 values", "4 values", "5 values"], fontsize=8, color=INK2)
    ax.set_ylabel("Documents identifiable (%)", fontsize=8, color=INK2)
    ax.set_ylim(0, 110)
    ax.set_title(f"Risk by size of the QI combination (k0 = {K0})", color=INK, loc="left")
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    style(ax)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig2_higher_order_risk.png", dpi=220)
    plt.close(fig)

    # 3. privacy-utility trade-off over k0 (information loss vs triple risk)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), sharey=False)
    for ax, metric, ttl in ((axes[0], "pair_risk", "QI-pair risk"), (axes[1], "triple_risk", "QI-triple risk")):
        for key in ["rarity", "random_budget_o3", "ours_o2", "ours_o3"]:
            r = main.set_index("key").loc[key]
            xs = [r[f"info_loss_k{k}_%"] for k in (2, 5, 10)]
            ys = [r[f"{metric}_k{k}_%"] for k in (2, 5, 10)]
            ax.plot(xs, ys, "-o", color=C[key], lw=2, ms=6, label=NAME[key], markeredgecolor="white", markeredgewidth=1.5)
        if metric == "triple_risk":
            for k, x, y in zip((2, 5, 10), *[[main.set_index("key").loc["ours_o2", f"{m}_k{k}_%"] for k in (2, 5, 10)]
                                             for m in ("info_loss", metric)]):
                ax.annotate(f"k0={k}", (x, y), fontsize=7, color=INK2, xytext=(-6, 8), textcoords="offset points")
        ax.set_xlabel("Information loss of QIs (%)", fontsize=8, color=INK2)
        ax.set_ylabel("Documents at risk (%)", fontsize=8, color=INK2)
        ax.set_title(ttl, color=INK, loc="left")
        ax.set_ylim(-4, 104)
        style(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, ncol=4, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{FIG}/fig3_tradeoff.png", dpi=220)
    plt.close(fig)

    # 4. utility (RAG QA on 1,000 evidence-backed questions)
    order = ["original", "sage", "ours_o3_nofilter", "ours_o2", "ours_o3", "suppress"]
    ut = util.set_index("key")
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    bars(ax, ["Original", "SAGE", "Ours (o3)\nno post-filter", "Ours\n(order 2)", "Ours\n(order 3)", "Suppress\nall QIs"],
         [ut.loc[k, "qa_score_%"] for k in order], [C[k] for k in order])
    ax.set_ylabel("RAG QA score (%)", fontsize=8, color=INK2)
    ax.set_ylim(0, 92)
    ax.set_title("Downstream utility: RAG question answering", color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig4_utility.png", dpi=220)
    plt.close(fig)

    # 5. residual original QIs
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    bars(ax, ["SAGE", "Ours (o3)\nno post-filter", "Ours\n(order 3)"],
         list(resid["residual_rate_%"][:3]), [C["sage"], C["ours_o3_nofilter"], C["ours_o3"]], fmt="{:.2f}")
    ax.set_ylabel("Original QIs still recoverable (%)", fontsize=8, color=INK2)
    ax.set_ylim(0, 3.6)
    ax.set_title("Residual original quasi-identifiers", color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig5_residual.png", dpi=220)
    plt.close(fig)
    print("summary:", sorted(os.listdir(SUM)))
    print("figures:", sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()
