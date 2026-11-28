"""Paths of one experimental run, selected with the environment variable QI_RUN.

  QI_RUN=final (default)   final configuration: all 1,266 TAB documents, QI extraction + rule-based post-filter
                           -> results/final/
  QI_RUN=full              development run: 1,266 documents, without the post-filter -> results/history/full_unfiltered/
  QI_RUN=feasibility254    development run: 254 documents (TAB dev+test)            -> results/history/feasibility_254/
"""
import os

RUN = os.environ.get("QI_RUN", "final") or "feasibility254"

_RUNS = {
    "final": dict(results="results/final/raw", figures="results/final/figures",
                  sage="data/sage/sage_echr_full.jsonl", qi="data/qi/sage_qi_full_filtered.jsonl",
                  ladders="data/generalisation/llm_ladders_full.json", corpora="data/corpora_full_filtered",
                  graphs="data/graphs_full_filtered", qa="data/utility/tab200",
                  splits=("train", "dev", "test")),
    "full": dict(results="results/history/full_unfiltered", figures="results/history/full_unfiltered/figures",
                 sage="data/sage/sage_echr_full.jsonl", qi="data/qi/sage_qi_full.jsonl",
                 ladders="data/generalisation/llm_ladders_full.json", corpora="data/corpora_full",
                 graphs="data/graphs_full", qa="data/utility/qa_full.json", splits=("train", "dev", "test")),
    "feasibility254": dict(results="results/history/feasibility_254",
                           figures="results/history/feasibility_254/figures",
                           sage="data/sage/sage_echr.jsonl", qi="data/qi/sage_qi.jsonl",
                           ladders="data/generalisation/llm_ladders.json", corpora="data/corpora",
                           graphs="data/graphs", qa="data/utility/qa.json", splits=("dev", "test")),
}
_C = _RUNS[RUN]
RESULTS, FIGURES = _C["results"], _C["figures"]
SAGE, QI, LADDERS = _C["sage"], _C["qi"], _C["ladders"]
CORPORA, GRAPHS, QA, SPLITS = _C["corpora"], _C["graphs"], _C["qa"], _C["splits"]
