# Optional additions to config.py for cleaner experiment control.
# The revised code files will still run with fallbacks even if you do not add these,
# but adding them is recommended.

GCN_CONFIG["use_hypergraph"] = True

GRAPHRAG_CONFIG["use_dual_index"] = True

EVAL_CONFIG["seeds"] = [42, 43, 44, 45, 46]
EVAL_CONFIG["num_eval_runs"] = 5
EVAL_CONFIG["eval_slot_range"] = range(200, 1001)
EVAL_CONFIG["significance_alpha"] = 0.05
