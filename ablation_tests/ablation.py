# top_k , ranking_metric, llm, prompt, em, f1

# 6b
ablation_test_base = {
    "top_k": 3,
    "ranking_metric": "max",
    "llm": "base",
    "prompt": "direct"
}

#6a
ablation_test_top_k_1 = {
    "top_k": 1,
    "ranking_metric": "max",
    "llm": "base",
    "prompt": "direct"
}

#6c
ablation_test_top_k_5 = {
    "top_k": 5,
    "ranking_metric": "max",
    "llm": "base",
    "prompt": "direct"
}

#6d
ablation_test_top_k_10 = {
    "top_k": 10,
    "ranking_metric": "max",
    "llm": "base",
    "prompt": "direct"
}

#6e
ablation_test_ranking_metric_random = {
    "top_k": 3,
    "ranking_metric": "random",
    "llm": "base",
    "prompt": "direct"
}

#6f
ablation_test_ranking_metric_mean = {
    "top_k": 3,
    "ranking_metric": "mean",
    "llm": "base",
    "prompt": "direct"
}

#6g
ablation_test_llm_fine_tuned = {
    "top_k": 3,
    "ranking_metric": "max",
    "llm": "fine_tuned",
    "prompt": "direct"
}

#6h
ablation_test_prompt_cot = {
    "top_k": 3,
    "ranking_metric": "max",
    "llm": "base",
    "prompt": "CoT"
}