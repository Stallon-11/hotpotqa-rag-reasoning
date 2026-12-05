# top_k , ranking_metric, llm, prompt, em, f1

ablation_test_base = {
    "top_k": 3,
    "ranking_metric": "max",
    "llm": "base",
    "prompt": "direct"
}

ablation_test_top_k_1 = {
    "top_k": 1,
    "ranking_metric": "max",
    "llm": "base",
    "prompt": "direct"
}

ablation_test_top_k_5 = {
    "top_k": 5,
    "ranking_metric": "max",
    "llm": "base",
    "prompt": "direct"
}

ablation_test_top_k_10 = {
    "top_k": 10,
    "ranking_metric": "max",
    "llm": "base",
    "prompt": "direct"
}

ablation_test_ranking_metric_random = {
    "top_k": 3,
    "ranking_metric": "random",
    "llm": "base",
    "prompt": "direct"
}

ablation_test_ranking_metric_mean = {
    "top_k": 3,
    "ranking_metric": "mean",
    "llm": "base",
    "prompt": "direct"
}

ablation_test_llm_fine_tuned = {
    "top_k": 3,
    "ranking_metric": "random",
    "llm": "fine_tuned",
    "prompt": "direct"
}

ablation_test_prompt_cot = {
    "top_k": 3,
    "ranking_metric": "random",
    "llm": "base",
    "prompt": "CoT"
}