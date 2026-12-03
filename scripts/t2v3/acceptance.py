"""Machine-readable engineering/pilot gates; missing GPU evidence stays pending."""
import math


def assess_pilot(metrics):
    required=["scope","gpu_gate_pass","full_cache_em","groups_with_reward_variation", "finite_gradients",
              "frozen_llm","query_policy_calls","training_generated_tokens","validation_gain_vs_initial",
              "validation_gain_vs_baseline","proxy_validation_correlation_checked","proxy_em_correlation",
              "query_evictions","case_coverage_verified","paired_validation_cases","validation_schedules"]
    missing=[k for k in required if k not in metrics]
    if missing:return {"decision":"pending","missing":missing,"research_claim_approved":False}
    if metrics["scope"]!="real_gpu_validation":
        return {"decision":"pending","reason":"CPU/mock evidence cannot authorize main research experiments","research_claim_approved":False}
    fields=["full_cache_em","groups_with_reward_variation","validation_gain_vs_initial","validation_gain_vs_baseline"]
    if any(type(metrics[k]) not in [int,float] or not math.isfinite(metrics[k]) for k in fields):raise ValueError("Finite pilot metrics required")
    if any(not 0<=metrics[k]<=1 for k in fields[:2]) or any(not -1<=metrics[k]<=1 for k in fields[2:]):
        raise ValueError("Pilot rates/gains outside possible range")
    if any(type(metrics[k]) is not int or metrics[k]<0 for k in ["query_policy_calls","query_evictions","training_generated_tokens"]):
        raise ValueError("Nonnegative integer call/token counts required")
    rho=metrics["proxy_em_correlation"]
    if rho is not None and (type(rho) not in [int,float] or not math.isfinite(rho) or not -1.00000001<=rho<=1.00000001):
        raise ValueError("Invalid proxy/EM correlation")
    checks={"target_precision_gate":metrics["gpu_gate_pass"] is True,
        "answerable_task":metrics["full_cache_em"]>=.9,
        "nondegenerate_groups":metrics["groups_with_reward_variation"]>=.2,
        "finite_gradients":metrics["finite_gradients"] is True,"frozen_llm":metrics["frozen_llm"] is True,
        "prefix_only":metrics["query_policy_calls"]==metrics["query_evictions"]==metrics["training_generated_tokens"]==0,
        "paired_case_coverage":metrics['case_coverage_verified'] is True and type(metrics['paired_validation_cases']) is int and metrics['paired_validation_cases']==24,
        "selection_distribution_only":metrics['validation_schedules']==['fixed_448','id_shock'],
        "learning_signal":metrics["validation_gain_vs_initial"]>=.05,
        "baseline_signal":metrics["validation_gain_vs_baseline"]>=.05,
        "proxy_calibrated":metrics["proxy_validation_correlation_checked"] is True and rho is not None and rho>=.2}
    return {"decision":"proceed_to_frozen_main" if all(checks.values()) else "negative_result_or_debug_before_cutoff",
            "checks":checks,"research_claim_approved":False,
            "note":"Development go/no-go only; final-test and training-seed uncertainty remain pending."}
