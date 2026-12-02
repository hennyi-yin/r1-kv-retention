"""Summarize actual prefix-v2 logs; no new rollouts and no final-test inference."""
import argparse
import json
from pathlib import Path
import re
import statistics

from t2v2.training import load_policy, write


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def describe(root, output):
    training={}
    for directory in sorted((root/"runs").glob("v2-pilot-*")):
        if not (directory/"integrity.json").exists():continue
        config=json.loads((directory/"config.json").read_text())
        integrity=json.loads((directory/"integrity.json").read_text())
        episodes=read_rows(directory/"episodes.jsonl")
        events=[e for r in episodes for e in r["action_events"]]
        entropy=[e["normalized_entropy"] for e in events if e.get("normalized_entropy") is not None]
        training[config["regime"]]={"integrity":integrity,
            "strict_reward_rate":sum(r["reward"] for r in episodes)/len(episodes),
            "format_failure_rate":sum(r["format_failure"] for r in episodes)/len(episodes),
            "mean_normalized_action_entropy":statistics.mean(entropy) if entropy else None,
            "mean_top_two_margin":statistics.mean(e["top_two_margin"] for e in events if e.get("top_two_margin") is not None),
            "mean_episode_seconds":statistics.mean(r["timings_ms"]["total"] for r in episodes)/1000,
            "decision_count":len(events),
            "mean_capacity":sum(r["schedule_stats"]["weighted_budget"] for r in episodes)/sum(r["schedule_stats"]["tokens"] for r in episodes),
            "nonempty_four_digit_extraction_rate":sum(bool(re.search(r"\b[0-9]{4}\b",r["prediction_raw"])) for r in episodes)/len(episodes)}
    result={"scope":"T3-compatible v2 integration pilot; one seed; not main results",
        "source_root":str(root),"training":training,"final_split_open":False,
        "T2_main_nine_complete":False}
    diagnostic=root/"diagnostics"
    if (diagnostic/"summary.json").exists():
        result["diagnostics"]=json.loads((diagnostic/"summary.json").read_text())
        rows=read_rows(diagnostic/"episodes.jsonl")
        events=[e for r in rows if r["method_id"]=="rl" for e in r["action_events"]]
        result["diagnostic_rl_oldest_eligible_fraction"]=sum(e["chosen_block"]==min(e["candidate_blocks"]) for e in events)/max(1,len(events))
        margins=[e["top_two_margin"] for e in events if e["top_two_margin"] is not None]
        result["diagnostic_rl_top_two_margin_mean"]=statistics.mean(margins) if margins else None
        spread={}
        for method in sorted({r["method_id"] for r in rows}-{"full_cache"}):
            values=[e["key_rms_max"]-e["key_rms_min"] for r in rows if r["method_id"]==method for e in r["action_events"]]
            spread[method]={"decision_steps":len(values),"mean_within_step_range":statistics.mean(values),
                            "min_within_step_range":min(values),"max_within_step_range":max(values)}
        result["validation_key_rms_spread"]=spread
    output.mkdir(parents=True,exist_ok=True)
    write(output/"summary.json",result)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3.8))
    for regime,info in training.items():
        directory=next(d for d in (root/"runs").glob("v2-pilot-*") if json.loads((d/"config.json").read_text())["regime"]==regime)
        validation=read_rows(directory/"validation.jsonl")
        axes[0].plot([v["update"] for v in validation],[100*v["score"] for v in validation],marker="o",label=regime)
    labels=list(training)
    axes[0].set(xlabel="Updates",ylabel="Strict ID validation EM (%)",ylim=(0,100),title="Six cases x two ID schedules")
    axes[0].legend(fontsize=8)
    x=list(range(len(labels)))
    axes[1].bar([i-.18 for i in x],[100*training[r]["strict_reward_rate"] for r in labels],width=.36,label="Strict reward")
    axes[1].bar([i+.18 for i in x],[100*training[r]["format_failure_rate"] for r in labels],width=.36,label="Format failure")
    axes[1].set(xticks=x,xticklabels=labels,ylim=(0,100),ylabel="Training episodes (%)",title="Different training budget distributions")
    axes[1].tick_params(axis="x",labelsize=8)
    axes[1].legend(fontsize=8)
    fig.suptitle("Prefix-v2 real-model compatibility pilot; not a multi-seed result",fontsize=10)
    fig.tight_layout();fig.savefig(output/"pilot_diagnostics.png",dpi=180);plt.close(fig)
    if (diagnostic/"summary.json").exists():
        methods=sorted(spread)
        distributions=[[e["key_rms_max"]-e["key_rms_min"] for r in rows if r["method_id"]==method for e in r["action_events"]] for method in methods]
        fig,ax=plt.subplots(figsize=(8.5,4))
        ax.boxplot(distributions,tick_labels=methods,showfliers=False)
        ax.set(ylabel="Max minus min eligible-block key RMS",title="Actual last-layer K-norm score spread per decision\nThree validation cases; steps are not independent task samples")
        ax.tick_params(axis="x",labelrotation=20,labelsize=8)
        fig.tight_layout();fig.savefig(output/"key_rms_spread.png",dpi=180);plt.close(fig)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();result=describe(a.root,a.output)
    print(json.dumps({r:{k:v for k,v in x.items() if k!="integrity"} for r,x in result["training"].items()},indent=2))
