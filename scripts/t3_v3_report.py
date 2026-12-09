"""T3 v3 report: tables, figures and failure-example templates from the frozen analysis.

    python scripts/t3_v3_report.py --scope validation|final --summary summary.json --output DIR \
        [--scored scored.jsonl ...] [--labels labels.jsonl.gz ...]

Inputs are the ``t3_v3_analysis.py`` summary and, for the failure examples, the scored rows (plus labels for the
gold answers). Every contrast, baseline and schedule comes from ``artifacts/t3_v3/analysis_spec.json``, and the
summary must carry that spec's hash. The report adds no test, selects no method and drops no row, so nothing in it
can be tuned after the final split is opened.

Outputs in DIR:
  tables.md                 main table per task (seed-averaged EM, seed SD), references, Holm family, secondary,
                            Task U equivalence, budget-matched schedule contrasts, residency
  em_by_schedule_<task>.png accuracy by schedule; non-learned baselines and policies in separate panels,
                            per-seed values as small dots, full cache / closed book / oracle as gray references
  contrasts.png             declared contrasts (Holm family, secondary, Task U equivalence) with 95% intervals
  failure_examples.jsonl    every (contrast, case, schedule) classified; a deterministic sample carries
  failure_examples.md       predictions, gold answer and an empty annotation template
  report.json               scope, input hashes and output hashes

Scope ``validation`` stamps every figure as a pipeline check. Scope ``final`` refuses validation rows and pilot
stand-ins. This file is outside the final plan's source closure, so changing it never invalidates the plan.
"""
import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t3_v3_analysis as A  # noqa: E402
from t3.common import ROOT, dump_json, load_json, obj_hash, read_jsonl  # noqa: E402

SCHEMA = "t3-v3-report-v1"
TASK_NAMES = {"synthetic_priority": "Task P", "synthetic_code": "Task U", "squad_qa": "SQuAD"}
REFERENCE_LINES = ("full_cache", "closed_book", "oracle")
CATEGORIES = ["a_only_correct", "b_only_correct", "both_wrong_full_cache_right", "both_wrong_full_cache_wrong",
              "both_correct"]
ERROR_TYPES = ["evidence_evicted", "evidence_kept_wrong_answer", "format_or_truncation", "label_or_scorer_issue", "other"]

# Reference palette (dataviz skill, light mode), validated: band, chroma, CVD and normal-vision separation pass.
# Four slots are below 3:1 on white, so every figure has a table view (tables.md) and each series its own marker.
# Colour follows the entity, never its rank, so a label keeps its colour in every figure.
STYLE = {
    "rl:main:shock": ("#257de0", "o", "-"),
    "random": ("#f47230", "s", "-"),
    "rl:main:fixed": ("#00b894", "D", "-"),
    "rl:main:episode_random": ("#f2a600", "^", "-"),
    "rl:ablation:shock": ("#ee7fac", "v", "-"),
    "rl:control:fixed": ("#008a17", "P", "-"),
    "sink_recent": ("#6a4ce2", "X", "-"),
    "k_norm": ("#ec4647", "<", "-"),
    "untrained:main:shock": ("#666666", "o", "--"),
    "position_prior": ("#191919", "d", ":"),
}
INK, INK2, GRID, AXIS, REF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"


def sha256_file(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shown_path(p):
    """Repo-relative when inside the repository (no local folder names in reports), else the path as given."""
    p = Path(p).resolve()
    try:
        return p.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}"


def pp_interval(c):
    lo, hi = c["ci95"]
    return f"{100 * c['estimate']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def is_policy(label):
    return label.split(":")[0] in A.POLICY_METHODS


def task_baseline(task, spec):
    """The declared constrained baseline each task's policies are compared with (None if none is declared)."""
    if task == "synthetic_priority":
        return spec["validation_selected_baseline"]
    if task == "synthetic_code":
        return spec["task_u_validation_selected_baseline"]
    return None


def declared_contrasts(spec):
    """(kind, entry) for every contrast in the spec, with <validation_selected_baseline> resolved."""
    out = []
    for kind in ("holm_family", "secondary", "task_u_equivalence"):
        for c in spec.get(kind, []):
            out.append((kind, dict(c, a=A.resolve(c["a"], spec), b=A.resolve(c["b"], spec))))
    return out


# ---------------------------------------------------------------- loading and scope

def check_summary(summary, spec):
    if summary.get("schema") != "t3-v3-analysis-v1":
        raise SystemExit("Not a t3_v3_analysis summary")
    if summary.get("spec_hash") != obj_hash(spec):
        raise SystemExit("Summary was computed under a different analysis spec; rerun t3_v3_analysis first")


def check_scope(rows, scope):
    splits = Counter(r.get("split") for r in rows)
    pilots = sum(bool(r.get("pilot_substitute")) for r in rows)
    if scope == "final":
        if set(splits) != {"final"}:
            raise SystemExit(f"Final report given non-final rows: {dict(splits)}")
        if pilots:
            raise SystemExit(f"Final report given {pilots} pilot stand-in rows")
    elif "final" in splits:
        raise SystemExit("Validation report given final rows; use --scope final")
    return {"splits": dict(splits), "pilot_substitute_rows": pilots}


def check_summary_matches_rows(summary, rows):
    """The summary must have been computed from exactly these rows: every cell's seed-averaged EM and case count
    is recomputed from the rows (no bootstrap) and compared, so tables and failure examples share one batch."""
    t = A.Table(rows)
    expected = {}
    for (task, label, schedule), cases in t.cell.items():
        vals = t.values(task, label, schedule)
        expected[f"{task}|{label}|{schedule}"] = (statistics.mean(vals.values()), len(vals))
    got = {k: (e["em"], e["cases"]) for part in ("main_table", "references_not_ranked") for k, e in summary[part].items()}
    differ = sorted(k for k in set(expected) | set(got)
                    if k not in expected or k not in got or got[k][1] != expected[k][1] or abs(got[k][0] - expected[k][0]) > 1e-9)
    if differ or summary["audit"]["rows"] != len(rows):
        raise SystemExit(f"Summary was not computed from these scored rows ({len(differ)} cells differ, "
                         f"{summary['audit']['rows']} vs {len(rows)} rows); rerun t3_v3_analysis on them")


# ---------------------------------------------------------------- tables

def split_key(key):
    task, label, schedule = key.split("|")
    return task, label, None if schedule == "None" else schedule


def table_rows(summary):
    """{task: {label: {schedule: entry}}} over the main table and the references."""
    out = defaultdict(lambda: defaultdict(dict))
    for part in ("main_table", "references_not_ranked"):
        for key, entry in summary[part].items():
            task, label, schedule = split_key(key)
            out[task][label][schedule] = entry
    return out


def label_order(labels, spec):
    refs = [x for x in REFERENCE_LINES if x in labels]
    base = sorted(x for x in labels if not is_policy(x) and x not in refs)
    pol = sorted(x for x in labels if is_policy(x))
    return base, pol, refs


def tables_md(summary, spec, scope, scope_note):
    cells = table_rows(summary)
    sch = spec["schedules"]
    lines = [f"# T3 v3 report ({scope})", ""]
    if scope != "final":
        lines += [f"> **{scope_note}**", ""]
    lines += [f"Analysis spec `{summary['spec_hash']}`; {summary['audit']['rows']} rows, "
              f"audit: {summary['audit']['checks']}.", "",
              "Exact match in %, seed-averaged within each case; `±` is the SD across policy seeds. "
              "References are listed apart and never ranked.", ""]
    for task in sorted(cells, key=lambda t: list(TASK_NAMES).index(t) if t in TASK_NAMES else 9):
        base, pol, refs = label_order(cells[task], spec)
        lines += [f"## {TASK_NAMES.get(task, task)} (`{task}`)", "",
                  "| Method | " + " | ".join(sch) + " | cases |", "|---|" + "---:|" * (len(sch) + 1)]
        for label in base + pol:
            row = cells[task][label]
            vals = []
            for s in sch:
                e = row.get(s)
                if e is None:
                    vals.append("—")
                elif e.get("seed_sd") is not None:
                    vals.append(f"{pct(e['em'])} ±{100 * e['seed_sd']:.1f}")
                else:
                    vals.append(pct(e["em"]))
            n = max((e["cases"] for e in row.values()), default=0)
            mark = " (baseline)" if label == task_baseline(task, spec) else ""
            lines.append(f"| `{label}`{mark} | " + " | ".join(vals) + f" | {n} |")
        if refs:
            lines += ["", "References: " + "; ".join(
                f"`{r}` " + (pct(cells[task][r][None]["em"]) if None in cells[task][r] else
                             ", ".join(f"{s} {pct(cells[task][r][s]['em'])}" for s in sch if s in cells[task][r]))
                for r in refs)]
        lines.append("")
    lines += ["## Mechanistic family (Holm-corrected, α = %g)" % spec["alpha"], ""]
    if summary["holm_family"]:
        lines += ["| Contrast | a − b, pp [95% CI] | p | p (Holm) | reject |", "|---|---:|---:|---:|---|"]
        for c in summary["holm_family"]:
            lines.append(f"| {c['name']}<br>`{c['a']}` − `{c['b']}` | {pp_interval(c)} | {c['p_two_sided']:.4f} | "
                         f"{c['p_holm']:.4f} | {'yes' if c['reject_at_alpha'] else 'no'} |")
    else:
        lines.append(f"Not run: {summary.get('holm_note')}")
    lines += ["", "## Secondary contrasts (descriptive, not corrected)", ""]
    if summary["secondary"]:
        lines += ["| Contrast | a − b, pp [95% CI] | p |", "|---|---:|---:|"]
        lines += [f"| {c['name']}<br>`{c['a']}` − `{c['b']}` | {pp_interval(c)} | {c['p_two_sided']:.4f} |"
                  for c in summary["secondary"]]
    else:
        lines.append("None run.")
    lines += ["", f"## Task U equivalence (±{100 * spec['task_u_equivalence_margin']:.0f} pp)", ""]
    if summary["task_u_equivalence"]:
        lines += ["| Contrast | a − b, pp [95% CI] | verdict |", "|---|---:|---|"]
        lines += [f"| `{c['a']}` − `{c['b']}` | {pp_interval(c)} | {c['verdict']} |" for c in summary["task_u_equivalence"]]
    else:
        lines.append("Not run.")
    lines += ["", "## Budget-matched schedule contrasts", "",
              "| Task | Method | Comparison | pp [95% CI] | p |", "|---|---|---|---:|---:|"]
    lines += [f"| {TASK_NAMES.get(c['task'], c['task'])} | `{c['method']}` | {c['comparison']} | {pp_interval(c)} | "
              f"{c['p_two_sided']:.4f} |" for c in summary["budget_matched"]]
    lines += ["", "## Residency", "", "Nominal prefix budget and actual residency are reported separately.", "",
              "| Task | Method | Schedule | nominal budget | resident prefix tokens | resident tokens at query |",
              "|---|---|---|---|---:|---:|"]
    for key, e in summary["residency"].items():
        task, label, s = split_key(key)
        fmt = lambda x: "—" if x is None else f"{x:.1f}"  # noqa: E731
        lines.append(f"| {TASK_NAMES.get(task, task)} | `{label}` | {s} | {', '.join(map(str, e['nominal_prefix_budget']))} | "
                     f"{fmt(e['mean_resident_prefix_tokens'])} | {fmt(e['mean_resident_tokens_at_query'])} |")
    if summary.get("not_run"):
        lines += ["", "Not run: " + json.dumps(summary["not_run"])]
    lines += ["", summary.get("note", ""), ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- figures

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 10, "legend.frameon": False,
                         "savefig.facecolor": "white", "axes.facecolor": "white"})
    return plt


def style(label):
    return STYLE.get(label, (INK2, "o", "-"))


def em_by_schedule(summary, spec, task, path, stamp):
    plt = _plt()
    cells = table_rows(summary)[task]
    sch = spec["schedules"]
    base, pol, refs = label_order(cells, spec)
    anchor = task_baseline(task, spec)
    panels = [("Non-learned baselines", base)]
    if pol:
        panels.append(("Policies" + (f" (with `{anchor}`)" if anchor in base else ""),
                       ([anchor] if anchor in base else []) + pol))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.6), sharey=True, squeeze=False)
    # Schedules are distinct conditions, not a continuum: a dodged dot plot, no connecting lines.
    flat = {}  # schedule-free references (full cache, closed book): one dashed line each, labels merged per height
    for r in refs:
        if None in cells[r]:
            flat.setdefault(round(100 * cells[r][None]["em"], 1), []).append(r.replace("_", " "))
    for ax, (title, labels) in zip(axes[0], panels):
        ax.set_title(title, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for i in range(1, len(sch)):
            ax.axvline(i - 0.5, color=GRID, linewidth=0.8)
        for y, names in flat.items():
            ax.axhline(y, color=REF, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
            ax.annotate(", ".join(names), (len(sch) - 0.5, y), xytext=(-2, 3), textcoords="offset points",
                        color=INK2, fontsize=8, va="bottom", ha="right")
        shown = labels + [r for r in refs if None not in cells[r] and any(s in cells[r] for s in sch)]
        width = 0.72 / max(len(shown), 1)
        for k, label in enumerate(shown):
            ref = label in refs
            color, marker, _ = (REF, "_", None) if ref else style(label)
            dx = (k - (len(shown) - 1) / 2) * width
            xs = [i + dx for i, s in enumerate(sch) if s in cells[label]]
            ys = [100 * cells[label][s]["em"] for s in sch if s in cells[label]]
            ax.scatter(xs, ys, s=110 if ref else 46, marker=marker, color=color, linewidths=2 if ref else 1.2,
                       edgecolors=None if ref else "white", label=label + (" (reference)" if ref else ""), zorder=3)
            if is_policy(label):
                for i, s in enumerate(sch):
                    seeds = (cells[label].get(s) or {}).get("per_seed") or {}
                    ax.scatter([i + dx] * len(seeds), [100 * v for v in seeds.values()], s=9, color=color,
                               alpha=0.5, linewidths=0, zorder=2)
        ax.set_xticks(range(len(sch)), [s.replace("_", " ") for s in sch])
        ax.set_ylim(-4, 104)
        ax.set_xlim(-0.5, len(sch) - 0.5)
        if shown:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8, labelcolor=INK,
                      handletextpad=0.3, columnspacing=1.2)
    axes[0][0].set_ylabel("Exact match (%)")
    n = max((e["cases"] for row in cells.values() for e in row.values()), default=0)
    fig.suptitle(f"{TASK_NAMES.get(task, task)}: exact match by schedule ({n} cases; seed-averaged, small dots = "
                 "single seeds)", x=0.01, ha="left", color=INK, fontsize=11)
    if stamp:
        fig.text(0.99, 0.005, stamp, ha="right", va="bottom", color="#dc3c3d", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def contrasts_figure(summary, spec, path, stamp):
    plt = _plt()
    items = ([("Holm", c) for c in summary["holm_family"]] + [("secondary", c) for c in summary["secondary"]]
             + [("Task U ±%g pp" % (100 * spec["task_u_equivalence_margin"]), c) for c in summary["task_u_equivalence"]])
    if not items:
        return False
    fig, ax = plt.subplots(figsize=(8.6, 0.55 * len(items) + 1.4))
    margin = 100 * spec["task_u_equivalence_margin"]
    for i, (kind, c) in enumerate(items):
        y = len(items) - 1 - i
        est, (lo, hi) = 100 * c["estimate"], [100 * v for v in c["ci95"]]
        color, marker, _ = style(c["a"])
        if kind.startswith("Task U"):
            ax.fill_betweenx([y - 0.38, y + 0.38], -margin, margin, color="#efefef", linewidth=0, zorder=0)
        ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot([est], [y], marker=marker, color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.2,
                zorder=3)
        if kind == "Holm":
            note = f"p_Holm {c['p_holm']:.3f}" + (" · reject" if c["reject_at_alpha"] else "")
        elif "verdict" in c:
            note = c["verdict"]
        else:
            note = f"p {c['p_two_sided']:.3f} (descriptive)"
        ax.annotate(note, (1.0, y), xycoords=("axes fraction", "data"), xytext=(6, 0), textcoords="offset points",
                    va="center", color=INK2, fontsize=8)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(range(len(items)), [f"[{k}] {c['a']} − {c['b']}" for k, c in reversed(items)], color=INK)
    ax.set_xlabel("Difference in exact match, a − b (pp), early/late drop, paired 95% bootstrap")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Declared contrasts (gray band: Task U equivalence margin)", loc="left")
    if stamp:
        fig.text(0.99, 0.005, stamp, ha="right", va="bottom", color="#dc3c3d", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 0.86, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


# ---------------------------------------------------------------- failure examples

def _correct(seeds):
    return statistics.mean(v["exact_match"] for v in seeds.values()) >= 0.5


def _brief(r):
    return {"prediction": r.get("prediction_raw"), "exact_match": r.get("exact_match"),
            "evidence_retained": r.get("evidence_retained"), "deleted_positions": r.get("deleted_positions_count"),
            "checkpoint_id": r.get("checkpoint_id")}


def classify(rows, spec):
    """Every (declared contrast, case, schedule): which side answered, by seed majority for policies."""
    by = defaultdict(dict)  # (task, case, pv, label, schedule) -> {seed: row}
    for r in rows:
        label, seed = A.policy_identity(r)
        by[(r["task_id"], r["case_id"], r["prompt_version"], label, r["schedule_id"])][seed] = r
    out = []
    for kind, c in declared_contrasts(spec):
        cases = sorted({(k[1], k[2]) for k in by if k[0] == c["task"] and k[3] == c["a"]})
        for case, pv in cases:
            full = by.get((c["task"], case, pv, "full_cache", None), {})
            for s in c["schedules"]:
                a, b = by.get((c["task"], case, pv, c["a"], s)), by.get((c["task"], case, pv, c["b"], s))
                if not a or not b:
                    raise SystemExit(f"Contrast {c['name']} lacks rows for {case} on {s}; run check first")
                ac, bc = _correct(a), _correct(b)
                fc = bool(full) and _correct(full)
                cat = ("both_correct" if ac and bc else "a_only_correct" if ac else "b_only_correct" if bc
                       else "both_wrong_full_cache_right" if fc else "both_wrong_full_cache_wrong")
                any_row = next(iter(a.values()))
                out.append({"contrast": c["name"], "kind": kind, "task": c["task"], "a": c["a"], "b": c["b"],
                            "case_id": case, "prompt_version": pv, "schedule": s, "category": cat,
                            "group": any_row.get("article_id") if c["task"] == "squad_qa" else any_row.get("position_stratum"),
                            "target_record_index": any_row.get("target_record_index"),
                            "evidence_in_protected_tail": any_row.get("evidence_in_protected_tail"),
                            "full_cache": _brief(next(iter(full.values()))) if full else None,
                            "a_rows": {str(k): _brief(v) for k, v in sorted(a.items(), key=lambda kv: str(kv[0]))},
                            "b_rows": {str(k): _brief(v) for k, v in sorted(b.items(), key=lambda kv: str(kv[0]))}})
    return out


def sample(classified, per_group, seed):
    """Deterministic sample: per (contrast, category, group) the first ``per_group`` by a seeded hash, not by outcome."""
    pools = defaultdict(list)
    for e in classified:
        if e["category"] != "both_correct":
            pools[(e["contrast"], e["category"], str(e["group"]))].append(e)
    picked = []
    for key in sorted(pools):
        ranked = sorted(pools[key], key=lambda e: hashlib.sha256(
            f"{seed}|{e['case_id']}|{e['prompt_version']}|{e['schedule']}".encode()).hexdigest())
        picked.extend(ranked[:per_group])
    return picked


def attach_gold(examples, label_paths):
    labels = {}
    for p in label_paths:
        for l in read_jsonl(p):
            labels[(l["case_id"], l["prompt_version"])] = l
    for e in examples:
        l = labels.get((e["case_id"], e["prompt_version"]))
        e["gold"] = None if l is None else {k: l.get(k) for k in
                                            ("gold_aliases", "evidence_token_span", "evidence_block", "question_text")
                                            if l.get(k) is not None}
    return examples


def failures_md(classified, examples, scope, scope_note):
    lines = [f"# Failure examples ({scope})", ""]
    if scope != "final":
        lines += [f"> **{scope_note}**", ""]
    lines += ["Every (declared contrast, case, schedule) is classified in `failure_examples.jsonl`; the counts below "
              "cover all of them. Policies count as correct when at least half of their seeds are. The examples are a "
              "deterministic hash sample per contrast, category and stratum (articles for SQuAD), not chosen by "
              "outcome size.", "",
              "Annotate each example's `error_type` with one of: " + ", ".join(f"`{t}`" for t in ERROR_TYPES) + ".", "",
              "| Contrast | " + " | ".join(CATEGORIES) + " |", "|---|" + "---:|" * len(CATEGORIES)]
    counts = defaultdict(Counter)
    for e in classified:
        counts[e["contrast"]][e["category"]] += 1
    for name, cnt in counts.items():
        lines.append(f"| {name} | " + " | ".join(str(cnt[c]) for c in CATEGORIES) + " |")
    for e in examples:
        gold = (e.get("gold") or {}).get("gold_aliases")
        lines += ["", f"### {e['category']} · {e['case_id']} · {e['schedule']}", "",
                  f"- Contrast: {e['contrast']} (`{e['a']}` vs `{e['b']}`), task `{e['task']}`, group `{e['group']}`, "
                  f"target record {e['target_record_index']}, evidence in protected tail {e['evidence_in_protected_tail']}",
                  f"- Gold: {json.dumps(gold, ensure_ascii=False)}",
                  f"- Full cache: {json.dumps((e['full_cache'] or {}).get('prediction'), ensure_ascii=False)} "
                  f"(EM {(e['full_cache'] or {}).get('exact_match')})"]
        for side in ("a", "b"):
            for seed, r in e[f"{side}_rows"].items():
                tag = f"`{e[side]}`" + ("" if seed == "None" else f" seed {seed}")
                lines.append(f"- {tag}: {json.dumps(r['prediction'], ensure_ascii=False)} (EM {r['exact_match']}, "
                             f"evidence retained {r['evidence_retained']}, deleted {r['deleted_positions']})")
        lines += ["- error_type: ", "- notes: "]
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- main

def build(args):
    spec = load_json(args.spec)
    summary = load_json(args.summary)
    check_summary(summary, spec)
    rows = [r for p in args.scored for r in read_jsonl(p)] if args.scored else []
    if args.scope == "final" and not rows:
        raise SystemExit("A final report needs --scored, so the summary can be checked against the rows")
    scope_info = check_scope(rows, args.scope) if rows else {}
    if rows:
        check_summary_matches_rows(summary, rows)
    note = ("Validation pipeline check, not results" if args.scope == "validation" else None)
    if scope_info.get("pilot_substitute_rows"):
        note = "Validation pipeline check with pilot stand-ins: not results"
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    written = {}

    def write_text(name, text):
        (out / name).write_text(text, encoding="utf-8", newline="\n")
        written[name] = sha256_file(out / name)

    write_text("tables.md", tables_md(summary, spec, args.scope, note))
    for task in sorted(table_rows(summary)):
        name = f"em_by_schedule_{task}.png"
        em_by_schedule(summary, spec, task, out / name, note)
        written[name] = sha256_file(out / name)
    if contrasts_figure(summary, spec, out / "contrasts.png", note):
        written["contrasts.png"] = sha256_file(out / "contrasts.png")
    counts = None
    if rows:
        classified = classify(rows, spec)
        examples = attach_gold(sample(classified, args.per_group, spec["rng_seed"]), args.labels or [])
        key = lambda e: (e["contrast"], e["case_id"], e["prompt_version"], e["schedule"])  # noqa: E731
        picked = {}
        for e in examples:
            e["annotation"] = {"error_type": "", "notes": ""}
            picked[key(e)] = e
        brief = ("contrast", "kind", "task", "a", "b", "case_id", "prompt_version", "schedule", "category", "group")
        with open(out / "failure_examples.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for e in classified:
                f.write(json.dumps(picked.get(key(e)) or {k: e[k] for k in brief}, ensure_ascii=False, sort_keys=True) + "\n")
        written["failure_examples.jsonl"] = sha256_file(out / "failure_examples.jsonl")
        write_text("failure_examples.md", failures_md(classified, examples, args.scope, note))
        counts = {name: dict(Counter(e["category"] for e in classified if e["contrast"] == name))
                  for name in dict.fromkeys(e["contrast"] for e in classified)}
        counts["_sampled"] = len(picked)
    report = {"schema": SCHEMA, "scope": args.scope, "scope_note": note, "spec_hash": summary["spec_hash"],
              "summary_sha256": sha256_file(args.summary),
              # keyed by path, not file name: per-task labels and per-shard results share file names
              "scored_sha256": {shown_path(p): sha256_file(p) for p in (args.scored or [])},
              "labels_sha256": {shown_path(p): sha256_file(p) for p in (args.labels or [])},
              "rows": scope_info, "failure_counts": counts, "outputs": written}
    dump_json(out / "report.json", report)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scope", choices=["validation", "final"], required=True)
    ap.add_argument("--summary", required=True, help="t3_v3_analysis.py output")
    ap.add_argument("--scored", nargs="*", help="scored rows, for the failure examples")
    ap.add_argument("--labels", nargs="*", help="labels files, for the gold answers in the failure examples")
    ap.add_argument("--spec", default=str(A.SPEC))
    ap.add_argument("--per-group", type=int, default=2, help="examples per (contrast, category, stratum/article)")
    ap.add_argument("--output", required=True)
    report = build(ap.parse_args())
    print(json.dumps({k: report[k] for k in ("scope", "scope_note", "failure_counts", "outputs")}, indent=1))


if __name__ == "__main__":
    main()
