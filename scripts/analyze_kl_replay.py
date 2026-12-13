"""Analysis and figures for a (merged) KL replay directory (scripts/run_kl_replay.py, scripts/merge_kl_replay.py).

Outputs in <replay>/analysis/ (or --out-dir):
  fig_kl_by_round.png      mean KL per eviction round after the first eviction (one panel per budget)
  fig_kl_within_round.png  mean KL by steps since the most recent eviction (spike / recovery profile)
  fig_paired_diff.png      per-problem difference in window-mean KL, compensation minus obcache
  fig_kl_vs_outcome.png    per-problem window-mean KL vs whether that method answered correctly in its own
                           sampled run (only with --accuracy)
  analysis.md / analysis.json  the numbers behind every figure (table view)

Averaging: every statistic is first averaged within a problem, then across problems (each problem weighs
the same, long outputs do not dominate). KL is in nats.

The outcome analysis links two different trajectories: KL is measured on Full's trajectory, correctness
comes from the method's own sampled run. It is a per-problem association, not a causal effect.

  python scripts/analyze_kl_replay.py results/q4b_kl_replay_r000-099 \
      --accuracy obcache_b1024=results/q4b_dev_sample_obcache_b1024_all30/records.jsonl,results/...
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_baselines import outcome as team_outcome  # noqa: E402  (stdlib-only module)

# Team outcomes (compare_baselines.OUTCOMES, incl. D's manual decisions) -> analysis groups.
GROUP = {"correct": "correct", "wrong_answer": "wrong", "truncated_no_answer": "truncated",
         "truncated_other": "truncated", "no_answer": "other", "other_review": "other"}

# Reference categorical palette (dataviz skill), fixed order: slot 1 obcache, slot 2 compensation, then C's methods.
COLORS = {"obcache": "#257de0", "beacon_validated": "#f47230", "recent": "#00b894", "beacon_always": "#6a4ce2"}
LABELS = {"obcache": "OBCache (eviction only)", "beacon_validated": "+ compensation (beacon_validated)",
          "recent": "+ compensation (recent)", "beacon_always": "+ compensation (beacon_always)"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
PHASE_BIN = 8  # steps per bin in the within-round profile


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax.title.set_color(TEXT)


def bootstrap_ci(values, stat=np.mean, reps=10000, seed=0):
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return None
    rng = np.random.default_rng(seed)
    s = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(reps)]
    return [float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))]


def fmt_ci(ci, digits=4):
    return "" if not ci else f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


def auc(high, low):
    """P(value in `high` > value in `low`), ties count half (Mann-Whitney AUC)."""
    high, low = np.asarray(high, float), np.asarray(low, float)
    if not len(high) or not len(low):
        return None
    diff = high[:, None] - low[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)


def load_accuracy(specs):
    """name=path[,path...] -> {name: {row: group}}; group in correct / wrong / truncated / other.

    Outcomes use the team rule (scripts/compare_baselines.outcome), so D's manual decisions in
    results/manual_reviews.json apply; they are matched by result directory name, so pass records.jsonl
    inside its original result directory. Only records whose method matches the variant
    (obcache_b512 -> obcache) are used, so files holding several methods can be passed as they are.
    """
    out = {}
    for spec in specs or []:
        name, paths = spec.split("=", 1)
        method = name.rsplit("_b", 1)[0]
        rows = {}
        for p in paths.split(","):
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["method"] != method:
                    continue
                r["_source"] = Path(p).parent.name
                o = GROUP[team_outcome(r)]
                if r["task"] in rows:
                    raise ValueError(f"{name}: row {r['task']} appears twice")
                rows[r["task"]] = o
        out[name] = rows
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("replay")
    parser.add_argument("--accuracy", nargs="*", help="variant=records.jsonl[,records.jsonl...] (method's own runs)")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    d = Path(args.replay)
    out = Path(args.out_dir) if args.out_dir else d / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((d / "config.json").read_text())
    records = sorted((json.loads(x) for x in (d / "records.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()),
                     key=lambda r: r["task"])
    window = config["window"]
    names = list(records[0]["variants"])
    meta = {n: records[0]["variants"][n] for n in names}
    budgets = sorted({m["decode_max"] for m in meta.values()})
    periods = {m["decode_max"]: m["decode_max"] - m["decode_min"] for m in meta.values()}
    steps = {r["task"]: np.load(d / "steps" / f"row_{r['task']:03d}.npz") for r in records}
    result = dict(replay=str(d), rows=len(records), row_ids=[r["task"] for r in records],
                  reference_exact=sum(r["reference"]["exact"] for r in records),
                  checks_passed=sum(r["checks_passed"] for r in records), by_round={}, within_round={},
                  paired={}, outcome={})

    # 1) KL per eviction round and 2) by steps since the latest eviction.
    for name in names:
        m = meta[name]
        dmax, period = m["decode_max"], m["decode_max"] - m["decode_min"]
        rounds = window // period
        per_row_round, per_row_phase = [], []
        for r in records:
            kl = steps[r["task"]]["kl"][:, names.index(name)]
            win = kl[dmax:dmax + window]
            rr = [win[k * period:(k + 1) * period].mean() if len(win) >= (k + 1) * period else np.nan for k in range(rounds)]
            per_row_round.append(rr)
            full_rounds = len(win) // period
            if full_rounds:
                per_row_phase.append(win[:full_rounds * period].reshape(full_rounds, period).mean(0))
        a = np.array(per_row_round)
        complete = a[~np.isnan(a).any(1)]  # rows long enough to cover every round: same rows in every round
        result["by_round"][name] = dict(period=period, mean=np.nanmean(a, 0).tolist(),
                                        rows=np.sum(~np.isnan(a), 0).tolist(),
                                        mean_complete_rows=complete.mean(0).tolist() if len(complete) else None,
                                        complete_rows=int(len(complete)))
        result["within_round"][name] = dict(period=period, mean=np.mean(per_row_phase, 0).tolist(), rows=len(per_row_phase))

    fig, axes = plt.subplots(1, len(budgets), figsize=(5.2 * len(budgets), 3.6), squeeze=False)
    for ax, b in zip(axes[0], budgets):
        for name in names:
            m = meta[name]
            if m["decode_max"] != b:
                continue
            br = result["by_round"][name]
            # Plot only rows covering every round, so each point averages the same problems.
            y = br["mean_complete_rows"] if br["complete_rows"] >= 5 else br["mean"]
            ax.plot(range(1, len(y) + 1), y, color=COLORS.get(m["method"], TEXT2), linewidth=2, marker="o", markersize=4,
                    label=LABELS.get(m["method"], m["method"]))
        period = periods[b]
        n_complete = min(result["by_round"][n]["complete_rows"] for n in names if meta[n]["decode_max"] == b)
        ax.set_title(f"budget {b}→{b - period}, evicts every {period} steps\n"
                     f"({n_complete if n_complete >= 5 else 'all'} problems that cover every round)", fontsize=10)
        ax.set_xlabel("eviction round after the first eviction")
        ax.set_ylabel("mean KL(Full ‖ method), nats")
        ax.set_ylim(bottom=0)
        style(ax)
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle("Next-token KL by eviction round (problem-weighted)", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "fig_kl_by_round.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(budgets), figsize=(5.2 * len(budgets), 3.6), squeeze=False)
    for ax, b in zip(axes[0], budgets):
        for name in names:
            m = meta[name]
            if m["decode_max"] != b:
                continue
            y = result["within_round"][name]["mean"]
            y = np.asarray(y)
            nb = len(y) // PHASE_BIN
            yb = y[:nb * PHASE_BIN].reshape(nb, PHASE_BIN).mean(1)
            ax.plot(np.arange(nb) * PHASE_BIN + (PHASE_BIN - 1) / 2, yb, color=COLORS.get(m["method"], TEXT2), linewidth=2,
                    marker="o", markersize=4, label=LABELS.get(m["method"], m["method"]))
        ax.set_title(f"budget {b}→{b - periods[b]} (means over {PHASE_BIN}-step bins)", fontsize=10)
        ax.set_xlabel("steps since the most recent eviction")
        ax.set_ylabel("mean KL(Full ‖ method), nats")
        ax.set_ylim(bottom=0)
        style(ax)
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.suptitle("KL right after an eviction vs later in the round", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(out / "fig_kl_within_round.png", dpi=200)
    plt.close(fig)

    # 3) Paired per-problem differences, each compensation variant minus obcache at the same budget.
    pairs = [(n, f"obcache_b{meta[n]['decode_max']}") for n in names
             if meta[n]["method"] != "obcache" and f"obcache_b{meta[n]['decode_max']}" in meta]
    for n, base in pairs:
        rows = [r for r in records if r["variants"][n]["window_steps"] > 0]
        entry = {}
        for key in ["mean_kl", "mean_delta_nll"]:
            diff = [r["variants"][n][key] - r["variants"][base][key] for r in rows]
            entry[key] = dict(mean_diff=float(np.mean(diff)), ci95=bootstrap_ci(diff), lower=int(sum(x < 0 for x in diff)),
                              higher=int(sum(x > 0 for x in diff)), rows=len(diff), per_row=dict(zip([r["task"] for r in rows], diff)))
        entry["mean_kl"]["relative"] = float(np.mean([r["variants"][n]["mean_kl"] for r in rows]) /
                                             np.mean([r["variants"][base]["mean_kl"] for r in rows]) - 1)
        result["paired"][f"{n} - {base}"] = entry
    if pairs:
        fig, ax = plt.subplots(figsize=(1.9 * len(pairs) + 2.6, 3.8))
        rng = np.random.default_rng(0)
        for i, (n, base) in enumerate(pairs):
            e = result["paired"][f"{n} - {base}"]["mean_kl"]
            y = np.array(list(e["per_row"].values()))
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(y)), y, s=22, color=COLORS.get(meta[n]["method"], TEXT2), alpha=0.6,
                       edgecolor="white", linewidth=0.6)
            ax.plot([i - 0.25, i + 0.25], [e["mean_diff"]] * 2, color=TEXT, linewidth=2)
            if e["ci95"]:
                ax.plot([i, i], e["ci95"], color=TEXT, linewidth=1.2)
            ax.annotate(f"mean {e['mean_diff']:+.5f}\nlower KL on {e['lower']}/{e['rows']}", (i + 0.3, e["mean_diff"]),
                        fontsize=8, color=TEXT2, va="center")
        ax.axhline(0, color=TEXT2, linewidth=1)
        ax.set_xticks(range(len(pairs)))
        ax.set_xticklabels([f"{meta[n]['method']}\n− obcache, {meta[n]['decode_max']}" for n, _ in pairs], fontsize=8)
        ax.set_xlim(-0.5, len(pairs) - 0.1)
        ax.set_ylabel("Δ window-mean KL per problem (nats)\n< 0: compensation closer to Full")
        ax.set_title("Compensation minus OBCache, per problem\n(thick: mean; thin: bootstrap 95% CI)", fontsize=10)
        style(ax)
        fig.tight_layout()
        fig.savefig(out / "fig_paired_diff.png", dpi=200)
        plt.close(fig)

    # 4) Window-mean KL vs the method's own end-to-end outcome.
    accuracy = load_accuracy(args.accuracy)
    shown = [n for n in names if n in accuracy]
    for n in shown:
        acc = accuracy[n]
        rows = [r for r in records if r["task"] in acc and r["variants"][n]["window_steps"] > 0]
        groups = {o: [r["variants"][n]["mean_kl"] for r in rows if acc[r["task"]] == o]
                  for o in ["correct", "wrong", "truncated", "other"]}
        not_correct = groups["wrong"] + groups["truncated"] + groups["other"]
        a = auc(not_correct, groups["correct"])
        ci = None
        if a is not None:
            labels = np.array([acc[r["task"]] != "correct" for r in rows])
            vals = np.array([r["variants"][n]["mean_kl"] for r in rows])
            rng = np.random.default_rng(0)
            boots = []
            for _ in range(5000):
                idx = rng.integers(0, len(rows), len(rows))
                x = auc(vals[idx][labels[idx]], vals[idx][~labels[idx]])
                if x is not None:
                    boots.append(x)
            ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))] if boots else None
        result["outcome"][n] = dict(rows=len(rows), missing_rows=sorted(set(r["task"] for r in records) - set(acc)),
                                    groups={o: dict(n=len(v), mean_kl=float(np.mean(v)) if v else None) for o, v in groups.items()},
                                    auc_not_correct_higher_kl=a, auc_ci95=ci)
    if shown:
        fig, ax = plt.subplots(figsize=(1.9 * len(shown) + 2.6, 3.8))
        rng = np.random.default_rng(1)
        for i, n in enumerate(shown):
            acc = accuracy[n]
            for j, ok in enumerate([True, False]):
                y = [r["variants"][n]["mean_kl"] for r in records if r["task"] in acc and (acc[r["task"]] == "correct") == ok
                     and r["variants"][n]["window_steps"] > 0]
                x = i + (j - 0.5) * 0.36 + rng.uniform(-0.08, 0.08, len(y))
                color = COLORS.get(meta[n]["method"], TEXT2)
                ax.scatter(x, y, s=22, facecolor=color if ok else "white", edgecolor=color, linewidth=1.2, alpha=0.8,
                           label=("correct" if ok else "not correct (wrong / truncated / under review)") if i == 0 else None)
                if y:
                    ax.plot([i + (j - 0.5) * 0.36 - 0.12, i + (j - 0.5) * 0.36 + 0.12], [np.mean(y)] * 2, color=TEXT, linewidth=2)
            o = result["outcome"][n]
            if o["auc_not_correct_higher_kl"] is not None:
                ax.annotate(f"AUC {o['auc_not_correct_higher_kl']:.2f}", (i, ax.get_ylim()[1]), fontsize=8, color=TEXT2,
                            ha="center", va="top")
        ax.set_xticks(range(len(shown)))
        ax.set_xlim(-0.6, len(shown) - 0.4)
        ax.set_xticklabels([f"{meta[n]['method']}\n{meta[n]['decode_max']}" for n in shown], fontsize=8)
        ax.set_ylabel("window-mean KL on Full's trajectory (nats)")
        ax.set_title("KL vs the method's own end-to-end outcome\n(left: correct, right: not correct; bar: group mean)", fontsize=10)
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
        style(ax)
        fig.tight_layout()
        fig.savefig(out / "fig_kl_vs_outcome.png", dpi=200)
        plt.close(fig)

    (out / "analysis.json").write_text(json.dumps(result, indent=2))
    lines = [f"# KL replay analysis: `{d}`", "",
             f"{len(records)} problems; reference re-sampling exact on {result['reference_exact']}; "
             f"all checks passed on {result['checks_passed']}. Window: {window} steps after each variant's first eviction. "
             "Statistics are averaged within each problem first, then across problems. KL in nats.", "",
             "## Window means", "", "| variant | KL | NLL increase | top-1 agreement | ms / step |", "|---|---:|---:|---:|---:|"]
    for n in names:
        v = [r["variants"][n] for r in records if r["variants"][n]["window_steps"] > 0]
        lines.append(f"| {n} | {np.mean([x['mean_kl'] for x in v]):.4f} | {np.mean([x['mean_delta_nll'] for x in v]):.4f} | "
                     f"{np.mean([x['top1_agree'] for x in v]):.3f} | {np.mean([x['ms_per_step'] for x in v]):.1f} |")
    lines.append(f"| full | 0 | 0 | 1 | {np.mean([r['full_ms_per_step'] for r in records]):.1f} |")
    if result["paired"]:
        lines += ["", "## Compensation minus obcache, per problem", "",
                  "| comparison | mean ΔKL | 95% CI | relative | lower / higher | mean Δ(NLL increase) | 95% CI |",
                  "|---|---:|---|---:|---|---:|---|"]
        for k, e in result["paired"].items():
            kl, nl = e["mean_kl"], e["mean_delta_nll"]
            lines.append(f"| {k} | {kl['mean_diff']:+.5f} | {fmt_ci(kl['ci95'])} | {kl['relative']:+.1%} | {kl['lower']} / {kl['higher']} | "
                         f"{nl['mean_diff']:+.5f} | {fmt_ci(nl['ci95'])} |")
    lines += ["", "## KL per eviction round", "",
              "Mean KL in round k (k = 1 is the first eviction period). 'complete' uses only problems long enough to "
              "cover every round (the figure); 'all' uses every problem that reaches round k, so later rounds average "
              "fewer, longer problems.", ""]
    for n in names:
        b = result["by_round"][n]
        if b["mean_complete_rows"]:
            lines.append(f"- {n} (period {b['period']}), complete ({b['complete_rows']} problems): "
                         + ", ".join(f"{x:.4f}" for x in b["mean_complete_rows"]))
        lines.append(f"- {n} (period {b['period']}), all (problems per round {b['rows']}): "
                     + ", ".join(f"{x:.4f}" for x in b["mean"]))
    if result["outcome"]:
        lines += ["", "## KL vs the method's own outcome", "",
                  "Association only: KL is measured on Full's trajectory, the outcome comes from the method's own sampled run.", "",
                  "| variant | rows | correct: n, mean KL | wrong | truncated | under review | AUC (not correct has higher KL) | 95% CI |",
                  "|---|---:|---|---|---|---|---:|---|"]
        for n, o in result["outcome"].items():
            g = o["groups"]
            fmt = lambda x: f"{x['n']}, {x['mean_kl']:.4f}" if x["n"] else "0"  # noqa: E731
            a = o["auc_not_correct_higher_kl"]
            lines.append(f"| {n} | {o['rows']} | {fmt(g['correct'])} | {fmt(g['wrong'])} | {fmt(g['truncated'])} | "
                         f"{fmt(g['other'])} | {'' if a is None else f'{a:.2f}'} | {fmt_ci(o['auc_ci95'], 2)} |")
    (out / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("figures:", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
