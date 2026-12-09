"""Merge results_{A,B,C}.csv into results_all.csv and write the report's LaTeX tables.

Owner: A (Data + Evaluation).

    python scripts/merge_results.py            # after all runs and notebooks 01/04/07/09

Reads (missing files are skipped with a warning):
    results/results_{A,B,C}.csv, results/data_stats.csv, results/ablations_table.csv,
    results/ablations_mcnemar.csv, results/error_A_by_size.csv, results/error_A_confusion.csv
Writes:
    results/results_all.csv
    results/tables/tab_data.tex, tab_main.tex, tab_ablation.tex, tab_error_size.tex, tab_error_type.tex
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root
from src.data import load_config                                 # noqa: E402

CSV_COLUMNS = ["method", "subtask", "n", "acc", "f1", "auroc", "mask_hit", "avg_vlm_calls", "seed"]
NAMES = {   # method id -> name in the report
    "blind": "Blind (text only)",
    "single_pass": "Single-pass VLM",
    "agent_never_b3": "Agent, heatmap never",
    "agent_always_b3": "Agent, heatmap always (no gate)",
    "agent_gated_b3": "Agent, gated (ours)",
    "agent_gated_b1": "Agent, gated, budget 1",
    "agent_gated_b3_noref": "Agent, gated, no reference",
}
SUB = {"Anomaly Detection": "AD", "Defect Localization": "DL", "all": "All"}


def read(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    print(f"[merge] skip (missing): {path}")
    return None


def fmt(v, digits=3):
    return "--" if pd.isna(v) else f"{v:.{digits}f}"


def write_table(path: Path, header: list[str], rows: list[list[str]], caption: str, label: str,
                align: str | None = None) -> None:
    """Minimal booktabs table; a placeholder row if there is no data yet."""
    align = align or "l" + "c" * (len(header) - 1)
    if not rows:
        rows = [["\\textit{results pending}"] + [""] * (len(header) - 1)]
    body = "\n".join("    " + " & ".join(r) + r" \\" for r in rows)
    path.write_text(
        "\\begin{table}[t]\n  \\centering\n  \\small\n"
        f"  \\begin{{tabular}}{{{align}}}\n    \\toprule\n"
        f"    {' & '.join(header)} \\\\\n    \\midrule\n{body}\n    \\bottomrule\n"
        f"  \\end{{tabular}}\n  \\caption{{{caption}}}\n  \\label{{{label}}}\n\\end{{table}}\n")
    print(f"[merge] wrote {path}")


def main():
    cfg = load_config()
    res = Path(cfg["paths"]["results"])
    tab = res / "tables"
    tab.mkdir(parents=True, exist_ok=True)

    # ---- 1. results_all.csv
    parts = []
    for owner in "ABC":
        d = read(res / f"results_{owner}.csv")
        if d is None:
            continue
        missing = [c for c in CSV_COLUMNS if c not in d.columns]
        if missing:
            print(f"[merge] WARNING results_{owner}.csv lacks contract columns {missing}; filled empty")
        d = d.reindex(columns=CSV_COLUMNS)
        d.insert(0, "source", owner)
        parts.append(d)
    if parts:
        allr = pd.concat(parts, ignore_index=True).drop_duplicates()
        allr.to_csv(res / "results_all.csv", index=False)
        print(f"[merge] wrote {res / 'results_all.csv'} ({len(allr)} rows)")
    else:
        allr = pd.DataFrame(columns=["source"] + CSV_COLUMNS)

    # ---- 2. Data table (from 01_data_check_A)
    rows = []
    st = read(res / "data_stats.csv")
    if st is not None:
        q = st[st["stat"] == "questions"].pivot_table(index=["cls", "subtask"], columns="split",
                                                       values="value", aggfunc="sum")
        for (cls, sub), r in q.iterrows():
            rows.append([cls, SUB.get(sub, sub), fmt(r.get("test"), 0), fmt(r.get("val"), 0)])
        if len(q):
            rows.append(["\\textbf{Total}", "", fmt(q.get("test", pd.Series()).sum(), 0),
                         fmt(q.get("val", pd.Series()).sum(), 0)])
    write_table(tab / "tab_data.tex", ["Category", "Subtask", "Test", "Val"], rows,
                "Evaluation subset: questions per VisA category and subtask (image-disjoint test/val split, seed 42).",
                "tab:data")

    # ---- 3. Main results (A's runs, seed 42)
    rows = []
    a = allr[(allr["source"] == "A") & (allr["seed"].astype(str) == "42")]
    for m in NAMES:
        g = a[a["method"] == m].set_index("subtask")
        if g.empty:
            continue
        get = lambda s, c: g[c].get(s) if s in g.index else float("nan")
        rows.append([NAMES[m], fmt(get("Anomaly Detection", "acc")), fmt(get("Defect Localization", "acc")),
                     fmt(get("all", "acc")), fmt(get("Anomaly Detection", "auroc")),
                     fmt(get("all", "mask_hit")), fmt(get("all", "avg_vlm_calls"), 2)])
    write_table(tab / "tab_main.tex",
                ["Method", "AD acc", "DL acc", "All acc", "AD AUROC$^\\dagger$", "Mask hit", "VLM calls"], rows,
                "Main results on the test subset. AD = anomaly discrimination, DL = defect localization. "
                "$^\\dagger$AUROC from hard yes/no predictions equals balanced accuracy.", "tab:main")

    # ---- 4. Ablations (from 07_ablations_A)
    rows = []
    ab = read(res / "ablations_table.csv")
    mc = read(res / "ablations_mcnemar.csv")
    if ab is not None:
        ab = ab[(ab["seed"] == 42) & (ab["subtask"] == "all")].set_index("run")
        pv = mc[(mc["seed"] == 42) & (mc["subtask"] == "all")].set_index("run")["p_value"] if mc is not None else {}
        for m in NAMES:
            if m not in ab.index or m == "blind":
                continue
            r = ab.loc[m]
            delta = "--" if m == "agent_gated_b3" else f"{r['delta_pts']:+.1f}"
            p = "--" if m == "agent_gated_b3" or m not in pv else (
                "$<$0.001" if pv[m] < 0.001 else f"{pv[m]:.3f}")
            rows.append([NAMES[m], f"{r['acc']:.3f} [{r['ci_low']:.2f}, {r['ci_high']:.2f}]",
                         delta, p, fmt(r["avg_vlm_calls"], 2)])
    write_table(tab / "tab_ablation.tex",
                ["Run", "Acc [95\\% CI]", "$\\Delta$ vs.\\ ours (pts)", "McNemar $p$", "VLM calls"], rows,
                "Ablations: each run changes one setting of the gated agent. $p$: exact McNemar test "
                "against the gated agent on the same questions.", "tab:ablation")

    # ---- 5. Error analysis (from 09_error_analysis_A)
    rows = []
    es = read(res / "error_A_by_size.csv")
    if es is not None:
        w = es.pivot(index="method", columns="size_bin", values="acc")
        for m in NAMES:
            if m in w.index:
                rows.append([NAMES[m]] + [fmt(w.loc[m].get(b)) for b in ["small", "medium", "large"]])
    write_table(tab / "tab_error_size.tex", ["Method", "Small", "Medium", "Large"], rows,
                "Accuracy on defective images by defect size (tertiles of mask area).", "tab:error_size")

    rows = []
    ec = read(res / "error_A_confusion.csv")
    if ec is not None:
        ec = ec.set_index("method")
        for m in NAMES:
            if m in ec.index:
                r = ec.loc[m]
                rows.append([NAMES[m], fmt(r["false_alarm_rate"]), fmt(r["miss_rate"]),
                             f"{int(r['FP'])} / {int(r['FN'])}"])
    write_table(tab / "tab_error_type.tex", ["Method", "False alarm rate", "Miss rate", "FP / FN"], rows,
                "Error type on anomaly discrimination: false alarms (normal called defective) "
                "and misses (defective called normal).", "tab:error_type")


if __name__ == "__main__":
    main()
