"""Rank comparable exported and generated patterns on the development benchmark."""

from collections import Counter
from html import escape

from .artifacts import example_key
from .improve import write_json


def write_leaderboard(output, bundle, facts, winner, report):
    benchmark = Counter(example_key(row) for row in bundle.benchmark)
    summaries = {row.name: row for row in facts.candidates}
    rows = []
    for candidate in bundle.candidates:
        name = candidate.pattern.name
        summary = summaries[name]
        comparable = (Counter(example_key(e.row) for e in candidate.examples) == benchmark
                      and all(e.benchmark_ref is not None for e in candidate.examples))
        rows.append({"pattern": name, "origin": "exported", "parent": None,
                     "score": summary.objective_score if comparable else None, "exported_score": summary.objective_score,
                     "metrics": {f"{m.evaluator}/{m.name}": m.mean for m in summary.metrics}})
    for trial in report.get("trials", []):
        name = trial["name"]
        result = report["comparisons"].get("development-" + name)
        if result:
            row = {"pattern": name, "origin": "generated", "parent": trial["parent"],
                   "score": result["candidate"][facts.objective], "metrics": result["candidate"],
                   "delta_vs_fresh_parent": result["delta"][facts.objective],
                   "config": f"patterns/{name}/agent_config.json", "change": trial["change"]}
            rows.append(row)
    rows.sort(key=lambda r: (r["score"] is None, -(r["score"] or 0), r["origin"] != "exported", r["pattern"]))
    for i, row in enumerate(rows):
        row["rank"] = i + 1 if row["score"] is not None else None
    validation = {k: v for k, v in report["comparisons"].items() if k.startswith("validation-")}
    selected = report.get("selected")
    parent = report.get("selected_parent", winner.pattern.name)
    fresh = report.get("fresh_parent_scores", {}).get(parent, report.get("fresh_baseline"))
    board = {"objective": facts.objective, "evaluator": facts.objective_evaluator, "split": "development",
             "run_id": bundle.run_id, "questions": len(bundle.benchmark), "patterns": rows, "validation": validation,
             "fresh_parent": fresh, "parent": parent, "experiment_winner": winner.pattern.name,
             "selected": winner.pattern.name if selected == "original" else selected, "status": report["status"]}
    write_json(output / "leaderboard.json", board)
    lines = ["<!doctype html><html lang=en><meta charset=utf-8><title>RAG pattern leaderboard</title>",
             "<h1>RAG pattern leaderboard</h1>", f"<p>{escape(report['status'])}</p>",
             f"<p>{len(bundle.benchmark)} development questions · {escape(str(facts.objective))}. "
             "Exported rows use saved scores. Generated rows use fresh evaluations. "
             "Promotion uses a paired fresh baseline and any separate validation results.</p>",
             "<table><thead><tr><th>Rank</th><th>Pattern</th><th>Origin</th><th>Parent</th>"
             "<th>Score</th><th>Delta vs fresh parent</th></tr></thead><tbody>"]
    for r in rows:
        cells = [r["rank"] or "—", r["pattern"], r["origin"], r["parent"] or "—",
                 f"{r['score']:.4f}" if r["score"] is not None else "unranked",
                 f"{r['delta_vs_fresh_parent']:+.4f}" if "delta_vs_fresh_parent" in r else "—"]
        lines.append("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in cells) + "</tr>")
    lines.append("</tbody></table>")
    if board["fresh_parent"]:
        lines.append(f"<p>Fresh {escape(parent)} · "
                     f"{board['fresh_parent'][facts.objective]:.4f}</p>")
    if board["selected"]:
        label = "Provisional candidate" if report.get("kit") == "provisional-starter_kit.zip" else "Returned pattern"
        lines.append(f"<p>{label} · {escape(board['selected'])}</p>")
    for name, result in validation.items():
        lines.append(f"<p>{escape(name)} · fresh validation delta {result['delta'][facts.objective]:+.4f}</p>")
    (output / "leaderboard.html").write_text("\n".join(lines) + "</html>\n")
