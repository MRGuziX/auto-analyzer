"""Render the two dashboard reports from recorded evidence, without model calls."""

from html import escape
import json
from pathlib import Path


def text(value):
    return escape(str(value))


def score(value, *, signed=False):
    if value is None:
        return "Unscored"
    return format(value, "+.4f" if signed else ".4f")


def setting(value):
    if value is None:
        return "Previous value unrecorded"
    return text(json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value)


def page(title, introduction, stats, sections):
    css = Path(__file__).with_suffix(".css").read_text(encoding="utf-8")
    counts = "".join(f"<div><dt>{text(label)}</dt><dd>{text(value)}</dd></div>" for label, value in stats)
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">'
            f"<title>{text(title)}</title><style>{css}</style></head><body><main>"
            f"<header><h1>{text(title)}</h1><p>{text(introduction)}</p><dl>{counts}</dl></header>"
            f"{''.join(sections)}</main></body></html>")


def section(title, content):
    return f"<section><h2>{text(title)}</h2>{content}</section>"


def chart_row(label, value, *, extent=None, color=""):
    # Paired differences share a symmetric scale with zero at the midpoint.
    left = width = 0
    if value is not None:
        if extent is None:
            width = 100 * min(1, max(0, value))
        else:
            width = 50 * abs(value) / extent
            left = 50 - width if value < 0 else 50
            color = "loss" if value < 0 else ""
    midline = " split" if extent is not None else ""
    return (f'<div class="row"><span>{text(label)}</span><span aria-hidden="true" class="track{midline}">'
            f'<span class="bar {color}" style="width:{width:.3f}%;left:{left:.3f}%"></span></span>'
            f'<output>{score(value, signed=extent is not None)}</output></div>')


def analysis_html(report, diagnosis):
    board = report["leaderboard"]
    objective = report["plan"]["objective"]
    winner = report["experiment_winner"]
    ragas = diagnosis["ragas"]
    sections = [section("Original leaderboard", '<figure>' + "".join(
        chart_row(row["pattern"], row["score"]) for row in sorted(board, key=lambda r: r["rank"] or float("inf"))
    ) + f"<figcaption>Archived {text(objective)} scores from the experiment. Higher is better.</figcaption></figure>")]

    cards = []
    for row in board:
        name = row["pattern"]
        checks = [item for item in ragas["results"] if item["candidate"] == name]
        rows = "".join(chart_row(item["metric"].replace("_", " "), item["score"],
                                 color="recall" if item["metric"] == "context_recall" else "") for item in checks)
        reasons = "".join(f'<p><b>{text(c["metric"].replace("_", " "))}</b> · {text(c["reason"])}</p>'
                          for c in checks if c.get("reason"))
        if reasons:
            rows += f"<details><summary>Judge observations</summary>{reasons}</details>"
        availability = row.get("unavailable") or ", ".join(row.get("tools", []))
        tools = (f"<details><summary>Trial options for this pattern</summary><p>{text(availability)}</p></details>"
                 if availability else "")
        cards.append(f"<article><h3>{text(name)}</h3>{rows or '<p>No scorable sample.</p>'}{tools}</article>")
    sections.append(section("Where retrieval and answers break down",
                            f'<p>{text(diagnosis["sampling"])} Faithfulness measures support for the answer. '
                            'Context recall measures coverage of the reference answer by the retrieved passages.</p>'
                            f'<div class="cards">{"".join(cards)}</div>'))

    fields = diagnosis.get("config_facts", {})
    if fields:
        rows = "".join(f"<tr><th>{text(field)}</th><td>{text(' · '.join(f'{k} = {v}' for k, v in item['values'].items()))}</td></tr>"
                       for field, item in fields.items())
        sections.append(section("Exported configuration by pattern", f"<div class='scroller'><table>{rows}</table></div>"))
    stages = diagnosis.get("upstream_stages")
    if stages is not None:
        entries = [f"<p><b>{text(component)}</b> · {text(', '.join(f'{k}: {v}' for k, v in values.items()))}</p>"
                   for component, values in stages.items()]
        sections.append(section("Upstream execution", "".join(entries) or "<p>This export supplied no upstream stage records.</p>"))
    evidence = dict(diagnosis.get("evidence_location", {}), **report.get("evidence_location", {}))
    if evidence:
        cards = []
        for parent, item in evidence.items():
            summary = item["summary"]
            counts = summary["missing_reference_spans"]
            probe_error = report.get("probe_errors", {}).get(parent)
            probe_note = f"<p>Wider retrieval unavailable · {text(probe_error)}</p>" if probe_error else ""
            affected = summary.get("questions_by_location", {})
            ignored = summary.get("low_specificity_spans")
            specificity = f" · {text(ignored)} low-specificity spans excluded" if ignored is not None else ""
            labels = {"reader": "Reached the reader", "compression": "Lost during observed compression",
                      "ranking": "At ranks k+1 through 30", "source_only": "Only in extracted source",
                      "no_corpus_match": "No wording match in complete corpus", "unknown": "Insufficient telemetry"}
            cards.append(f"<article><h3>{text(parent)}</h3><p>{text(summary['questions'])} questions · "
                         f"{text(summary['compression_observed'])} observed compression fallbacks · "
                         f"{text(summary['possible_paraphrases'])} possible paraphrases for review{specificity}</p><dl>" +
                         "".join(f"<dt>{text(label)}</dt><dd>{text(counts.get(k, 0))} spans · {text(affected.get(k, 0))} questions</dd>" for k, label in labels.items())
                         + f"</dl>{probe_note}</article>")
        sections.append(section("Where missing reference wording appears", "<p>Counts are normalized reference spans "
                                "missing from answers. Repeated wording alone cannot establish support. A lexical miss can be a paraphrase. Wider retrieval is a fresh probe "
                                "of the exported collection.</p><div class='cards'>" + "".join(cards) + "</div>"))
    narrative = diagnosis.get("analysis") or {}
    readings = []
    for title, field in [("What worked", "what_worked"), ("What needs attention", "needs_attention"),
                         ("What to try next", "next_experiments")]:
        items = []
        for item in narrative.get(field, []):
            items.append(f'<p><b>{text(item["title"])}</b></p>')
            if item.get("parameter"):
                values = ", ".join(str(v) for v in item["values"])
                items.append(f'<p>{text(item["candidate"])} · {text(item["parameter"])} · {text(values)}</p>')
            for key in ("observation", "hypothesis", "rationale", "validation_plan", "success_measure"):
                if item.get(key):
                    label = {"hypothesis": "Hypothesis · ", "validation_plan": "Test · ",
                             "success_measure": "Success measure · "}.get(key, "")
                    items.append(f"<p>{label}{text(item[key])}</p>")
            if item.get("refs"):
                items.append(f'<small>Evidence · {text(", ".join(item["refs"]))}</small>')
        if items:
            readings.append(f'<article><h3>{title}</h3>{"".join(items)}</article>')
    if readings:
        sections.append(section("Reading the evidence", f'<div class="cards">{"".join(readings)}</div>'))
    else:
        valid = [c for c in ragas["results"] if c["score"] is not None]
        signals = []
        if valid:
            for label, pick in (("Strongest sampled signal", max), ("Weakest sampled signal", min)):
                check = pick(valid, key=lambda item: item["score"])
                signals.append(f'<p><b>{label}</b> · {text(check["candidate"])} scored {score(check["score"])} '
                               f'on {text(check["metric"].replace("_", " "))}.</p>')
        signals.append("<p>When context recall is low, test whether a retrieval change brings missing support "
                       "into the passages. When passages cover the reference but faithfulness is low, test a reader "
                       "or prompt change. Compare each candidate with its parent on the full benchmark.</p>")
        sections.append(section("Reading the evidence", "".join(signals)))

    notes = [*ragas.get("diagnostics", []), *ragas.get("limitations", []), *narrative.get("limitations", [])]
    if notes:
        sections.append(section("Limits of this diagnosis", "".join(f"<p>{text(n)}</p>" for n in dict.fromkeys(notes))))
    return page("Auto-analysis", "The experiment leaderboard and the Ragas evidence supplied to the sandbox agent.",
                [("Original winner", winner), ("Patterns", len(board)),
                 ("Experiment questions", report["plan"]["development_questions"])], sections)


def paired_details(label, pair, objective):
    before, after = pair["baseline"], pair["candidate"]
    rows = []
    for metric in dict.fromkeys([objective, *before, *after]):
        a, b = before.get(metric), after.get(metric)
        delta = None if a is None or b is None else b - a
        rows.append(f"<tr><th scope='row'>{text(metric)}</th><td>{score(a)}</td><td>{score(b)}</td>"
                    f"<td>{score(delta, signed=True)}</td></tr>")
    counts = [f'{pair[k]} {k}' for k in ("wins", "ties", "losses") if k in pair]
    time = pair.get("generation_seconds", {})
    for key in ("baseline", "candidate"):
        if time.get(key) is not None:
            counts.append(f"{key} generation {time[key]} s")
    cost = pair.get("passage_tool_usage", {})
    if "model_calls" in cost:
        counts.append(f"{cost['model_calls']} extra reader calls")
    usage = pair.get("generation_usage", {})
    for key, data in usage.items():
        if data:
            counts.append(f"{key}: {data['chat_calls']} successful chat calls; {data['input_tokens']} input and "
                          f"{data['output_tokens']} output tokens across {data['metered_calls']} metered calls")
    cases = "".join(f"<tr><td>{text(c.get('question', c.get('question_id', '')))}</td>"
                    f"<td>{score(c['delta'], signed=True)}</td></tr>" for c in pair["cases"] if "delta" in c)
    questions = (f"<details><summary>Per-question objective changes</summary><table><tbody>{cases}</tbody></table></details>"
                 if cases else "")
    return (f"<details><summary>{text(label)} · {len(pair['cases'])} questions</summary>"
            '<div class="scroller"><table><thead><tr><th>Metric</th><th>Baseline</th><th>Trial</th>'
            f'<th>Change</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            f'<small>{text(" · ".join(counts))}</small>{questions}</details>')


def post_analysis_html(report, selected):
    plan = report["plan"]
    objective, trials, pairs = plan["objective"], report["trials"], report["comparisons"]
    winner = report.get("experiment_winner", plan["pattern"])
    sections = []
    measurements = []
    articles = []
    for trial in trials:
        name, change = trial["name"], trial["change"]
        tool = change.get("action") or change["field"]
        parent = trial.get("parent", plan["pattern"])
        parts = [f'<h3>{text(name)} · {text(tool)}</h3><p>Parent · <b>{text(parent)}</b></p>']
        for key, label in (("why", "Reason"), ("preserve_metric", "Metric to preserve")):
            if change.get(key):
                parts.append(f"<p><b>{label}</b> · {text(change[key])}</p>")
        if change.get("new") is not None:
            parts.append(f'<details><summary>Configuration change</summary><p>{text(change["field"])}'
                         f'</p><p>{setting(change.get("old"))} → {setting(change["new"])}</p></details>')
        if trial.get("skipped"):
            parts.append(f'<p><b>Skipped</b> · {text(trial["skipped"])}</p>')
        for split, label in (("development", "Development"), ("validation", "Confirmation")):
            pair = pairs.get(f"{split}-{name}")
            if pair is not None:
                delta = pair["delta"].get(objective)
                arm = name if name == tool else f"{name} · {tool}"
                measurements.append((f"{arm} · {label}", delta))
                parts.append(paired_details(label + " against parent", pair, objective))
                if pair.get("rejection_reason"):
                    parts.append(f"<p>{text(label)}: {text(pair['rejection_reason'])}</p>")
        validation = pairs.get(f"validation-{name}", {})
        gate = validation.get("vs_experiment_winner")
        legacy_single = "finalists" not in report and sum(k.startswith("validation-") for k in pairs) == 1
        if gate is None and validation and (name == report.get("selected") or legacy_single):
            gate = report.get("validation_vs_experiment_winner")
        if gate:
            parts.append(paired_details(f"Confirmation against original winner {winner}", gate, objective))
        articles.append('<article class="trial">' + "".join(parts) + "</article>")
    extent = max((abs(val) for _, val in measurements if val is not None), default=0) or 1
    if measurements:
        chart = "".join(chart_row(label, delta, extent=extent) for label, delta in measurements)
        sections.append(section("What moved the score", f'<figure>{chart}<figcaption>'
                                f'Change in {text(objective)} against each trial’s freshly scored parent. '
                                'Left of zero is a loss. Right is a gain.</figcaption></figure>'))
    sections.append(section("Trial history", "".join(articles) or "<p>The agent ran no trials.</p>"))
    decision = (f"<p>Kept the original winner, <b>{text(winner)}</b>.</p>" if selected == winner
                else f"<p>Returned <b>{text(selected)}</b> from parent <b>{text(plan['pattern'])}</b>.</p>")
    decision += f'<p>{text(report["status"])}</p>'
    evaluation = report.get("evaluation")
    if evaluation:
        serving = evaluation.get("serving_temperature")
        decision += (f"<p>Development and confirmation temperature · {text(evaluation['temperature'])}. "
                     f"Returned kit serving temperature · {text(serving if serving is not None else 'unrecorded')}. "
                     f"Requested seed · {text(evaluation['requested_seed'])}.</p>")
        passes = evaluation.get("seed_status_by_pass", {})
        if passes:
            rows = "".join(f"<li>{text(k)} · {text(status)}</li>" for k, status in passes.items())
            decision += f"<details><summary>MaaS seed observations by pass</summary><ul>{rows}</ul></details>"
        else:
            decision += "<p>MaaS seed acceptance was not recorded.</p>"
    if report.get("finalists"):
        decision += (f"<p>Confirmation shortlist · {text(', '.join(report['finalists']))}. "
                     "Eligible development runners-up within 0.02 or ahead on overall score or faithfulness "
                     "receive a second pass. The highest confirmed objective wins.</p>")
    if margin := report.get("confirmed_margin"):
        decision += (f"<p>{text(margin['winner'])} led {text(margin['runner_up'])} by "
                     f"{score(margin['objective_gap'])} on confirmed {text(objective)}. "
                     "Selection used the primary objective.</p>")
    for rejection in report.get("proposal_rejections", []):
        decision += f"<p>Proposal for slot {text(rejection['slot'])} rejected · {text(rejection['reason'])}</p>"
    if report.get("stop_reason"):
        decision += f'<p>Why trials stopped · {text(report["stop_reason"])}</p>'
    sections.append(section("Starter kit decision", decision))
    same_questions = report.get("validation_source") == "experiment_test_data"
    intro = ("Development and finalist confirmation use fresh answers to the same experiment questions."
             if same_questions else "Development and validation scores are shown for their recorded question sets.")
    return page("Post-analysis report", intro, [("Original winner", winner), ("Trials", len(trials)),
                ("Returned kit", selected)], sections)
