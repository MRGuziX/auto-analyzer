"""Select complementary single changes and finalists using paired benchmark results."""

from itertools import combinations

from . import agent_trials, source_kit


MIN_COMPLEMENTARY_GAIN = .01


def confirmation_candidates(eligible, objective, margin=.02):
    ordered = sorted(eligible, key=lambda name: -eligible[name][objective])
    if len(ordered) < 2:
        return ordered
    first, second = (eligible[name] for name in ordered[:2])
    disagreement = any(second[m] > first[m] for m in ("overall_score", "faithfulness")
                       if m in first and m in second and m != objective)
    return ordered[:2] if first[objective] - second[objective] <= margin + 1e-10 or disagreement else ordered[:1]


def _distinct_gain(first, second):
    return any(gain >= MIN_COMPLEMENTARY_GAIN and round(gain - second[q], 4) >= MIN_COMPLEMENTARY_GAIN
               for q, gain in first.items() if q in second)


def stack_options(parent, report):
    if not report.get("composite_promotion", True) or len(report["trials"]) not in (3, 4):
        return {}
    trials = []
    for t in report["trials"]:
        pair = report["comparisons"].get("development-" + t["name"], {})
        if t["parent"] == parent and pair.get("parent_gain") and t["change"].get("action") != agent_trials.STACK:
            trials.append((t, {c["question_id"]: c["delta"] for c in pair["cases"]}))
    offers = {}
    adapters = {*agent_trials.ADAPTER_TOOLS, source_kit.TRIAL}
    for (a, wins_a), (b, wins_b) in combinations(trials, 2):
        changes = [a["change"], b["change"]]
        fields = [c["field"] for c in changes]
        if (not _distinct_gain(wins_a, wins_b) or not _distinct_gain(wins_b, wins_a) or len(set(fields)) != 2
                or all(f.startswith("vector_store.") for f in fields)
                or all(c.get("action") in adapters for c in changes)):
            continue
        key = a["name"] + "+" + b["name"]
        offers[key] = changes
    return offers
