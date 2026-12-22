from components.optimizer.stage_reports import analysis_html, post_analysis_html


def test_original_report_uses_saved_scores_and_marks_missing_samples(analysis_data):
    board = [{"pattern": "A", "score": 0.85, "rank": 1, "tools": ["select-evidence"]},
             {"pattern": "B", "score": None, "rank": None, "unavailable": "No eligible collection"}]
    first = {"plan": {"objective": "faithfulness", "development_questions": 25},
             "experiment_winner": "A", "leaderboard": board}
    diagnosis = {"sampling": "One weak answer per scorable pattern.", "ragas": {"results": [
        {"candidate": "A", "metric": "context_recall", "score": 0.4, "reason": "<script>bad()</script>"},
        {"candidate": "A", "metric": "faithfulness", "score": None}]}}
    fallback = analysis_html(first, diagnosis)
    assert all(value in fallback for value in ("Strongest sampled signal", "0.8500", "0.4000", "No scorable sample",
                                               "Unscored", "select-evidence", "No eligible collection"))
    assert "<script>" not in fallback and "&lt;script&gt;" in fallback
    explained = analysis_html(first, dict(diagnosis, analysis=analysis_data))
    assert all(value in explained for value in ("What worked", "Limited evidence", "Compare chunk sizes", "128, 512"))


def test_trial_report_shows_observed_outcomes_and_confirmation():
    trial = {"name": "trial-1", "parent": "B", "change": {"action": "prompt", "field": "prompts.system_message",
                                                          "new": "<embed>", "why": "Passages contain the answer."}}
    pair = {"baseline": {"overall_score": .8}, "candidate": {"overall_score": .75},
            "delta": {"overall_score": -.05}, "cases": [{}], "losses": 1}
    report = {"plan": {"objective": "overall_score", "pattern": "B"}, "experiment_winner": "A",
              "status": "Retained original", "stop_reason": "Out of trials", "validation_source": "experiment_test_data",
              "trials": [trial, dict(trial, name="trial-2", skipped="Missing index")],
              "comparisons": {"development-trial-1": pair, "validation-trial-1": pair},
              "validation_vs_experiment_winner": pair}
    result = post_analysis_html(report, "A")
    assert all(s in result for s in ("Confirmation against original winner A", "-0.0500", "loss",
                                     "Missing index", "Out of trials", "Passages contain the answer.",
                                     "against parent", "Returned kit</dt><dd>A", "&lt;embed&gt;"))
    assert "<embed>" not in result
    empty = post_analysis_html(dict(report, trials=[], comparisons={}), "A")
    assert "The agent ran no trials." in empty and "What moved the score" not in empty
