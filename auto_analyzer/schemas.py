"""Small input contracts and the report requested from the explanation model."""

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, StringConstraints,
    model_validator,
)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class InputModel(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True, allow_inf_nan=False)


class Scores(InputModel):
    mean: FiniteFloat | None = None
    ci_low: FiniteFloat | None = None
    ci_high: FiniteFloat | None = None


class AggregateMetric(InputModel):
    name: Text
    evaluator: Text
    scores: Scores
    optimization_metric: bool = False


class Evaluation(InputModel):
    metrics: list[AggregateMetric]


class Pattern(InputModel):
    rank: Annotated[StrictInt, Field(ge=1)] | None = None
    name: Text
    template_id: str | None = None
    evaluation: Evaluation
    settings: dict[str, Any]
    duration_seconds: Annotated[FiniteFloat, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def check_settings(self):
        for key in ("chunking", "embedding", "retrieval", "generation", "agentic"):
            if key in self.settings and not isinstance(self.settings[key], dict):
                raise ValueError("Consumed settings sections must be JSON objects")
        return self


class Metric(InputModel):
    name: Text
    evaluator: Text
    score: FiniteFloat | None


class Context(InputModel):
    text: str
    document_key: str


class EvaluationRow(InputModel):
    question: Text
    correct_answers: list[str]
    answer: str
    answer_contexts: list[Context]
    metrics: list[Metric]
    conversation_id: str | None = None


class BenchmarkRow(InputModel):
    question: Text
    correct_answers: list[str]
    correct_answer_document_keys: list[str] = Field(default_factory=list)


class EvidenceRef(BaseModel):
    artifact_id: str
    pointer: str


class Artifact(BaseModel):
    id: str
    path: str
    sha256: str


class Example(BaseModel):
    id: str
    candidate: str
    record_index: int
    row: EvaluationRow
    evidence_ref: EvidenceRef
    gold_document_keys: list[str] | None = None
    benchmark_ref: EvidenceRef | None = None


class Fact(BaseModel):
    id: str
    category: str
    observation: str
    values: dict[str, Any] = Field(default_factory=dict)
    evidence_refs: list[EvidenceRef]


class MetricSummary(BaseModel):
    name: str
    evaluator: str
    mean: float | None
    recomputed_mean: float | None
    valid_count: int
    total_count: int
    ci_low: float | None
    ci_high: float | None


class CandidateSummary(BaseModel):
    name: str
    settings: dict[str, Any]
    objective_score: float | None
    example_count: int
    metrics: list[MetricSummary]
    duration_seconds: float | None


class RagasMetricResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    metric: Text
    example_id: Text
    candidate: Text
    score: FiniteFloat | None
    reason: str | None = None


class RagasMetricSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    metric: Text
    candidate: Text
    mean: FiniteFloat | None
    valid_count: StrictInt
    total_count: StrictInt
    exported_mean: FiniteFloat | None = None
    difference_from_exported: FiniteFloat | None = None


class RagasEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    source: Literal["opendatahub-io/ragas"]
    version: Text
    model: Text
    metrics: list[Text]
    sample_limit: StrictInt
    elapsed_seconds: Annotated[FiniteFloat, Field(ge=0)]
    results: list[RagasMetricResult]
    summaries: list[RagasMetricSummary] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class BenchmarkSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    question_count: StrictInt
    unique_question_count: StrictInt
    unique_question_reference_count: StrictInt
    duplicate_question_count: StrictInt
    duplicate_question_reference_count: StrictInt
    missing_reference_answer_count: StrictInt
    missing_gold_document_key_count: StrictInt
    single_reference_answer_count: StrictInt
    repeated_reference_answer_count: StrictInt
    reference_answer_count_min: StrictInt
    reference_answer_count_max: StrictInt
    reference_answer_count_mean: Annotated[FiniteFloat, Field(ge=0)]
    reference_character_min: StrictInt
    reference_character_mean: Annotated[FiniteFloat, Field(ge=0)]
    unique_gold_document_key_count: StrictInt
    discovered_document_count: StrictInt = 0
    benchmark_covered_document_count: StrictInt = 0
    uncovered_document_count: StrictInt = 0
    uncovered_document_keys: list[str] = Field(default_factory=list)
    quality_flags: list[str] = Field(default_factory=list)


class BenchmarkQuestionAudit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    question: Text
    question_word_count: StrictInt
    reference_answer_count: StrictInt
    reference_character_count: StrictInt
    gold_document_keys: list[str] = Field(default_factory=list)
    candidate_scores: dict[str, FiniteFloat | None] = Field(default_factory=dict)
    mean_score: FiniteFloat | None
    minimum_score: FiniteFloat | None
    maximum_score: FiniteFloat | None
    score_spread: FiniteFloat | None
    is_low_complexity: bool
    issues: list[str] = Field(default_factory=list)


class BenchmarkRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    area: Literal["dataset_size", "question_complexity", "references", "coverage", "evaluation"]
    title: Text
    rationale: Text
    action: Text
    success_measure: Text


class BenchmarkAudit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    dataset_profile: Text
    question_audits: list[BenchmarkQuestionAudit] = Field(default_factory=list)
    low_complexity_question_count: StrictInt = 0
    weak_reference_question_count: StrictInt = 0
    low_score_question_count: StrictInt = 0
    non_discriminating_question_count: StrictInt = 0
    recommendations: list[BenchmarkRecommendation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class RunFacts(BaseModel):
    schema_version: str = "1"
    artifact_root: str
    run_id: str | None = None
    objective: str | None = None
    objective_evaluator: str | None = None
    objective_direction: str | None = None
    candidates: list[CandidateSummary]
    facts: list[Fact]
    examples: list[Example]
    total_examples: int
    artifacts: list[Artifact]
    allowed_parameters: dict[str, list[int]]
    limitations: list[str]
    ragas: RagasEvaluation | None = None
    benchmark: BenchmarkSummary | None = None
    benchmark_audit: BenchmarkAudit | None = None


class MetricComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    candidate: Text
    metric: Text
    evaluator: Text
    baseline_score: FiniteFloat | None
    comparison_score: FiniteFloat | None
    delta: FiniteFloat | None


class SettingDifference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    candidate: Text
    setting_path: Text
    baseline_value: Any
    comparison_value: Any


class CandidateComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    name: Text
    baseline_objective_score: FiniteFloat | None
    comparison_objective_score: FiniteFloat | None
    objective_delta: FiniteFloat | None
    metrics: list[MetricComparison] = Field(default_factory=list)
    setting_differences: list[SettingDifference] = Field(default_factory=list)


class BenchmarkComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    baseline_path: str | None
    comparison_path: str | None
    baseline_available: bool = True
    comparison_available: bool = True
    baseline_sha256: str | None
    comparison_sha256: str | None
    changed: bool
    baseline_question_count: StrictInt
    comparison_question_count: StrictInt
    common_pair_count: StrictInt
    baseline_only_pair_count: StrictInt
    comparison_only_pair_count: StrictInt
    baseline_quality_flags: list[str] = Field(default_factory=list)
    comparison_quality_flags: list[str] = Field(default_factory=list)


class ComparisonRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    area: Literal["benchmark", "experiment_setting", "evaluation", "evidence"]
    title: Text
    rationale: Text
    validation_plan: Text
    success_measure: Text


class RunComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: str = "1"
    baseline_root: Text
    comparison_root: Text
    baseline_run_id: str | None = None
    comparison_run_id: str | None = None
    objective: str | None = None
    objective_evaluator: str | None = None
    candidates: list[CandidateComparison] = Field(default_factory=list)
    baseline_only_candidates: list[str] = Field(default_factory=list)
    comparison_only_candidates: list[str] = Field(default_factory=list)
    benchmark: BenchmarkComparison | None = None
    recommendations: list[ComparisonRecommendation] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class OutputModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Finding(OutputModel):
    title: Text
    observation: Text
    hypothesis: Text | None
    refs: Annotated[list[Text], Field(min_length=1, max_length=8)]


class Recommendation(OutputModel):
    title: Text
    action: Literal["compare_parameter", "review_evaluation", "gather_evidence", "improve_benchmark"]
    rationale: Text
    refs: Annotated[list[Text], Field(min_length=1, max_length=8)]
    candidate: Text | None
    parameter: Literal["chunk_size", "chunk_overlap", "number_of_chunks"] | None
    values: Annotated[list[StrictInt], Field(max_length=3)]
    validation_plan: Text
    success_measure: Text
    tradeoffs: Text

    @model_validator(mode="after")
    def check_change(self):
        if self.action == "compare_parameter":
            if not self.candidate or not self.parameter or len(set(self.values)) < 2:
                raise ValueError("A parameter comparison needs a candidate, parameter, and two distinct values")
        elif self.candidate is not None or self.parameter is not None or self.values:
            raise ValueError("Review/evidence actions must use null candidate/parameter and empty values")
        return self


class Analysis(OutputModel):
    what_worked: Annotated[list[Finding], Field(min_length=1, max_length=1)]
    needs_attention: Annotated[list[Finding], Field(min_length=1, max_length=1)]
    next_experiments: Annotated[list[Recommendation], Field(min_length=1, max_length=1)]
    limitations: Annotated[list[Text], Field(min_length=1, max_length=8)]
