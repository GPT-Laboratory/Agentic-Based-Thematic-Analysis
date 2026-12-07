"""
Data models for the thematic-analysis pipeline.

Two families of models live here:

1. *LLM output schemas* (``*Output``) – what each agent must return. They are
   passed to CrewAI tasks via ``output_pydantic`` so every agent produces
   validated, structured data instead of free text.
2. *Record / state schemas* – what the pipeline stores. IDs are always assigned
   by the code (never by the LLM) so the audit trail
   segment -> code -> sub-category -> category is deterministic.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Input data
# --------------------------------------------------------------------------- #
class Segment(BaseModel):
    """One unit of analysis (an interview answer, a paragraph, a survey row…)."""

    segment_id: str
    text: str
    source: str = ""                      # file name
    participant_id: Optional[str] = None  # optional participant / case id
    metadata: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Agent 1 – Summarizer
# --------------------------------------------------------------------------- #
class SummaryOutput(BaseModel):
    summary: str = Field(
        ...,
        description="Faithful condensed summary of the segment (2-4 sentences), "
        "no interpretation beyond what the participant said.",
    )
    key_points: list[str] = Field(
        default_factory=list,
        description="The distinct meaningful points expressed in the segment.",
    )


# --------------------------------------------------------------------------- #
# Agent 2 – Open coder
# --------------------------------------------------------------------------- #
class OpenCodeItem(BaseModel):
    code: str = Field(
        ...,
        description="Short open code (max ~10 words) that condenses the meaning "
        "of the text into one line.",
    )
    description: str = Field(
        ..., description="One sentence explaining what the code captures."
    )
    supporting_quote: str = Field(
        ...,
        description="Verbatim excerpt copied exactly from the ORIGINAL segment "
        "text that supports the code.",
    )
    code_type: Literal["semantic", "latent"] = Field(
        "semantic",
        description="semantic = explicit surface meaning, latent = underlying "
        "assumption/idea (Braun & Clarke).",
    )


class CodingOutput(BaseModel):
    codes: list[OpenCodeItem] = Field(..., min_length=1)


# --------------------------------------------------------------------------- #
# Agent 2 (key-point mode) – Key point extractor
# --------------------------------------------------------------------------- #
class KeyPointItem(BaseModel):
    key_point: str = Field(
        ...,
        description="A passage copied EXACTLY, character for character, from the "
        "ORIGINAL segment text (no paraphrasing, no ellipses, no added or removed "
        "words). It is the main text that carries the core meaning.",
    )
    description: str = Field(
        ..., description="One sentence explaining what this key point expresses."
    )


class KeyPointOutput(BaseModel):
    key_points: list[KeyPointItem] = Field(..., min_length=1)


# --------------------------------------------------------------------------- #
# Agent 3 – Sub-category developer
# --------------------------------------------------------------------------- #
class SubCategoryItem(BaseModel):
    name: str = Field(
        ...,
        description="Short sub-category LABEL of 1-2 words (a noun or noun phrase, "
        "e.g. 'Isolation', 'Job security'). Never a sentence; the explanation "
        "belongs in 'definition'.",
    )
    definition: str = Field(
        ..., description="What unites the codes in this sub-category."
    )
    code_ids: list[str] = Field(
        ..., description="IDs of the codes (exactly as given) in this sub-category."
    )


class SubCategoryOutput(BaseModel):
    subcategories: list[SubCategoryItem]
    unassigned_code_ids: list[str] = Field(
        default_factory=list,
        description="Code IDs that genuinely fit no sub-category.",
    )


# --------------------------------------------------------------------------- #
# Agent 4 – Category developer
# --------------------------------------------------------------------------- #
class CategoryItem(BaseModel):
    name: str = Field(
        ...,
        description="Short category LABEL of 1-2 words (a noun or noun phrase, "
        "e.g. 'Autonomy', 'Social connection'). Never a sentence; the explanation "
        "belongs in 'definition' and 'narrative'.",
    )
    definition: str = Field(..., description="Scope and boundaries of the category.")
    subcategory_ids: list[str] = Field(
        ..., description="IDs of the sub-categories (exactly as given)."
    )
    narrative: str = Field(
        ...,
        description="Analytic narrative (3-6 sentences) explaining the pattern "
        "and how it answers the research question.",
    )


class CategoryOutput(BaseModel):
    categories: list[CategoryItem]
    unassigned_subcategory_ids: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Records stored by the pipeline (IDs assigned by code)
# --------------------------------------------------------------------------- #
class SummaryRecord(BaseModel):
    segment_id: str
    summary: str
    key_points: list[str] = Field(default_factory=list)


class CodeRecord(BaseModel):
    """One analytic unit: an open code (open-code mode) or a key point (key-point mode).

    ``supporting_quote`` always holds the verbatim passage from the input: the
    evidence for an open code, or the key point itself in key-point mode.
    """
    code_id: str
    segment_id: str
    code: str = ""                       # empty in key-point mode
    description: str = ""
    supporting_quote: str = ""           # verbatim passage (= key point)
    code_type: str = "semantic"
    quote_verified: bool = False
    quote_match_score: float = 0.0
    unit: str = "open_code"              # "open_code" | "key_point"
    key_point_status: str = ""           # exact | repaired | not_found  (key-point mode)
    key_point_model_output: str = ""     # what the model returned, if it had to be repaired

    def unit_text(self) -> str:
        """Text that represents this unit in grouping and output."""
        return self.supporting_quote if self.unit == "key_point" else self.code


class SubCategoryRecord(BaseModel):
    subcategory_id: str
    name: str
    definition: str
    code_ids: list[str]
    batch: int = 0


class CategoryRecord(BaseModel):
    category_id: str
    name: str
    definition: str
    subcategory_ids: list[str]
    narrative: str


class SegmentFailure(BaseModel):
    segment_id: str
    stage: str
    error: str


class UsageStats(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    successful_requests: int = 0

    def add(self, metrics: Any) -> None:
        """Accumulate a CrewAI ``UsageMetrics`` object (or dict)."""
        if metrics is None:
            return
        get = metrics.get if isinstance(metrics, dict) else lambda k, d=0: getattr(metrics, k, d)
        self.prompt_tokens += int(get("prompt_tokens", 0) or 0)
        self.completion_tokens += int(get("completion_tokens", 0) or 0)
        self.total_tokens += int(get("total_tokens", 0) or 0)
        self.successful_requests += int(get("successful_requests", 0) or 0)


# --------------------------------------------------------------------------- #
# Run configuration
# --------------------------------------------------------------------------- #
class RunConfig(BaseModel):
    model_id: str = "openai/gpt-5.6-sol"          # OpenRouter model slug
    model_label: str = ""
    temperature: float = 0.0
    max_tokens: Optional[int] = 16000
    seed: Optional[int] = 42
    transport: Literal["litellm", "openai_compatible"] = "litellm"

    # What Agent 2 produces and Agent 3 groups:
    #   open_code: a short researcher-style label (plus a verbatim supporting quote)
    #   key_point: a verbatim passage copied exactly from the input (meaning unit)
    coding_unit: Literal["open_code", "key_point"] = "open_code"
    use_summarizer: bool = True                    # run Agent 1 (Summarizer)
    output_columns: list[str] = Field(default_factory=lambda: [
        "summary", "open_code", "subcategory", "category"])

    research_question: str = "What are the main experiences expressed by participants?"
    study_context: str = ""                        # optional background for agents
    output_language: str = "English"

    coding_mode: Literal["single", "multiple"] = "single"
    max_codes_per_segment: int = 3
    use_tools: bool = True                         # quote-verifier tool for coder
    target_categories: str = "3-7"
    max_label_words: int = 2                       # words allowed in sub-category / category names
    code_batch_size: int = 800                     # codes per sub-categorization call
    reassign_unassigned: bool = True               # second pass for leftover codes
    max_concurrency: int = 1                       # parallel segment workers
    max_retries: int = 3
    verbose: bool = False
    verify_model: bool = True                      # check model id + record served model before a run

    runs_dir: str = "runs"
    resume_run_id: Optional[str] = None


class RunMeta(BaseModel):
    run_id: str
    started_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: Optional[str] = None
    status: str = "running"
    dataset_sha256: str = ""
    n_segments: int = 0
    software: dict[str, str] = Field(default_factory=dict)
