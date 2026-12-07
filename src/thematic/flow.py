"""
ThematicAnalysisFlow – the CrewAI Flow that orchestrates the four agents.

    prepare_run
        └─► open_coding            (CodingCrew per segment: Agent 1 Summarizer -> Agent 2 Open Coder)
              └─► develop_subcategories   (SubCategoryCrew: Agent 3, batched + reassignment pass)
                    └─► develop_categories      (CategoryCrew: Agent 4)
                          └─► validate_and_export  (audit trail + files)

All IDs are assigned by code; every LLM answer is validated against the IDs it
was given, and every quote is checked against the source text.
"""

from __future__ import annotations

import json
import platform
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Type

from crewai.flow.flow import Flow, listen, start
from pydantic import BaseModel, Field, PrivateAttr

from .crews import CategoryCrew, CodingCrew, SubCategoryCrew
from .data_loader import dataset_fingerprint
from .llm import build_llm, verify_model
from .schemas import (
    CategoryOutput, CategoryRecord, CodeRecord, CodingOutput, KeyPointOutput, RunConfig, RunMeta,
    Segment, SegmentFailure, SubCategoryOutput, SubCategoryRecord, SummaryOutput,
    SummaryRecord, UsageStats,
)
from .tools import exact_span, quote_match

ProgressCB = Callable[[str, int, int, str], None]
PKG_DIR = Path(__file__).parent


# --------------------------------------------------------------------------- #
# Flow state
# --------------------------------------------------------------------------- #
class TAState(BaseModel):
    run_id: str = ""
    run_dir: str = ""
    config: RunConfig = Field(default_factory=RunConfig)
    meta: dict[str, Any] = Field(default_factory=dict)
    segments: list[Segment] = Field(default_factory=list)
    summaries: list[SummaryRecord] = Field(default_factory=list)
    codes: list[CodeRecord] = Field(default_factory=list)
    subcategories: list[SubCategoryRecord] = Field(default_factory=list)
    categories: list[CategoryRecord] = Field(default_factory=list)
    unassigned_code_ids: list[str] = Field(default_factory=list)
    unassigned_subcategory_ids: list[str] = Field(default_factory=list)
    failures: list[SegmentFailure] = Field(default_factory=list)
    id_issues: list[dict[str, Any]] = Field(default_factory=list)  # hallucinated / duplicate ids
    usage: UsageStats = Field(default_factory=UsageStats)
    audit: dict[str, Any] = Field(default_factory=dict)
    segment_usage: dict[str, dict[str, int]] = Field(default_factory=dict)  # model requests/tokens per segment


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _parse(task_output: Any, model: Type[BaseModel]) -> BaseModel:
    """Get a validated pydantic object from a CrewAI TaskOutput."""
    if getattr(task_output, "pydantic", None) is not None:
        obj = task_output.pydantic
        return obj if isinstance(obj, model) else model.model_validate(obj.model_dump())
    if getattr(task_output, "json_dict", None):
        return model.model_validate(task_output.json_dict)
    raw = str(getattr(task_output, "raw", task_output))
    start_i, end_i = raw.find("{"), raw.rfind("}")
    if start_i == -1:
        raise ValueError(f"No JSON found in agent output: {raw[:300]}")
    return model.model_validate_json(raw[start_i:end_i + 1])


def _short(text: str, n: int = 140) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n - 1] + "…"


def _tidy_label(name: str) -> str:
    """Strip quotes / trailing punctuation the model sometimes adds to labels."""
    return name.strip().strip("\"'`*").rstrip(".:;,").strip()


def _software_versions() -> dict[str, str]:
    import importlib.metadata as md
    out = {"python": platform.python_version()}
    for pkg in ("crewai", "litellm", "pydantic", "openai"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return out


def _prompt_snapshot() -> dict[str, str]:
    """Copy of every agent/task prompt, stored with each run (reproducibility)."""
    snap = {}
    for p in sorted((PKG_DIR / "crews").glob("*/config/*.yaml")):
        snap[f"{p.parent.parent.name}/{p.name}"] = p.read_text(encoding="utf-8")
    return snap


# --------------------------------------------------------------------------- #
# Flow
# --------------------------------------------------------------------------- #
class ThematicAnalysisFlow(Flow[TAState]):
    _llm: Any = PrivateAttr(default=None)
    _api_key: Optional[str] = PrivateAttr(default=None)
    _progress: Optional[ProgressCB] = PrivateAttr(default=None)
    _lock: Any = PrivateAttr(default_factory=threading.Lock)
    _extra_meta: dict = PrivateAttr(default_factory=dict)

    # ---- wiring -------------------------------------------------------------
    def setup(self, api_key: Optional[str] = None, progress: Optional[ProgressCB] = None,
              llm: Any = None, extra_meta: Optional[dict] = None) -> "ThematicAnalysisFlow":
        self._extra_meta = extra_meta or {}
        self._api_key = api_key
        self._progress = progress
        self._llm = llm  # pass an LLM to override (used in tests)
        return self

    def _emit(self, stage: str, done: int, total: int, msg: str = "") -> None:
        if self._progress:
            try:
                self._progress(stage, done, total, msg)
            except Exception:
                pass

    @property
    def cfg(self) -> RunConfig:
        return self.state.config

    @property
    def run_path(self) -> Path:
        return Path(self.state.run_dir)

    def _base_inputs(self) -> dict[str, str]:
        c = self.cfg
        return {
            "research_question": c.research_question.strip() or "Not specified",
            "study_context": c.study_context.strip() or "Not specified",
            "output_language": c.output_language or "English",
            "max_label_words": str(c.max_label_words),
            "unit_plural": "key points" if c.coding_unit == "key_point" else "open codes",
            "unit_singular": "key point (verbatim passage)" if c.coding_unit == "key_point" else "code",
        }

    def _kickoff(self, crew_obj: Any, inputs: dict[str, Any], label: str):
        """Run a crew with retries + exponential back-off; track token usage."""
        last_err: Optional[Exception] = None
        for attempt in range(1, self.cfg.max_retries + 1):
            try:
                out = crew_obj.crew().kickoff(inputs=inputs)
                with self._lock:
                    self.state.usage.add(getattr(out, "token_usage", None))
                return out
            except Exception as e:  # network / rate-limit / parsing
                last_err = e
                time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"{label} failed after {self.cfg.max_retries} attempts: {last_err}")

    # ---- step 0 -------------------------------------------------------------
    @start()
    def prepare_run(self):
        c = self.cfg
        run_id = c.resume_run_id or (
            datetime.now().strftime("%Y%m%d-%H%M%S") + "_"
            + c.model_id.replace("/", "-") + "_" + uuid.uuid4().hex[:6])
        self.state.run_id = run_id
        self.state.run_dir = str(Path(c.runs_dir) / run_id)
        self.run_path.mkdir(parents=True, exist_ok=True)
        (self.run_path / "logs").mkdir(exist_ok=True)

        model_check: dict[str, Any] = {}
        if self._llm is None:
            if c.verify_model:   # confirm the exact model exists and is what answers
                model_check = verify_model(c.model_id, self._api_key)
            self._llm = build_llm(c.model_id, self._api_key, c.temperature,
                                  c.max_tokens, c.seed, c.transport)

        meta = RunMeta(run_id=run_id, dataset_sha256=dataset_fingerprint(self.state.segments),
                       n_segments=len(self.state.segments), software=_software_versions())
        self.state.meta = {**meta.model_dump(), **self._extra_meta, "model_check": model_check}
        (self.run_path / "run_config.json").write_text(json.dumps({
            "meta": self.state.meta,
            "config": c.model_dump(),
            "prompts": _prompt_snapshot(),
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        with open(self.run_path / "segments.jsonl", "w", encoding="utf-8") as f:
            for s in self.state.segments:
                f.write(s.model_dump_json() + "\n")
        self._emit("prepare", 1, 1, f"Run {run_id} prepared ({len(self.state.segments)} segments)")
        return run_id

    # ---- step 1+2: Agent 1 Summarizer -> Agent 2 Open coder ---------------
    @listen(prepare_run)
    def open_coding(self):
        c = self.cfg
        ckpt = self.run_path / "checkpoint_coding.jsonl"
        done_ids: set[str] = set()
        if ckpt.exists():  # resume support
            good_lines, bad = [], 0
            for line in ckpt.read_text(encoding="utf-8").split("\n"):  # not splitlines(): text may contain U+2028 etc.
                if not line.strip():
                    continue
                try:  # a line cut off by Ctrl+C / power loss is skipped; that input is coded again
                    rec = json.loads(line)
                    if rec["segment_id"] in done_ids:
                        continue
                except (json.JSONDecodeError, KeyError):
                    bad += 1
                    continue
                good_lines.append(line)
                done_ids.add(rec["segment_id"])
                self.state.summaries.append(SummaryRecord(**rec["summary"]))
                self.state.codes.extend(CodeRecord(**x) for x in rec["codes"])
                self.state.segment_usage[rec["segment_id"]] = rec.get("usage", {})
            if bad:  # rewrite the file without the damaged line(s)
                ckpt.write_text("".join(l + "\n" for l in good_lines), encoding="utf-8")

        key_point_instruction = (
            "Select exactly ONE key point: the single passage that best carries the core "
            "meaning of the whole segment."
            if c.coding_mode == "single" else
            f"Select between 1 and {c.max_codes_per_segment} key points, one for each "
            "distinct meaningful idea relevant to the research question; do not select "
            "overlapping passages."
        )
        coding_instruction = (
            "Produce exactly ONE code that condenses the core meaning of the whole "
            "segment into one short line."
            if c.coding_mode == "single" else
            f"Produce between 1 and {c.max_codes_per_segment} codes, one for each "
            "distinct meaningful idea relevant to the research question; do not "
            "split one idea into several codes."
        )
        tool_instruction = (
            ("Before your final answer, call the verify_quote tool for every key point "
             "and replace any key point that is not VERIFIED." if c.coding_unit == "key_point" else
             "Before your final answer, call the verify_quote tool for every quote "
             "and replace any quote that is NOT FOUND.") if c.use_tools else "")

        position = {s.segment_id: i for i, s in enumerate(self.state.segments, 1)}
        todo = [s for s in self.state.segments if s.segment_id not in done_ids]
        total, done = len(self.state.segments), len(done_ids)
        agent2 = "key points" if c.coding_unit == "key_point" else "open code"
        self._emit("coding", done, total,
                   ("Agent 1 (summarize) + " if c.use_summarizer else "") + f"Agent 2 ({agent2})")

        def work(seg: Segment) -> dict:
            crew_obj = CodingCrew(
                llm=self._llm, segment_text=seg.text, use_tools=c.use_tools,
                verbose=c.verbose, max_retries=c.max_retries,
                log_file=str(self.run_path / "logs" / "coding_crew.log"),
                coding_unit=c.coding_unit, use_summarizer=c.use_summarizer)
            inputs = {**self._base_inputs(), "segment_id": seg.segment_id,
                      "segment_text": seg.text, "coding_instruction": coding_instruction,
                      "key_point_instruction": key_point_instruction,
                      "tool_instruction": tool_instruction}
            out = self._kickoff(crew_obj, inputs, f"Coding {seg.segment_id}")
            outs = list(out.tasks_output)
            unit_out = outs[-1]
            if c.use_summarizer:
                summ = _parse(outs[0], SummaryOutput)
                summary_rec = SummaryRecord(segment_id=seg.segment_id, summary=summ.summary,
                                            key_points=summ.key_points)
            else:
                summary_rec = SummaryRecord(segment_id=seg.segment_id, summary="")
            limit = 1 if c.coding_mode == "single" else c.max_codes_per_segment
            codes = []
            if c.coding_unit == "key_point":
                kp = _parse(unit_out, KeyPointOutput)
                for k, item in enumerate(kp.key_points[:limit], 1):
                    text, status, score = exact_span(item.key_point, seg.text)
                    codes.append(CodeRecord(
                        code_id=f"C{position[seg.segment_id]:04d}-{k}", segment_id=seg.segment_id,
                        unit="key_point", description=item.description.strip(),
                        supporting_quote=text, quote_verified=status != "not_found",
                        quote_match_score=score, key_point_status=status,
                        key_point_model_output="" if status == "exact" else item.key_point))
            else:
                coding = _parse(unit_out, CodingOutput)
                for k, item in enumerate(coding.codes[:limit], 1):
                    ok, score = quote_match(item.supporting_quote, seg.text)
                    codes.append(CodeRecord(
                        code_id=f"C{position[seg.segment_id]:04d}-{k}",
                        segment_id=seg.segment_id, code=item.code.strip(),
                        description=item.description.strip(),
                        supporting_quote=item.supporting_quote.strip(),
                        code_type=item.code_type, quote_verified=ok, quote_match_score=score))
            tu = getattr(out, "token_usage", None)
            usage = {k: int(getattr(tu, k, 0) or 0) for k in
                     ("successful_requests", "prompt_tokens", "completion_tokens", "total_tokens")}
            return {
                "segment_id": seg.segment_id,
                "summary": summary_rec.model_dump(),
                "codes": [x.model_dump() for x in codes],
                "usage": usage,
                "raw": {("summary" if c.use_summarizer and i == 0 else "unit"): o.raw
                        for i, o in enumerate(outs)},
            }

        def record(rec: dict) -> None:
            with self._lock:
                self.state.summaries.append(SummaryRecord(**rec["summary"]))
                self.state.codes.extend(CodeRecord(**x) for x in rec["codes"])
                self.state.segment_usage[rec["segment_id"]] = rec.get("usage", {})
                with open(ckpt, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        def fail(seg: Segment, err: Exception) -> None:
            with self._lock:
                self.state.failures.append(SegmentFailure(
                    segment_id=seg.segment_id, stage="coding", error=str(err)[:1000]))

        if c.max_concurrency <= 1:
            for seg in todo:
                try:
                    record(work(seg))
                except Exception as e:
                    fail(seg, e)
                done += 1
                self._emit("coding", done, total, f"Coded {seg.segment_id}")
        else:
            with ThreadPoolExecutor(max_workers=c.max_concurrency) as pool:
                futs = {pool.submit(work, s): s for s in todo}
                for fut in as_completed(futs):
                    seg = futs[fut]
                    try:
                        record(fut.result())
                    except Exception as e:
                        fail(seg, e)
                    done += 1
                    self._emit("coding", done, total, f"Coded {seg.segment_id}")

        # keep data order stable regardless of concurrency
        self.state.codes.sort(key=lambda x: x.code_id)
        self.state.summaries.sort(key=lambda x: position.get(x.segment_id, 0))
        if not self.state.codes:
            raise RuntimeError("No codes/key points were produced - check the API key, model id "
                               "and the failures in the run folder.")
        return len(self.state.codes)

    # ---- step 3: Agent 3 sub-categories -----------------------------------
    @listen(open_coding)
    def develop_subcategories(self):
        c = self.cfg
        codes = self.state.codes
        by_id = {x.code_id: x for x in codes}
        batches = [codes[i:i + c.code_batch_size] for i in range(0, len(codes), c.code_batch_size)]
        sc_counter = 0
        raw_dump = []

        def block(cs: list[CodeRecord]) -> str:
            return "\n".join(f"{x.code_id} | {x.unit_text()} | {x.description}" for x in cs)

        def run_batch(cs: list[CodeRecord], label: str, existing: list[SubCategoryRecord]):
            existing_block = ""
            if existing:
                existing_block = (
                    "EXISTING sub-categories (you may put codes into one of these by "
                    "reusing its name EXACTLY, or create new sub-categories):\n" +
                    "\n".join(f"- {s.name}: {s.definition}" for s in existing))
            crew_obj = SubCategoryCrew(llm=self._llm, verbose=c.verbose, max_retries=c.max_retries,
                                       log_file=str(self.run_path / "logs" / "subcategory_crew.log"))
            out = self._kickoff(crew_obj, {**self._base_inputs(), "batch_label": label,
                                           "codes_block": block(cs),
                                           "existing_block": existing_block},
                                f"Sub-categorization {label}")
            raw_dump.append({"batch": label, "raw": out.tasks_output[0].raw})
            return _parse(out.tasks_output[0], SubCategoryOutput)

        assigned: set[str] = set()
        for b_i, batch in enumerate(batches, 1):
            self._emit("subcategories", b_i - 1, len(batches), "Agent 3 (sub-categories)")
            batch_ids = {x.code_id for x in batch}
            result = run_batch(batch, f"{b_i}/{len(batches)}", [])
            batch_scs: list[SubCategoryRecord] = []
            for item in result.subcategories:
                valid = []
                for cid in item.code_ids:
                    cid = cid.strip()
                    if cid not in batch_ids:
                        self.state.id_issues.append({"stage": "subcategory", "type": "unknown_code_id",
                                                     "id": cid, "subcategory": item.name})
                    elif cid in assigned:
                        self.state.id_issues.append({"stage": "subcategory", "type": "duplicate_code_id",
                                                     "id": cid, "subcategory": item.name})
                    else:
                        valid.append(cid)
                        assigned.add(cid)
                if valid:
                    sc_counter += 1
                    batch_scs.append(SubCategoryRecord(
                        subcategory_id=f"SC{sc_counter:03d}", name=_tidy_label(item.name),
                        definition=item.definition.strip(), code_ids=valid, batch=b_i))

            leftover = [by_id[i] for i in sorted(batch_ids - assigned)]
            if leftover and c.reassign_unassigned:
                result2 = run_batch(leftover, f"{b_i}/{len(batches)} (reassignment)", batch_scs)
                names = {s.name.lower(): s for s in batch_scs}
                left_ids = {x.code_id for x in leftover}
                for item in result2.subcategories:
                    valid = [i.strip() for i in item.code_ids
                             if i.strip() in left_ids and i.strip() not in assigned]
                    if not valid:
                        continue
                    assigned.update(valid)
                    target = names.get(_tidy_label(item.name).lower())
                    if target:
                        target.code_ids.extend(valid)
                    else:
                        sc_counter += 1
                        new = SubCategoryRecord(
                            subcategory_id=f"SC{sc_counter:03d}", name=_tidy_label(item.name),
                            definition=item.definition.strip(), code_ids=valid, batch=b_i)
                        batch_scs.append(new)
                        names[new.name.lower()] = new
            self.state.subcategories.extend(batch_scs)
            self._emit("subcategories", b_i, len(batches), f"Batch {b_i} done")

        self.state.unassigned_code_ids = sorted(set(by_id) - assigned)
        (self.run_path / "logs" / "subcategory_raw.json").write_text(
            json.dumps(raw_dump, indent=2, ensure_ascii=False), encoding="utf-8")
        return len(self.state.subcategories)

    # ---- step 4: Agent 4 categories ---------------------------------------
    @listen(develop_subcategories)
    def develop_categories(self):
        c = self.cfg
        self._emit("categories", 0, 1, "Agent 4 (categories / themes)")
        code_by_id = {x.code_id: x for x in self.state.codes}
        lines = []
        for s in self.state.subcategories:
            examples = "; ".join(_short(code_by_id[i].unit_text()) for i in s.code_ids[:5])
            lines.append(f"{s.subcategory_id} | {s.name} | {s.definition} | "
                         f"{len(s.code_ids)} items | e.g. {examples}")
        crew_obj = CategoryCrew(llm=self._llm, verbose=c.verbose, max_retries=c.max_retries,
                                log_file=str(self.run_path / "logs" / "category_crew.log"))
        out = self._kickoff(crew_obj, {**self._base_inputs(),
                                       "subcategories_block": "\n".join(lines),
                                       "target_categories": c.target_categories},
                            "Categorization")
        (self.run_path / "logs" / "category_raw.json").write_text(
            json.dumps({"raw": out.tasks_output[0].raw}, indent=2, ensure_ascii=False),
            encoding="utf-8")
        result = _parse(out.tasks_output[0], CategoryOutput)

        sc_ids = {s.subcategory_id for s in self.state.subcategories}
        assigned: set[str] = set()
        for n, item in enumerate(result.categories, 1):
            valid = []
            for sid in item.subcategory_ids:
                sid = sid.strip()
                if sid not in sc_ids:
                    self.state.id_issues.append({"stage": "category", "type": "unknown_subcategory_id",
                                                 "id": sid, "category": item.name})
                elif sid in assigned:
                    self.state.id_issues.append({"stage": "category", "type": "duplicate_subcategory_id",
                                                 "id": sid, "category": item.name})
                else:
                    valid.append(sid)
                    assigned.add(sid)
            if valid:
                self.state.categories.append(CategoryRecord(
                    category_id=f"CAT{len(self.state.categories) + 1:02d}", name=_tidy_label(item.name),
                    definition=item.definition.strip(), subcategory_ids=valid,
                    narrative=item.narrative.strip()))
        self.state.unassigned_subcategory_ids = sorted(sc_ids - assigned)
        self._emit("categories", 1, 1, f"{len(self.state.categories)} categories")
        return len(self.state.categories)

    # ---- step 5: audit + export -------------------------------------------
    @listen(develop_categories)
    def validate_and_export(self):
        from .export import export_run
        from .validation import compute_audit

        self.state.audit = compute_audit(self.state)
        self.state.meta["finished_at"] = datetime.now(timezone.utc).isoformat()
        self.state.meta["status"] = "completed"
        export_run(self.state)
        self._emit("export", 1, 1, "Results exported")
        return self.state.run_dir


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def run_analysis(segments: list[Segment], config: RunConfig, api_key: Optional[str] = None,
                 progress: Optional[ProgressCB] = None, llm: Any = None,
                 extra_meta: Optional[dict] = None) -> TAState:
    """Run the four-agent analysis. ``extra_meta`` is stored in the run record
    (e.g. {"input_type": "github", "failed_links": [...]})."""
    flow = ThematicAnalysisFlow().setup(api_key=api_key, progress=progress, llm=llm,
                                        extra_meta=extra_meta)
    try:
        flow.kickoff(inputs={"config": config.model_dump(),
                             "segments": [s.model_dump() for s in segments]})
    except Exception:
        # Persist whatever was produced so the run can be inspected / resumed.
        if flow.state.run_dir:
            flow.state.meta["status"] = "failed"
            Path(flow.state.run_dir, "state_partial.json").write_text(
                flow.state.model_dump_json(indent=2), encoding="utf-8")
        raise
    return flow.state
