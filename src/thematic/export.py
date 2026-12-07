"""Write all run results to disk (JSON, CSV, Excel codebook, Markdown report)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


LINK_COLUMNS = ["GitHub link", "Summary", "Code", "Sub-category", "Category"]


def excel_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare a table for Excel without changing the analysis data.

    Excel cannot store invisible control characters (e.g. terminal colour codes
    such as ESC[31m that appear in pasted log output inside GitHub issues) and
    allows at most 32,767 characters per cell. Such characters are removed and
    over-long cells are cut ONLY in the Excel copy; results.json and the CSV
    files keep the full, unchanged text.
    """
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

    def clean(v):
        if isinstance(v, str):
            v = ILLEGAL_CHARACTERS_RE.sub("", v)
            if len(v) > 32767:
                v = v[:32700] + " …[truncated in Excel; full text in results.json]"
        return v

    out = df.copy()
    for col in out.columns:          # every column: pandas 3 stores text as "str", not object
        out[col] = out[col].map(clean).astype(object) if out[col].dtype.kind in "OSUT" or \
            str(out[col].dtype) in ("str", "string") else out[col]
    out.columns = [clean(c) for c in out.columns]
    return out


COLUMN_LABELS = {"summary": "Summary", "open_code": "Open code", "key_point": "Key point",
                 "subcategory": "Sub-category", "category": "Category"}
ALL_COLUMNS = list(COLUMN_LABELS)


def input_results_df(state: Any, link_label: str = "GitHub link",
                     columns: list[str] | None = None) -> pd.DataFrame:
    """One row per open code / key point, in input order.

    First column(s): ``GitHub link`` for GitHub input, otherwise ``Source`` + ``Input text``.
    Then the selected analysis columns, in this order:
        Summary | Open code | Key point | Sub-category | Category
    ``columns`` defaults to the run's ``config.output_columns``. "Key point" is the
    verbatim passage from the input (the key point itself in key-point mode, the
    supporting quote of the code in open-code mode). An input that produced several
    units (multiple mode) gets one row per unit.
    """
    cfg = state.config
    cols = [c for c in ALL_COLUMNS if c in (columns or getattr(cfg, "output_columns", ALL_COLUMNS))]
    if getattr(cfg, "coding_unit", "open_code") == "key_point" and "open_code" in cols:
        cols.remove("open_code")                      # no open codes in key-point mode
    if not getattr(cfg, "use_summarizer", True) and "summary" in cols:
        cols.remove("summary")
    summ_by = {s.segment_id: s for s in state.summaries}
    code_to_sc = {cid: s for s in state.subcategories for cid in s.code_ids}
    sc_to_cat = {sid: c for c in state.categories for sid in c.subcategory_ids}
    codes_by_seg: dict[str, list] = {}
    for c in state.codes:
        codes_by_seg.setdefault(c.segment_id, []).append(c)
    is_github = bool(state.segments) and all(seg.metadata.get("url") for seg in state.segments)
    lead = [link_label] if is_github else ["Source", "Input text"]
    rows = []
    for seg in state.segments:
        if is_github:
            first = {link_label: seg.metadata["url"]}
        else:
            first = {"Source": seg.metadata.get("input_label") or seg.source or seg.segment_id,
                     "Input text": seg.text}
        coded = seg.segment_id in summ_by
        for cd in codes_by_seg.get(seg.segment_id, [None]):
            sc = code_to_sc.get(cd.code_id) if cd else None
            cat = sc_to_cat.get(sc.subcategory_id) if sc else None
            vals = {
                "summary": summ_by[seg.segment_id].summary if coded else "(not coded - see Failures)",
                "open_code": cd.code if cd else "",
                "key_point": cd.supporting_quote if cd else "",
                "subcategory": sc.name if sc else "(unassigned)",
                "category": cat.name if cat else "(unassigned)",
            }
            rows.append({**first, **{COLUMN_LABELS[c]: vals[c] for c in cols}})
    return pd.DataFrame(rows, columns=lead + [COLUMN_LABELS[c] for c in cols])


def write_results_excel(df: pd.DataFrame, path: "str | Path | io.BytesIO",
                        failed: list[dict] | None = None, info: dict | None = None) -> Path:
    """Formatted Excel: bold header, wrapped text, sensible column widths, frozen header."""
    from openpyxl.styles import Alignment, Font, PatternFill

    path = path if hasattr(path, "write") else Path(path)   # a file path or an in-memory buffer
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        excel_safe(df).to_excel(xw, sheet_name="Results", index=False)
        ws = xw.sheets["Results"]
        from openpyxl.utils import get_column_letter
        widths = {"GitHub link": 45, "Source": 28, "Input text": 70, "Summary": 70, "Open code": 40,
                  "Key point": 60, "Sub-category": 22, "Category": 22}
        for i, name in enumerate(df.columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = widths.get(name, 30)
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="305496")
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            if row[0].value and str(row[0].value).startswith("http"):
                row[0].hyperlink = str(row[0].value)
                row[0].font = Font(color="0563C1", underline="single")
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        if failed:
            excel_safe(pd.DataFrame(failed)).to_excel(xw, sheet_name="Failed links", index=False)
        if info:
            excel_safe(pd.DataFrame([{"setting": k, "value": str(v)} for k, v in info.items()])).to_excel(
                xw, sheet_name="Run info", index=False)
    return path


def tables(state: Any) -> dict[str, pd.DataFrame]:
    seg_by = {s.segment_id: s for s in state.segments}
    summ_by = {s.segment_id: s for s in state.summaries}
    code_to_sc = {cid: s for s in state.subcategories for cid in s.code_ids}
    sc_to_cat = {sid: c for c in state.categories for sid in c.subcategory_ids}

    segments = pd.DataFrame([{
        "segment_id": s.segment_id, "participant_id": s.participant_id, "source": s.source,
        "text": s.text,
        "summary": summ_by[s.segment_id].summary if s.segment_id in summ_by else None,
        "key_points": " | ".join(summ_by[s.segment_id].key_points) if s.segment_id in summ_by else None,
    } for s in state.segments])

    codes = pd.DataFrame([c.model_dump() for c in state.codes])

    subcats = pd.DataFrame([{
        "subcategory_id": s.subcategory_id, "name": s.name, "definition": s.definition,
        "n_codes": len(s.code_ids), "code_ids": ", ".join(s.code_ids),
        "category_id": sc_to_cat[s.subcategory_id].category_id if s.subcategory_id in sc_to_cat else "",
    } for s in state.subcategories])

    cats = pd.DataFrame([{
        "category_id": c.category_id, "name": c.name, "definition": c.definition,
        "narrative": c.narrative, "subcategory_ids": ", ".join(c.subcategory_ids),
        "n_subcategories": len(c.subcategory_ids),
        "n_codes": sum(len(s.code_ids) for s in state.subcategories if s.subcategory_id in c.subcategory_ids),
        "n_segments": len({cd.segment_id for cd in state.codes
                           if cd.code_id in code_to_sc and code_to_sc[cd.code_id].subcategory_id in c.subcategory_ids}),
        "n_participants": len({seg_by[cd.segment_id].participant_id for cd in state.codes
                               if cd.code_id in code_to_sc
                               and code_to_sc[cd.code_id].subcategory_id in c.subcategory_ids
                               and seg_by[cd.segment_id].participant_id}),
    } for c in state.categories])

    # Full audit trail: one row per code, from raw text up to category
    rows = []
    for cd in state.codes:
        sc = code_to_sc.get(cd.code_id)
        cat = sc_to_cat.get(sc.subcategory_id) if sc else None
        seg = seg_by.get(cd.segment_id)
        rows.append({
            "category_id": cat.category_id if cat else "", "category": cat.name if cat else "(unassigned)",
            "subcategory_id": sc.subcategory_id if sc else "", "subcategory": sc.name if sc else "(unassigned)",
            "code_id": cd.code_id, "unit": cd.unit, "code": cd.code, "key_point": cd.supporting_quote,
            "key_point_status": cd.key_point_status, "code_type": cd.code_type,
            "segment_id": cd.segment_id, "participant_id": seg.participant_id if seg else None,
            "supporting_quote": cd.supporting_quote, "quote_verified": cd.quote_verified,
            "summary": summ_by[cd.segment_id].summary if cd.segment_id in summ_by else None,
            "segment_text": seg.text if seg else None,
        })
    hierarchy = pd.DataFrame(rows).sort_values(["category_id", "subcategory_id", "code_id"]) if rows else pd.DataFrame()

    failures = pd.DataFrame([f.model_dump() for f in state.failures])
    issues = pd.DataFrame(state.id_issues)
    audit = pd.DataFrame([{"metric": k, "value": json.dumps(v) if isinstance(v, (dict, list)) else v}
                          for k, v in state.audit.items()])
    run_info = pd.DataFrame(
        [{"key": f"config.{k}", "value": str(v)} for k, v in state.config.model_dump().items()]
        + [{"key": f"meta.{k}", "value": json.dumps(v) if isinstance(v, dict) else str(v)}
           for k, v in state.meta.items()])
    out = {"Results_by_input": input_results_df(state)} if state.segments else {}
    return {**out, "Hierarchy": hierarchy, "Categories": cats, "Subcategories": subcats, "Codes": codes,
            "Segments": segments, "Audit": audit, "ID_issues": issues, "Failures": failures,
            "RunInfo": run_info}


def markdown_report(state: Any, t: dict[str, pd.DataFrame]) -> str:
    c, a = state.config, state.audit
    code_by = {x.code_id: x for x in state.codes}
    sc_by = {s.subcategory_id: s for s in state.subcategories}
    out = [f"# Thematic analysis report - run `{state.run_id}`", "",
           f"- **Model (OpenRouter):** `{c.model_id}`  temperature={c.temperature}, seed={c.seed}",
           f"- **Research question:** {c.research_question}",
           f"- **Segments:** {a.get('n_segments')} (coded {a.get('n_segments_coded')}, failed {a.get('n_segments_failed')})",
           f"- **Coding unit:** {'key points (verbatim)' if a.get('coding_unit') == 'key_point' else 'open codes'}"
           f" | **Summarizer:** {'on' if a.get('use_summarizer', True) else 'off'}",
           f"- **Units:** {a.get('n_codes')} | **Sub-categories:** {a.get('n_subcategories')} | **Categories:** {a.get('n_categories')}",
           f"- **Model requests per segment (mean):** {a.get('model_requests_per_segment_mean')}",
           f"- **Quotes verified verbatim:** {a.get('quote_verification_pct')}%",
           f"- **Codes reaching a category:** {a.get('codes_reaching_a_category_pct')}%",
           f"- **Tokens:** {a.get('tokens', {}).get('total_tokens')}", ""]
    for cat in state.categories:
        out += [f"## {cat.category_id}. {cat.name}", "", f"*{cat.definition}*", "", cat.narrative, ""]
        for sid in cat.subcategory_ids:
            sc = sc_by[sid]
            out += [f"### {sid} {sc.name} ({len(sc.code_ids)} codes)", "", sc.definition, ""]
            for cid in sc.code_ids[:8]:
                cd = code_by[cid]
                mark = "" if cd.quote_verified else " [quote not verified]"
                if cd.unit == "key_point":
                    out.append(f"- ({cd.segment_id}) \"{cd.supporting_quote}\"{mark}")
                else:
                    out.append(f"- **{cd.code}** ({cd.segment_id}): \"{cd.supporting_quote}\"{mark}")
            if len(sc.code_ids) > 8:
                out.append(f"- ... and {len(sc.code_ids) - 8} more codes (see codebook)")
            out.append("")
    if state.unassigned_subcategory_ids or state.unassigned_code_ids:
        out += ["## Unassigned material", "",
                f"- Sub-categories without category: {', '.join(state.unassigned_subcategory_ids) or 'none'}",
                f"- Codes without sub-category: {', '.join(state.unassigned_code_ids) or 'none'}", ""]
    return "\n".join(out)


def export_run(state: Any) -> Path:
    run_dir = Path(state.run_dir)
    t = tables(state)
    (run_dir / "results.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")
    for name in ("Hierarchy", "Categories", "Subcategories", "Codes", "Segments"):
        t[name].to_csv(run_dir / f"{name.lower()}.csv", index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(run_dir / "codebook.xlsx", engine="openpyxl") as xw:
        for name, df in t.items():
            excel_safe(df if not df.empty else pd.DataFrame({"info": ["(empty)"]})).to_excel(
                xw, sheet_name=name[:31], index=False)
    (run_dir / "report.md").write_text(markdown_report(state, t), encoding="utf-8")
    if "Results_by_input" in t:
        is_github = state.meta.get("input_type") in ("github", "github_links")
        write_results_excel(t["Results_by_input"],
                            run_dir / ("github_results.xlsx" if is_github else "results_table.xlsx"),
                            failed=state.meta.get("failed_links") or None,
                            info={"model": state.config.model_id, "temperature": state.config.temperature,
                                  "seed": state.config.seed,
                                  "research_question": state.config.research_question,
                                  "run_id": state.run_id, "finished_at": state.meta.get("finished_at")})
    (run_dir / "audit.json").write_text(json.dumps(state.audit, indent=2), encoding="utf-8")
    return run_dir


def load_run(run_dir: str | Path):
    """Load a finished run back into a TAState (used by the UI)."""
    from .flow import TAState
    p = Path(run_dir) / "results.json"
    return TAState.model_validate_json(p.read_text(encoding="utf-8"))
