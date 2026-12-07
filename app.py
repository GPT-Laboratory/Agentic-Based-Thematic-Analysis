"""
Streamlit UI for agentic thematic analysis.

    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from thematic.data_loader import (  # noqa: E402
    read_table, segments_from_table, segments_from_texts,
)
from thematic.export import input_results_df, load_run, tables, write_results_excel  # noqa: E402
from thematic.github_loader import clean_links, segments_from_github  # noqa: E402
from thematic.flow import run_analysis  # noqa: E402
from thematic.llm import check_connection, list_openrouter_models  # noqa: E402
from thematic.schemas import RunConfig, Segment  # noqa: E402

RUNS_DIR = ROOT / "runs"
RUNS_DIR.mkdir(exist_ok=True)
MODELS_CFG = yaml.safe_load((ROOT / "config" / "models.yaml").read_text())
PRESETS = {m["label"]: m["id"] for m in MODELS_CFG["models"]}

st.set_page_config(page_title="Agentic Thematic Analysis", page_icon="🧩", layout="wide")


# --------------------------------------------------------------------------- #
# Sidebar: API key, models, parameters
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("🔑 OpenRouter")
    api_key = st.text_input("API key", value=os.getenv("OPENROUTER_API_KEY", ""), type="password",
                            help="One OpenRouter key serves GPT, Claude and Gemini.")

    st.header("🤖 Model(s)")
    chosen_labels = st.multiselect("Presets", list(PRESETS), default=[list(PRESETS)[0]],
                                   help="Pick several to run the same data through each model.")
    model_ids = [PRESETS[x] for x in chosen_labels]

    with st.expander("More models"):
        if st.checkbox("Load full live list from OpenRouter"):
            try:
                live = list_openrouter_models(api_key)
                extra = st.multiselect("Live models", [m["id"] for m in live])
                model_ids += extra
            except Exception as e:
                st.error(f"Could not load models: {e}")
        custom = st.text_input("Custom model slug(s), comma-separated", "")
        model_ids += [x.strip() for x in custom.split(",") if x.strip()]
    model_ids = list(dict.fromkeys(model_ids))

    if st.button("Test connection", width="stretch", disabled=not (api_key and model_ids)):
        for m in model_ids:
            try:
                st.success(f"{m}: {check_connection(m, api_key)}")
            except Exception as e:
                st.error(f"{m}: {e}")

    st.header("⚙️ Parameters")
    d = MODELS_CFG.get("defaults", {})
    temperature = st.slider("Temperature", 0.0, 1.0, float(d.get("temperature", 0.0)), 0.05)
    seed = st.number_input("Seed", value=int(d.get("seed", 42)), step=1)
    max_tokens = st.number_input("Max output tokens", 256, 64000, int(d.get("max_tokens", 4096)), 256)
    output_language = st.text_input("Output language", "English")
    coding_mode = st.radio("Codes / key points per input", ["single", "multiple"], horizontal=True,
                           help="single = one open code or key point per input; multiple = one per distinct idea")
    max_codes = st.slider("Max per input", 1, 10, 3, disabled=coding_mode == "single")
    target_categories = st.text_input("Target number of categories", "3-7")
    max_label_words = st.slider("Max words in sub-category / category names", 1, 4, 2,
                                help="Names stay short labels (e.g. 'Isolation', 'Job security'); "
                                     "the explanation goes into the definition.")
    with st.expander("Advanced"):
        use_tools = st.checkbox("Agent 2 verifies quotes / key points with a tool", True,
                                help="Agentic self-check. Each tool call is an extra model request; exactness "
                                     "of key points is enforced by the code in any case.")
        use_summarizer = st.checkbox("Use Agent 1 (Summarizer)", True,
                                     help="Recommended. Switching it off changes the method, so report it.")
        verify_models = st.checkbox("Check model ID and record the serving model before each run", True)
        reassign = st.checkbox("Second pass for unassigned codes", True)
        batch_size = st.number_input("Codes per sub-categorization batch", 20, 3000, 800, 10,
                                     help="Set at least the number of inputs, so Agent 3 groups all "
                                          "codes / key points in ONE call (consistent sub-categories).")
        concurrency = st.slider("Parallel segments", 1, 8, 1)
        retries = st.slider("Retries per call", 1, 6, 3)
        transport = st.selectbox("Transport", ["litellm", "openai_compatible"])
        verbose = st.checkbox("Show CrewAI agent activity in the terminal (verbose)", False,
                              help="Prints every agent step, tool call and answer from CrewAI to the "
                                   "terminal where you started streamlit.")
        repeats = st.number_input("Repeat each model N times", 1, 10, 1,
                                  help="For stability / reliability analysis")


st.title("🧩 Agentic Thematic Analysis")
st.caption("CrewAI Flow · 4 agents: Summarizer → Open Coder or Key Point Extractor → "
           "Sub-category Developer → Category Developer · models via OpenRouter")

tab_main, tab_results, tab_compare = st.tabs(["🔎 Analyse", "📊 Results", "⚖️ Compare runs"])


def make_config(model: str, rq: str, context: str) -> RunConfig:
    return RunConfig(model_id=model, temperature=temperature, seed=int(seed),
                     max_tokens=int(max_tokens), transport=transport,
                     research_question=rq, study_context=context,
                     output_language=output_language, coding_mode=coding_mode,
                     max_codes_per_segment=max_codes, use_tools=use_tools,
                     coding_unit=coding_unit, use_summarizer=use_summarizer,
                     output_columns=out_cols, verify_model=verify_models,
                     code_batch_size=int(batch_size), reassign_unassigned=reassign,
                     target_categories=target_categories, max_label_words=int(max_label_words),
                     max_concurrency=concurrency, max_retries=retries, verbose=verbose,
                     runs_dir=str(RUNS_DIR))


def excel_bytes(df: pd.DataFrame, failed: list | None, info: dict) -> bytes:
    # Built in memory: no shared temporary file, so two page refreshes cannot clash.
    buf = io.BytesIO()
    write_results_excel(df, buf, failed=failed, info=info)
    return buf.getvalue()


def label_segments(segs, label_fn):
    """Store a human-readable source label on every segment (first column of the output)."""
    for s in segs:
        s.metadata["input_label"] = label_fn(s)
    return segs


# --------------------------------------------------------------------------- #
# Analyse: GitHub links | pasted text | uploaded file
#          -> Input | Summary | Code | Sub-category | Category
# --------------------------------------------------------------------------- #
with tab_main:
    source = st.radio("Input type", ["🔗 GitHub links", "✍️ Paste text", "📁 Upload file"],
                      horizontal=True, key="input_type")
    segments, failed_rows, input_kind = [], [], "github"

    # ---- 1. GitHub links -----------------------------------------------------
    if source == "🔗 GitHub links":
        st.caption("One or more links, one per line. Supported: repositories (README), files, issues, "
                   "pull requests, discussions (token needed) and gists. Each link = one row.")
        links_raw = st.text_area("GitHub links", height=150, placeholder=(
            "https://github.com/owner/repo\nhttps://github.com/owner/repo/issues/123"))
        links = clean_links(links_raw)
        g1, g2 = st.columns(2)
        gh_token = g1.text_input("GitHub token (optional)", value=os.getenv("GITHUB_TOKEN", ""),
                                 type="password", help="For discussions / private repos / higher rate limit.")
        max_chars = g2.number_input("Max characters per link", 1000, 200000, 30000, 1000)
        n_items = len(links)
        st.write(f"**Links detected:** {n_items}")

    # ---- 2. Pasted text ------------------------------------------------------
    elif source == "✍️ Paste text":
        input_kind = "text"
        pasted = st.text_area("Paste your text", height=260,
                              placeholder="Paste interview answers, comments, notes…")
        split = st.radio("How should the text be split?",
                         ["Each paragraph (blank line) is one item", "Each line is one item",
                          "The whole text is one item"], horizontal=False)
        parts = []
        if pasted.strip():
            if split.startswith("Each paragraph"):
                parts = [p.strip() for p in re.split(r"\n\s*\n", pasted) if p.strip()]
            elif split.startswith("Each line"):
                parts = [p.strip() for p in pasted.splitlines() if p.strip()]
            else:
                parts = [pasted.strip()]
        segments = [Segment(segment_id=f"T{i:03d}", text=p, source="pasted text",
                            metadata={"input_label": f"Text {i}"}) for i, p in enumerate(parts, 1)]
        n_items = len(segments)
        st.write(f"**Items detected:** {n_items}")

    # ---- 3. Uploaded file ----------------------------------------------------
    else:
        input_kind = "file"
        files = st.file_uploader("Upload file(s): CSV / Excel (one response per row) or TXT / DOCX / MD",
                                 type=["csv", "xlsx", "xls", "txt", "docx", "md"], accept_multiple_files=True)
        if files:
            tbls = [f for f in files if f.name.lower().endswith((".csv", ".xlsx", ".xls"))]
            txts = [f for f in files if f not in tbls]
            for f in tbls:
                df = read_table(f.name, f.getvalue())
                st.markdown(f"**{f.name}** – {len(df)} rows")
                st.dataframe(df.head(3), hide_index=True, width="stretch")
                cols = list(df.columns)
                text_guess = max(cols, key=lambda c: df[c].astype(str).str.len().mean())
                c1, c2 = st.columns(2)
                text_col = c1.selectbox("Text column", cols, index=cols.index(text_guess), key=f"tc_{f.name}")
                id_col = c2.selectbox("ID column (optional)", ["—"] + cols, key=f"ic_{f.name}")
                segs = segments_from_table(df, text_col, None, None, f.name)
                ids = df[id_col].tolist() if id_col != "—" else None
                for s in segs:
                    row = s.metadata["row"]
                    s.metadata["input_label"] = (f"{f.name} · {id_col}={ids[row]}" if ids
                                                 else f"{f.name} · row {row + 2}")
                segments += segs
            if txts:
                mode = st.selectbox("Split text files by",
                                    ["whole", "paragraph", "speaker_turn", "word_window"],
                                    format_func={"whole": "Whole file = one item",
                                                 "paragraph": "Paragraph = one item",
                                                 "speaker_turn": "Participant turn = one item (drops 'Interviewer:' lines)",
                                                 "word_window": "Fixed-size word chunks"}.get)
                window = st.number_input("Words per chunk", 50, 2000, 250, disabled=mode != "word_window")
                segs = segments_from_texts([(f.name, f.getvalue()) for f in txts], mode, window, 0, 3)
                for s in segs:
                    s.metadata["input_label"] = (s.source if mode == "whole"
                                                 else f"{s.source} · part {s.metadata['position'] + 1}")
                segments += segs
            for i, s in enumerate(segments, 1):  # unique IDs across all files
                s.segment_id = f"F{i:04d}"
        n_items = len(segments)
        st.write(f"**Items detected:** {n_items}")

    # ---- common settings -----------------------------------------------------
    st.divider()
    st.markdown("**Analysis output**")
    u1, u2 = st.columns([2, 3])
    coding_unit = u1.radio(
        "Agent 2 produces", ["open_code", "key_point"], key="coding_unit",
        format_func={"open_code": "Open codes (short label in own words)",
                     "key_point": "Key points (exact text copied from the input)"}.get,
        help="Sub-categories and categories are built from this unit. Choose the unit that matches "
             "how the human reference dataset was coded.")
    col_options = ["summary", "open_code", "key_point", "subcategory", "category"]
    col_names = {"summary": "Summary", "open_code": "Open code", "key_point": "Key point",
                 "subcategory": "Sub-category", "category": "Category"}
    if coding_unit == "key_point":
        col_options.remove("open_code")
    if not use_summarizer:
        col_options.remove("summary")
    default_cols = [c for c in (["summary", "open_code", "subcategory", "category"] if coding_unit == "open_code"
                                else ["summary", "key_point", "subcategory", "category"]) if c in col_options]
    out_cols = u2.multiselect("Columns in the output", col_options, default=default_cols,
                              format_func=col_names.get, key=f"cols_{coding_unit}_{use_summarizer}",
                              help="'Key point' = the exact passage from the input (in open-code mode: the "
                                   "verbatim quote supporting the code).")
    if not out_cols:
        st.warning("Select at least one output column.")
    c1, c2 = st.columns(2)
    rq = c1.text_area("Research question", "What problems, needs and experiences are expressed?", key="rq")
    context = c2.text_area("Study context (optional)", "", key="ctx",
                           help="Population, setting, theoretical lens – given to every agent.")
    output_mode = st.radio("Show the output", ["In a box on screen", "As an Excel file", "Both"],
                           index=2, horizontal=True)
    st.write(f"**Models:** {', '.join(model_ids) or '—'} · unit: **{col_names[coding_unit].lower()}s** · "
             f"**{coding_mode}**" + (" (one row per input)" if coding_mode == "single" else "")
             + (f" · repeats: {repeats}" if repeats > 1 else ""))
    if not api_key:
        st.info("Add your OpenRouter API key in the sidebar (or in the .env file).")

    if st.button("▶ Run analysis", type="primary", disabled=not (n_items and model_ids and api_key and out_cols)):
        if source == "🔗 GitHub links":
            with st.spinner(f"Fetching {len(links)} link(s) from GitHub…"):
                segments, failed = segments_from_github(links, token=gh_token or None, max_chars=int(max_chars))
            failed_rows = [{"GitHub link": f.url, "error": f.error} for f in failed]
            if failed_rows:
                st.warning(f"{len(failed_rows)} link(s) could not be read")
                st.dataframe(pd.DataFrame(failed_rows), hide_index=True, width="stretch")
        results = []
        if segments:
            for model in model_ids:
                for r in range(int(repeats)):
                    title = model + (f" · repeat {r + 1}" if repeats > 1 else "")
                    bar, status = st.progress(0.0, text=title), st.empty()

                    def cb(stage, done, total, msg, bar=bar, status=status, title=title):
                        frac = {"prepare": 0.02, "coding": 0.02 + 0.78 * (done / total if total else 1),
                                "subcategories": 0.85, "categories": 0.95, "export": 1.0}.get(stage, 0)
                        bar.progress(min(1.0, frac), text=f"{title}: {stage} {done}/{total}")
                        status.caption(msg)

                    try:
                        res = run_analysis(segments, make_config(model, rq, context), api_key=api_key,
                                           progress=cb, extra_meta={"input_type": input_kind,
                                                                    "failed_links": failed_rows})
                        results.append({"model": title, "run_dir": res.run_dir, "df": input_results_df(res),
                                        "model_check": res.meta.get("model_check") or {},
                                        "failed": failed_rows, "audit": res.audit,
                                        "info": {"model": model, "input_type": input_kind,
                                                 "research_question": rq, "temperature": temperature,
                                                 "seed": int(seed), "run_id": res.run_id}})
                        st.session_state["last_run"] = res.run_dir
                    except Exception as e:
                        st.error(f"{title}: run failed – {e}")
                        msg = str(e)
                        if "402" in msg or "credits" in msg.lower():
                            st.warning("OpenRouter: not enough credit, or the API key's spending limit was "
                                       "reached. Add credit or raise the key limit at "
                                       "https://openrouter.ai/settings/keys, then resume (below).")
                        stopped = [p for p in sorted(RUNS_DIR.iterdir(), reverse=True)
                                   if (p / "checkpoint_coding.jsonl").exists() and not (p / "results.json").exists()]
                        if stopped:
                            n_done = sum(1 for _ in open(stopped[0] / "checkpoint_coding.jsonl", encoding="utf-8"))
                            st.info(f"Progress is saved: {n_done} input(s) already coded in `runs/{stopped[0].name}`. "
                                    "Continue without paying for them again – in the Terminal (app stopped):")
                            st.code(f"python resume_run.py runs/{stopped[0].name} --batch-size {int(batch_size)} "
                                    f"--max-tokens {int(max_tokens)}", language="bash")
        st.session_state["results"] = results
        st.session_state["output_mode"] = output_mode

    # ---- output (kept in session so downloads don't clear it) ----------------
    for r in st.session_state.get("results", []):
        mode = st.session_state.get("output_mode", output_mode)
        df = r["df"]
        st.markdown(f"#### Results · `{r['model']}`")
        a = r["audit"]
        st.caption(f"{a['n_segments_coded']}/{a['n_segments']} items coded · {a['n_subcategories']} "
                   f"sub-categories · {a['n_categories']} categories · quotes verified "
                   f"{a['quote_verification_pct']}% · tokens {a['tokens']['total_tokens']}")
        mc = r.get("model_check") or {}
        if mc:
            st.caption(f"✅ Model check: requested `{mc.get('requested_model')}` · served by "
                       f"`{mc.get('served_model')}`" + (f" via {mc['provider']}" if mc.get("provider") else ""))
        if a.get("coding_unit") == "key_point":
            st.caption(f"Key points exact: {a.get('key_points_exact')} · repaired to exact source text: "
                       f"{a.get('key_points_repaired')} · not found: {a.get('key_points_not_found')}")
        if a.get("model_requests_per_segment_mean"):
            st.caption(f"Model requests per input (mean): {a['model_requests_per_segment_mean']} · "
                       f"tokens per input (mean): {a.get('tokens_per_segment_mean')}")
        if a.get("key_points_not_found"):
            st.warning(f"{a['key_points_not_found']} key point(s) could not be matched to the input text – "
                       "see column key_point_status in the codebook.")
        too_long = a.get("long_subcategory_names", []) + a.get("long_category_names", [])
        if too_long:
            st.warning(f"{len(too_long)} name(s) longer than {a.get('max_label_words')} words: "
                       + ", ".join(f"'{x}'" for x in too_long[:5]))
        if mode in ("In a box on screen", "Both"):
            first = df.columns[0]
            cfg_cols = {"Summary": st.column_config.TextColumn("Summary", width="large"),
                        "Open code": st.column_config.TextColumn("Open code", width="medium"),
                        "Key point": st.column_config.TextColumn("Key point", width="large")}
            if first == "GitHub link":
                cfg_cols[first] = st.column_config.LinkColumn(first, width="medium")
            if "Input text" in df.columns:
                cfg_cols["Input text"] = st.column_config.TextColumn("Input text", width="large")
            st.dataframe(df, hide_index=True, width="stretch", height=min(600, 80 + 60 * len(df)),
                         column_config=cfg_cols)
        if mode in ("As an Excel file", "Both"):
            st.download_button("⬇ Download Excel", excel_bytes(df, r["failed"], r["info"]),
                               file_name=f"results_{r['model'].replace('/', '-').replace(' · ', '_')}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               key=f"dl_{r['run_dir']}")
        st.caption(f"Full audit trail (codebook, report, logs) saved in `{r['run_dir']}`")


# --------------------------------------------------------------------------- #
# Helpers for results
# --------------------------------------------------------------------------- #
def list_runs() -> list[Path]:
    return sorted([p for p in RUNS_DIR.iterdir() if (p / "results.json").exists()], reverse=True)


def zip_dir(path: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in path.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(path.parent))
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# 3. Results
# --------------------------------------------------------------------------- #
with tab_results:
    runs = list_runs()
    if not runs:
        st.info("No finished runs yet.")
    else:
        names = [p.name for p in runs]
        default = names.index(Path(st.session_state["last_run"]).name) if \
            st.session_state.get("last_run") and Path(st.session_state["last_run"]).name in names else 0
        run_path = runs[st.selectbox("Run", range(len(runs)), index=default, format_func=lambda i: names[i])]
        state = load_run(run_path)
        T = tables(state)
        a = state.audit
        unit_name = "key points" if getattr(state.config, "coding_unit", "open_code") == "key_point" else "codes"
        st.caption(f"Model `{state.config.model_id}` · unit: {unit_name} · T={state.config.temperature} · "
                   f"seed={state.config.seed} · RQ: {state.config.research_question}")
        m = st.columns(6)
        m[0].metric("Segments coded", f"{a['n_segments_coded']}/{a['n_segments']}")
        m[1].metric(unit_name.capitalize(), a["n_codes"])
        m[2].metric("Sub-categories", a["n_subcategories"])
        m[3].metric("Categories", a["n_categories"])
        m[4].metric("Quotes verified", f"{a['quote_verification_pct']}%")
        m[5].metric("Codes in a category", f"{a['codes_reaching_a_category_pct']}%")

        v1, v2, v3, v4 = st.tabs(["Hierarchy", "Chart", "Tables", "Segment explorer"])
        code_by = {c.code_id: c for c in state.codes}
        sc_by = {s.subcategory_id: s for s in state.subcategories}
        with v1:
            for cat in state.categories:
                with st.expander(f"**{cat.category_id} · {cat.name}**  ({len(cat.subcategory_ids)} sub-categories)"):
                    st.markdown(f"*{cat.definition}*")
                    st.write(cat.narrative)
                    for sid in cat.subcategory_ids:
                        sc = sc_by[sid]
                        st.markdown(f"**{sid} · {sc.name}** — {sc.definition}")
                        st.dataframe(pd.DataFrame([{
                            "id": cid, ("key point" if code_by[cid].unit == "key_point" else "code"):
                            code_by[cid].unit_text(), "segment": code_by[cid].segment_id,
                            "quote": code_by[cid].supporting_quote,
                            "verified": "✅" if code_by[cid].quote_verified else "⚠️"}
                            for cid in sc.code_ids]), width="stretch", hide_index=True)
            if state.unassigned_code_ids or state.unassigned_subcategory_ids:
                st.warning(f"Unassigned codes: {state.unassigned_code_ids} · "
                           f"unassigned sub-categories: {state.unassigned_subcategory_ids}")
        with v2:
            h = T["Hierarchy"]
            if not h.empty:
                import plotly.express as px
                agg = h.groupby(["category", "subcategory"]).size().reset_index(name="codes")
                st.plotly_chart(px.sunburst(agg, path=["category", "subcategory"], values="codes"),
                                width="stretch")
                st.bar_chart(agg.groupby("category")["codes"].sum())
        with v3:
            name = st.selectbox("Table", list(T))
            st.dataframe(T[name], width="stretch", height=450)
        with v4:
            sid = st.selectbox("Segment", [s.segment_id for s in state.segments])
            seg = next(s for s in state.segments if s.segment_id == sid)
            summ = next((s for s in state.summaries if s.segment_id == sid), None)
            st.markdown("**Original text**")
            st.info(seg.text)
            if summ:
                st.markdown("**Agent 1 summary**")
                st.write(summ.summary)
                st.write(summ.key_points)
            st.markdown("**Agent 2 codes**")
            st.dataframe(pd.DataFrame([c.model_dump() for c in state.codes if c.segment_id == sid]),
                         width="stretch", hide_index=True)

        st.divider()
        dl = st.columns(4)
        dl[0].download_button("Codebook (.xlsx)", (run_path / "codebook.xlsx").read_bytes(),
                              f"{run_path.name}_codebook.xlsx")
        dl[1].download_button("Report (.md)", (run_path / "report.md").read_bytes(), f"{run_path.name}_report.md")
        dl[2].download_button("Results (.json)", (run_path / "results.json").read_bytes(),
                              f"{run_path.name}_results.json")
        dl[3].download_button("Whole run folder (.zip)", zip_dir(run_path), f"{run_path.name}.zip")

# --------------------------------------------------------------------------- #
# 4. Compare runs (e.g. GPT vs Claude vs Gemini)
# --------------------------------------------------------------------------- #
with tab_compare:
    runs = list_runs()
    sel = st.multiselect("Runs to compare", [p.name for p in runs])
    if sel:
        states = {n: load_run(RUNS_DIR / n) for n in sel}
        rows = []
        for n, s in states.items():
            a = s.audit
            rows.append({"run": n, "model": s.config.model_id, "temperature": s.config.temperature,
                         "segments_coded": a["n_segments_coded"], "codes": a["n_codes"],
                         "subcategories": a["n_subcategories"], "categories": a["n_categories"],
                         "quotes_verified_%": a["quote_verification_pct"],
                         "codes_in_category_%": a["codes_reaching_a_category_pct"],
                         "id_issues": sum(a["id_issues"].values()),
                         "tokens": a["tokens"]["total_tokens"]})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        cols = st.columns(len(states))
        for col, (n, s) in zip(cols, states.items()):
            with col:
                st.markdown(f"**{s.config.model_id}**")
                for c in s.categories:
                    st.markdown(f"- **{c.name}** ({len(c.subcategory_ids)} sub-cats)")
        # side-by-side codes per segment (same dataset)
        st.markdown("**Codes / key points per segment across runs**")
        merged = None
        for n, s in states.items():
            df = pd.DataFrame([{"segment_id": c.segment_id, n: c.unit_text()} for c in s.codes]) \
                .groupby("segment_id")[n].apply(" | ".join).reset_index()
            merged = df if merged is None else merged.merge(df, on="segment_id", how="outer")
        st.dataframe(merged, width="stretch", hide_index=True)
        st.download_button("Download comparison (.csv)", merged.to_csv(index=False).encode("utf-8-sig"),
                           "comparison.csv")
