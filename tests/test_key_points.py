"""Key-point mode, optional summarizer and selectable output columns (offline, fake LLM)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from fake_llm import FakeLLM  # noqa: E402
from thematic.data_loader import segments_from_table  # noqa: E402
from thematic.export import input_results_df  # noqa: E402
from thematic.flow import run_analysis  # noqa: E402
from thematic.schemas import RunConfig  # noqa: E402
from thematic.tools import exact_span  # noqa: E402


def segs():
    df = pd.read_csv(ROOT / "data" / "sample_interviews.csv")
    return segments_from_table(df, "response", id_col="id", participant_col="participant")


def test_exact_span():
    src = "I had to talk to everyone, from the person at the checkout counter to the guy in the stockroom."
    assert exact_span("to the guy in the stockroom", src) == ("to the guy in the stockroom", "exact", 1.0)
    t, st, _ = exact_span("I had to talk with everyone, from the person at the checkout counter", src)
    assert st == "repaired" and t in src
    assert exact_span("Completely different sentence about cats", src)[1] == "not_found"


def test_key_point_mode(tmp_path):
    cfg = RunConfig(model_id="fake/m", runs_dir=str(tmp_path), coding_unit="key_point", use_tools=False,
                    output_columns=["summary", "key_point", "subcategory", "category"], max_retries=1)
    st = run_analysis(segs(), cfg, api_key="x", llm=FakeLLM(model="fake/m"))
    s_by = {s.segment_id: s.text for s in st.segments}
    assert len(st.codes) == 8 and all(c.unit == "key_point" and c.code == "" for c in st.codes)
    # every key point is EXACT text from its input
    assert all(c.supporting_quote in s_by[c.segment_id] for c in st.codes)
    # the reworded key point (first row, 'so much' -> 'very much') was repaired to the original wording
    first = st.codes[0]
    assert first.key_point_status == "repaired" and "so much" in first.supporting_quote
    assert "very much" in first.key_point_model_output
    assert st.audit["key_points_repaired"] == 1 and st.audit["key_point_exact_pct"] == 100.0
    df = input_results_df(st)
    assert list(df.columns) == ["Source", "Input text", "Summary", "Key point", "Sub-category", "Category"]
    assert (df["Category"] != "(unassigned)").all()
    # Agent 3 grouped key points, not codes
    log = " ".join((Path(st.run_dir) / "logs" / "subcategory_crew.log.txt").read_text().split())
    assert "list of key points" in log and first.supporting_quote.split()[0] in log
    xl = pd.read_excel(Path(st.run_dir) / "codebook.xlsx", sheet_name="Hierarchy")
    assert {"key_point", "key_point_status"} <= set(xl.columns)


def test_without_summarizer_and_column_choice(tmp_path):
    cfg = RunConfig(model_id="fake/m", runs_dir=str(tmp_path), use_summarizer=False, use_tools=False,
                    output_columns=["open_code", "category"], max_retries=1)
    st = run_analysis(segs()[:3], cfg, api_key="x", llm=FakeLLM(model="fake/m"))
    assert all(s.summary == "" for s in st.summaries) and len(st.codes) == 3
    log = (Path(st.run_dir) / "logs" / "coding_crew.log.txt").read_text()
    assert "summarize_segment" not in log and "code_segment" in log
    assert list(input_results_df(st).columns) == ["Source", "Input text", "Open code", "Category"]
    # columns can also be chosen after the run
    assert "Key point" in input_results_df(st, columns=["open_code", "key_point"]).columns
