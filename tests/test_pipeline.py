"""End-to-end test of the Flow with an offline fake LLM: python -m pytest tests -q"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from fake_llm import FakeLLM  # noqa: E402
from thematic.data_loader import segments_from_table, split_text  # noqa: E402
from thematic.flow import run_analysis  # noqa: E402
from thematic.schemas import RunConfig  # noqa: E402
from thematic.tools import quote_match  # noqa: E402


def test_quote_match():
    assert quote_match("never really switch off", "I never really switch off from work")[0]
    assert not quote_match("completely invented sentence here", "I like hiking")[0]


def test_split_text():
    t = "Interviewer: How was it?\nP1: It was good and I liked it a lot.\nInterviewer: Why?\nP1: Because of the team spirit we had."
    parts = split_text(t, "speaker_turn", min_words=2)
    assert len(parts) == 2 and "team spirit" in parts[1]


@pytest.mark.parametrize("use_tools", [False, True])
def test_full_flow(tmp_path, use_tools):
    df = pd.read_csv(ROOT / "data" / "sample_interviews.csv")
    segs = segments_from_table(df, "response", id_col="id", participant_col="participant")
    segs[0].text += " {curly braces} should not break templating."
    cfg = RunConfig(model_id="fake/offline", runs_dir=str(tmp_path), use_tools=use_tools,
                    code_batch_size=5, max_retries=1, research_question="How do people experience remote work?")
    progress = []
    st = run_analysis(segs, cfg, api_key="x", llm=FakeLLM(model="fake/offline"), progress=lambda *a: progress.append(a))
    run = Path(st.run_dir)
    assert len(st.codes) == 8
    assert st.audit["quote_verification_pct"] == 100.0
    assert st.audit["code_assignment_pct"] == 100.0           # reassignment pass worked
    assert st.audit["id_issues"].get("unknown_code_id", 0) == 2  # hallucinated ids caught
    assert st.categories and st.audit["codes_reaching_a_category_pct"] == 100.0
    for f in ("results.json", "codebook.xlsx", "report.md", "hierarchy.csv", "run_config.json"):
        assert (run / f).exists(), f
    assert any(p[0] == "coding" for p in progress)
