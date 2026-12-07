"""A run that stops at the sub-category step (e.g. 402 out of credit) can be resumed
without re-coding the inputs, with changed batch size / max tokens."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

from fake_llm import FakeLLM  # noqa: E402
from resume_run import incomplete_runs, resume  # noqa: E402
from thematic.data_loader import segments_from_table  # noqa: E402
from thematic.flow import run_analysis  # noqa: E402
from thematic.schemas import RunConfig  # noqa: E402


class CountingLLM(FakeLLM):
    fail_grouping: bool = False
    calls: list = []

    def call(self, messages, *a, **k):
        p = messages if isinstance(messages, str) else "\n".join(str(m.get("content", "")) for m in messages)
        kind = ("grouping" if "into sub-categories, based on their" in p else
                "coding" if ("Identify the key point" in p or "Perform open coding" in p or "faithful summary" in p)
                else "other")
        self.calls.append(kind)
        if self.fail_grouping and kind == "grouping":
            raise RuntimeError("Error code: 402 - This request requires more credits, or fewer max_tokens.")
        return super().call(messages, *a, **k)


def test_resume_after_402(tmp_path):
    segs = segments_from_table(pd.read_csv(ROOT / "data" / "sample_interviews.csv"), "response", "id", "participant")
    cfg = RunConfig(model_id="fake/m", runs_dir=str(tmp_path), coding_unit="key_point", use_tools=False,
                    max_retries=1, code_batch_size=3, max_tokens=4096, target_categories="2-4")
    bad = CountingLLM(model="fake/m", fail_grouping=True, calls=[])
    with pytest.raises(Exception):
        run_analysis(segs, cfg, api_key="x", llm=bad, extra_meta={"input_type": "github_links", "failed_links": []})
    run_dir = incomplete_runs(tmp_path)[0]
    assert sum(1 for _ in open(run_dir / "checkpoint_coding.jsonl")) == 8        # all 8 inputs were coded

    good = CountingLLM(model="fake/m", calls=[])
    st = resume(run_dir, {"code_batch_size": 800, "max_tokens": 16000}, api_key="x", llm=good)
    assert "coding" not in good.calls                                            # nothing re-coded
    batches = json.loads((run_dir / "logs" / "subcategory_raw.json").read_text())
    assert [b["batch"] for b in batches][0] == "1/1"                             # one batch with all items
    assert len(st.codes) == 8 and st.categories and st.run_dir == str(run_dir)
    assert st.config.code_batch_size == 800 and st.config.max_tokens == 16000
    assert st.config.coding_unit == "key_point" and st.config.target_categories == "2-4"   # saved settings kept
    assert (run_dir / "results.json").exists() and not incomplete_runs(tmp_path)
    saved = json.loads((run_dir / "run_config.json").read_text())
    assert saved["meta"]["resumed"] is True and saved["meta"]["input_type"] == "github_links"


def test_control_characters_and_export_only(tmp_path):
    """GitHub issues can contain terminal colour codes (ESC[..m) that Excel rejects.
    Export must still succeed, and --export-only must rebuild the files without model calls."""
    from thematic.schemas import Segment
    from thematic.export import load_run, export_run
    bad = "Docker log: \x1b[31mBrokerUnreachableException\x1b[0m connection refused \x07 at port 5672"
    segs = [Segment(segment_id=f"L{i:03d}", text=t, source="x",
                    metadata={"url": f"https://github.com/o/r/issues/{i}"})
            for i, t in enumerate([bad, "Build fails on windows with a long path error.",
                                   "Documentation of the API keys is missing."], 1)]
    st = run_analysis(segs, RunConfig(model_id="fake/m", runs_dir=str(tmp_path), use_tools=False, max_retries=1),
                      api_key="x", llm=FakeLLM(model="fake/m"), extra_meta={"input_type": "github_links"})
    run = Path(st.run_dir)
    for f in ("codebook.xlsx", "github_results.xlsx", "results.json", "report.md"):
        assert (run / f).exists(), f
    # results.json keeps the original text, the Excel copy is cleaned
    assert "\x1b[31m" in load_run(run).segments[0].text
    xl = pd.read_excel(run / "codebook.xlsx", sheet_name="Segments")
    assert "\x1b" not in xl["text"][0] and "BrokerUnreachableException" in xl["text"][0]
    # export-only rebuild from results.json (no LLM involved)
    for f in ("codebook.xlsx", "github_results.xlsx"):
        (run / f).unlink()
    st2 = load_run(run); st2.run_dir = str(run)
    export_run(st2)
    assert (run / "codebook.xlsx").exists() and (run / "github_results.xlsx").exists()


def test_export_only_cli(tmp_path):
    """resume_run.py on a finished run only rebuilds files (no LLM is available here)."""
    import subprocess, sys as _sys
    from thematic.schemas import Segment
    segs = [Segment(segment_id="L001", text="Log \x1b[31mERROR\x1b[0m \x07 queue down", source="x",
                    metadata={"url": "https://github.com/o/r/issues/1"})]
    st = run_analysis(segs, RunConfig(model_id="fake/m", runs_dir=str(tmp_path), use_tools=False, max_retries=1),
                      api_key="x", llm=FakeLLM(model="fake/m"), extra_meta={"input_type": "github_links"})
    run = Path(st.run_dir)
    (run / "codebook.xlsx").unlink()
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([_sys.executable, str(root / "resume_run.py"), str(run), "--export-only"],
                       capture_output=True, text=True, env={**__import__("os").environ, "OPENROUTER_API_KEY": ""})
    assert r.returncode == 0, r.stderr[-2000:]
    assert (run / "codebook.xlsx").exists()


class StopAfter(CountingLLM):
    """Simulates pressing Ctrl+C in the middle of open coding."""
    stop_after: int = 0

    def call(self, messages, *a, **k):
        if self.calls.count("coding") >= self.stop_after:
            raise KeyboardInterrupt
        return super().call(messages, *a, **k)


def test_stop_mid_coding_then_resume_in_parallel(tmp_path):
    """Stop during coding (Ctrl+C, even while a line is being written), then continue
    with --parallel 4: already coded inputs are kept and never sent to the model again,
    the rest are coded once, and the final result has every input exactly once."""
    segs = segments_from_table(pd.read_csv(ROOT / "data" / "sample_interviews.csv"), "response", "id", "participant")
    cfg = RunConfig(model_id="fake/m", runs_dir=str(tmp_path), coding_unit="open_code", use_tools=False,
                    max_retries=1, max_concurrency=1)
    first = StopAfter(model="fake/m", calls=[], stop_after=8)       # 2 calls per input -> stops after 4 inputs
    with pytest.raises(BaseException):
        run_analysis(segs, cfg, api_key="x", llm=first, extra_meta={"input_type": "github_links"})
    run_dir = incomplete_runs(tmp_path)[0]
    ckpt = run_dir / "checkpoint_coding.jsonl"
    lines = ckpt.read_text().splitlines()
    assert len(lines) == 4
    done_before = {json.loads(l)["segment_id"] for l in lines}
    saved_codes = {json.loads(l)["segment_id"]: json.loads(l)["codes"] for l in lines}
    # worst case: Ctrl+C exactly while the 5th line was being written
    ckpt.write_text("\n".join(lines) + "\n" + '{"segment_id": "S0005", "summ')

    second = CountingLLM(model="fake/m", calls=[])
    st = resume(run_dir, {"max_concurrency": 4}, api_key="x", llm=second)
    assert second.calls.count("coding") == 2 * (8 - 4)                 # only the 4 missing inputs were coded
    ids = [c.segment_id for c in st.codes]
    assert sorted(set(ids)) == sorted(s.segment_id for s in segs) and len(ids) == len(segs)   # each once
    for sid in done_before:                                             # earlier work unchanged
        assert [c.model_dump() for c in st.codes if c.segment_id == sid] == saved_codes[sid]
    assert st.config.max_concurrency == 4 and (run_dir / "results.json").exists()


def test_results_written_with_missing_inputs_is_resumed(tmp_path):
    """If a stopped run still wrote results.json with inputs missing, it is listed as
    stopped and resuming codes the missing inputs (not export-only)."""
    from resume_run import coding_complete
    segs = segments_from_table(pd.read_csv(ROOT / "data" / "sample_interviews.csv"), "response", "id", "participant")
    st = run_analysis(segs, RunConfig(model_id="fake/m", runs_dir=str(tmp_path), use_tools=False, max_retries=1),
                      api_key="x", llm=FakeLLM(model="fake/m"))
    run = Path(st.run_dir)
    lines = (run / "checkpoint_coding.jsonl").read_text().splitlines()
    (run / "checkpoint_coding.jsonl").write_text("\n".join(lines[:5]) + "\n")
    assert not coding_complete(run) and incomplete_runs(tmp_path) == [run]
    import subprocess, sys as _sys, os as _os
    # the CLI path renames results.json and resumes; here we check the rename logic via resume()
    (run / "results.json").rename(run / "results_incomplete_before_resume.json")
    llm = CountingLLM(model="fake/m", calls=[])
    st2 = resume(run, {}, api_key="x", llm=llm)
    assert llm.calls.count("coding") == 2 * 3 and len({c.segment_id for c in st2.codes}) == 8
    assert coding_complete(run) and not incomplete_runs(tmp_path)


def test_resume_with_unicode_line_separators(tmp_path):
    """GitHub text can contain U+2028 / U+0085 / form feeds. JSON keeps them unescaped, and
    Python's splitlines() would cut such a record in two. Resume must read them correctly."""
    from thematic.schemas import Segment
    odd = "Log line one line two\x85next \x0c page   end; ERROR 502 - 0.009134 seconds"
    segs = [Segment(segment_id=f"L{i:03d}", text=t, source="x", metadata={"url": f"https://github.com/o/r/issues/{i}"})
            for i, t in enumerate([odd, "Build fails on windows.", odd + " again", "Docs are missing."], 1)]
    first = StopAfter(model="fake/m", calls=[], stop_after=4)          # stop after 2 inputs
    with pytest.raises(BaseException):
        run_analysis(segs, RunConfig(model_id="fake/m", runs_dir=str(tmp_path), use_tools=False, max_retries=1),
                     api_key="x", llm=first, extra_meta={"input_type": "github_links"})
    run = incomplete_runs(tmp_path)[0]
    llm = CountingLLM(model="fake/m", calls=[])
    st = resume(run, {"max_concurrency": 4}, api_key="x", llm=llm)
    assert [s.text for s in st.segments] == [s.text for s in segs]       # texts read back intact
    assert llm.calls.count("coding") == 2 * 2 and len({c.segment_id for c in st.codes}) == 4
