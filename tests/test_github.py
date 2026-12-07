"""GitHub-link input -> link | summary | code | sub-category | category (offline)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from fake_llm import FakeLLM  # noqa: E402
from thematic.export import input_results_df, write_results_excel  # noqa: E402
from thematic.flow import run_analysis  # noqa: E402
from thematic.github_loader import GitHubFetcher, clean_links, parse_github_url, segments_from_github  # noqa: E402
from thematic.schemas import RunConfig  # noqa: E402


@pytest.mark.parametrize("url,kind", [
    ("https://github.com/crewAIInc/crewAI", "repo"),
    ("https://github.com/crewAIInc/crewAI.git", "repo"),
    ("https://github.com/o/r/tree/main/docs", "repo"),
    ("https://github.com/o/r/blob/main/docs/a.md", "file"),
    ("https://raw.githubusercontent.com/o/r/main/a.md", "raw"),
    ("https://github.com/o/r/issues/12", "issue"),
    ("https://github.com/o/r/pull/7", "pull"),
    ("https://github.com/o/r/discussions/3", "discussion"),
    ("https://gist.github.com/user/abc123", "gist"),
])
def test_parse(url, kind):
    assert parse_github_url(url)["kind"] == kind


def test_parse_rejects_other_sites():
    with pytest.raises(ValueError):
        parse_github_url("https://example.com/a/b")


def test_clean_links():
    raw = "https://github.com/o/r, https://github.com/o/r/issues/1\nhttps://github.com/o/r  junk text"
    assert clean_links(raw) == ["https://github.com/o/r", "https://github.com/o/r/issues/1"]


class FakeFetcher(GitHubFetcher):
    TEXTS = {
        "https://github.com/o/r/issues/1": "Title: Install fails\nOpened by a:\nThe installer crashes on Windows and the docs do not explain the error at all.",
        "https://github.com/o/r/issues/2": "Title: Great tool\nOpened by b:\nThis library saved our team weeks of work, but the API changes too often between versions.",
        "https://github.com/o/r": "Repository description: a demo\n\nThis project helps researchers analyse interviews with large language models quickly.",
    }

    def fetch(self, url):
        from thematic.github_loader import LinkResult
        if url in self.TEXTS:
            return LinkResult(url=url, kind="issue", title=url, text=self.TEXTS[url])
        return LinkResult(url=url, kind="?", error="not found (private, deleted, or wrong link)")


def test_github_links_end_to_end(tmp_path):
    links = list(FakeFetcher.TEXTS) + ["https://github.com/o/missing/issues/9"]
    segs, failed = segments_from_github(links, fetcher=FakeFetcher())
    assert [s.segment_id for s in segs] == ["L001", "L002", "L003"] and len(failed) == 1
    failed_rows = [{"GitHub link": f.url, "error": f.error} for f in failed]
    st = run_analysis(segs, RunConfig(model_id="fake/m", runs_dir=str(tmp_path), use_tools=False),
                      api_key="x", llm=FakeLLM(model="fake/m"),
                      extra_meta={"input_type": "github_links", "failed_links": failed_rows})
    df = input_results_df(st)
    assert list(df.columns) == ["GitHub link", "Summary", "Open code", "Sub-category", "Category"]
    assert df["GitHub link"].tolist() == list(FakeFetcher.TEXTS)   # same order as input, one row each
    assert (df["Summary"] != "").all() and (df["Category"] != "(unassigned)").all()
    # Excel written by the run + a standalone one
    xl = Path(st.run_dir) / "github_results.xlsx"
    assert xl.exists()
    back = pd.read_excel(xl, sheet_name=None)
    assert list(back["Results"].columns) == list(df.columns)
    assert "Failed links" in back
    out = write_results_excel(df, tmp_path / "x.xlsx")
    assert pd.read_excel(out).shape == df.shape


def test_pasted_text_output_and_short_labels(tmp_path):
    from thematic.schemas import Segment
    texts = ["I love the flexibility of remote work every single day.",
             "My manager does not trust us when we are not in the office."]
    segs = [Segment(segment_id=f"T{i:03d}", text=t, source="pasted text",
                    metadata={"input_label": f"Text {i}"}) for i, t in enumerate(texts, 1)]
    st = run_analysis(segs, RunConfig(model_id="fake/m", runs_dir=str(tmp_path), use_tools=False,
                                      max_label_words=2),
                      api_key="x", llm=FakeLLM(model="fake/m"), extra_meta={"input_type": "text"})
    df = input_results_df(st)
    assert list(df.columns) == ["Source", "Input text", "Summary", "Open code", "Sub-category", "Category"]
    assert df["Source"].tolist() == ["Text 1", "Text 2"] and df["Input text"].tolist() == texts
    assert (Path(st.run_dir) / "results_table.xlsx").exists()
    assert st.audit["long_subcategory_names"] == [] and st.audit["long_category_names"] == []
    # the limit is passed into the agents' prompts
    log = (Path(st.run_dir) / "logs" / "subcategory_crew.log.txt").read_text()
    assert "at most 2 word(s)" in " ".join(log.split())
