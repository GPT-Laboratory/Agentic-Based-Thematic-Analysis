"""
Continue a run that stopped (e.g. out of credit, internet lost, Mac went to sleep).

Inputs and settings are read from the run folder itself (segments.jsonl and
run_config.json), so the run continues with exactly the same data and settings.
Inputs that were already coded (checkpoint_coding.jsonl) are NOT sent to the model
again - only the remaining steps are run.

Examples
  python resume_run.py                      # list runs that can be resumed
  python resume_run.py runs/20261118-233200_openai-gpt-5.6-sol_ab12cd \\
         --batch-size 800 --max-tokens 16000

If the analysis already finished (results.json exists) but an output file is
missing, e.g. the Excel step crashed, the files are re-created from results.json
with NO model calls:
  python resume_run.py runs/<run_id> --export-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from thematic.export import export_run, input_results_df, load_run, write_results_excel  # noqa: E402
from thematic.flow import run_analysis  # noqa: E402
from thematic.schemas import RunConfig, Segment  # noqa: E402


def _count_lines(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(1 for l in open(p, encoding="utf-8") if l.strip())


def coding_complete(run_dir: Path) -> bool:
    """True when every input of the run has a saved coding result."""
    run_dir = Path(run_dir)
    return _count_lines(run_dir / "checkpoint_coding.jsonl") >= _count_lines(run_dir / "segments.jsonl") > 0


def incomplete_runs(runs_dir: Path) -> list[Path]:
    """Run folders with saved coding progress but no final results - or with a results
    file written although some inputs were never coded (e.g. the app was stopped)."""
    if not runs_dir.exists():
        return []
    return sorted([p for p in runs_dir.iterdir()
                   if (p / "checkpoint_coding.jsonl").exists()
                   and (not (p / "results.json").exists() or not coding_complete(p))],
                  reverse=True)


def resume(run_dir: str | Path, overrides: dict | None = None, api_key: str | None = None,
           llm=None, progress=None):
    run_dir = Path(run_dir).resolve()
    saved = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    segments = [Segment.model_validate_json(line)
                for line in (run_dir / "segments.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    cfg = RunConfig(**{**saved["config"], **(overrides or {}),
                       "resume_run_id": run_dir.name, "runs_dir": str(run_dir.parent)})
    meta = saved.get("meta", {})
    extra = {k: meta[k] for k in ("input_type", "failed_links") if k in meta}
    extra["resumed"] = True
    return run_analysis(segments, cfg, api_key=api_key, progress=progress, llm=llm, extra_meta=extra)


def main() -> None:
    ap = argparse.ArgumentParser(description="Resume a stopped thematic-analysis run")
    ap.add_argument("run_dir", nargs="?", help="run folder, e.g. runs/20261118-..._openai-gpt-5.6-sol_ab12cd")
    ap.add_argument("--batch-size", type=int, help="codes / key points per sub-categorization call (e.g. 800)")
    ap.add_argument("--max-tokens", type=int, help="max output tokens per model call (e.g. 16000)")
    ap.add_argument("--excel", help="also write the results table to this .xlsx")
    ap.add_argument("--parallel", type=int,
                    help="inputs coded at the same time (e.g. 4). Faster; does not change the results")
    ap.add_argument("--export-only", action="store_true",
                    help="no model calls: re-create Excel / CSV / report files from results.json")
    a = ap.parse_args()

    if not a.run_dir:
        runs = incomplete_runs(ROOT / "runs")
        if not runs:
            print("No stopped runs found in runs/.")
        for p in runs:
            n_done = sum(1 for _ in open(p / "checkpoint_coding.jsonl", encoding="utf-8"))
            n_all = sum(1 for _ in open(p / "segments.jsonl", encoding="utf-8"))
            print(f"{p.relative_to(ROOT)}   coded {n_done}/{n_all} inputs")
        return

    rd = Path(a.run_dir)
    if (rd / "results.json").exists() and not a.export_only and not coding_complete(rd):
        # results were written although inputs are missing (run stopped): keep that file aside
        # and continue coding the missing inputs instead of treating the run as finished
        (rd / "results.json").rename(rd / "results_incomplete_before_resume.json")
        print("Some inputs were not coded yet - continuing the run.")
    if a.export_only or (rd / "results.json").exists():
        # The analysis is finished: never call the model again, only rebuild the files.
        if not (rd / "results.json").exists():
            sys.exit(f"{rd / 'results.json'} not found: the analysis did not finish. "
                     f"Run without --export-only to resume it.")
        print("Analysis already finished - re-creating the output files from results.json "
              "(no model calls, no cost).")
        st = load_run(rd)
        st.run_dir = str(rd.resolve())
        export_run(st)
        if a.excel:
            write_results_excel(input_results_df(st), a.excel, failed=st.meta.get("failed_links") or None,
                                info={"model": st.config.model_id, "run_id": st.run_id})
            print(f"Excel: {a.excel}")
        print(json.dumps(st.audit, indent=2))
        print(f"Done: {rd}  (codebook.xlsx, github_results.xlsx / results_table.xlsx, CSVs, report.md)")
        return

    overrides = {}
    if a.batch_size:
        overrides["code_batch_size"] = a.batch_size
    if a.max_tokens:
        overrides["max_tokens"] = a.max_tokens
    if a.parallel:
        overrides["max_concurrency"] = a.parallel
    st = resume(a.run_dir, overrides, progress=lambda s, d, t, m: print(f"[{s}] {d}/{t} {m}"))
    print(json.dumps(st.audit, indent=2))
    if a.excel:
        write_results_excel(input_results_df(st), a.excel, failed=st.meta.get("failed_links") or None,
                            info={"model": st.config.model_id, "run_id": st.run_id})
        print(f"Excel: {a.excel}")
    print(f"Results: {st.run_dir}  (codebook.xlsx, github_results.xlsx, report.md)")


if __name__ == "__main__":
    main()
