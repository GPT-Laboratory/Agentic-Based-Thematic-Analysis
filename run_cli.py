"""
Command-line runner (useful for batch experiments / servers).

Examples
  python run_cli.py --data data/sample_interviews.csv --text-col response \
      --id-col id --participant-col participant \
      --model openai/gpt-5.6-sol --model anthropic/claude-sonnet-5.5 \
      --rq "How do employees experience remote work?"

  python run_cli.py --data interviews/*.docx --segment speaker_turn --model google/gemini-3.1-pro-preview

  # GitHub links (inline or a .txt file with one link per line) -> Excel
  python run_cli.py --github https://github.com/owner/repo https://github.com/owner/repo/issues/12 \
      --model anthropic/claude-sonnet-5.5 --excel results.xlsx
  python run_cli.py --github-file links.txt --model openai/gpt-5.6-sol

  # key points (exact text from the input) instead of open codes
  python run_cli.py --github-file links.txt --model openai/gpt-5.6-sol --coding-unit key_point \
      --columns key_point subcategory category --excel results.xlsx
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from thematic.data_loader import read_table, segments_from_table, segments_from_texts  # noqa: E402
from thematic.export import input_results_df, write_results_excel  # noqa: E402
from thematic.github_loader import clean_links, segments_from_github  # noqa: E402
from thematic.flow import run_analysis  # noqa: E402
from thematic.schemas import RunConfig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Agentic thematic analysis (CrewAI + OpenRouter)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", nargs="+", help="CSV/XLSX file or TXT/DOCX/MD files")
    src.add_argument("--github", nargs="+", help="one or more GitHub links")
    src.add_argument("--github-file", help="text file with GitHub links (one per line)")
    ap.add_argument("--github-token", default=None, help="optional; else GITHUB_TOKEN env var")
    ap.add_argument("--max-chars", type=int, default=30000, help="max characters per GitHub link")
    ap.add_argument("--excel", help="also write link | summary | code | sub-category | category to this .xlsx")
    ap.add_argument("--text-col"); ap.add_argument("--id-col"); ap.add_argument("--participant-col")
    ap.add_argument("--segment", default="paragraph",
                    choices=["paragraph", "speaker_turn", "word_window", "whole"])
    ap.add_argument("--model", action="append", required=True, help="OpenRouter slug; repeatable")
    ap.add_argument("--rq", default="What are the main experiences expressed by participants?")
    ap.add_argument("--context", default="")
    ap.add_argument("--language", default="English")
    ap.add_argument("--coding-mode", default="single", choices=["single", "multiple"])
    ap.add_argument("--max-codes", type=int, default=3, help="max codes / key points per input")
    ap.add_argument("--coding-unit", default="open_code", choices=["open_code", "key_point"],
                    help="open_code = short label; key_point = exact passage copied from the input")
    ap.add_argument("--columns", nargs="+", default=None,
                    choices=["summary", "open_code", "key_point", "subcategory", "category"],
                    help="output columns (default: summary, open code / key point, subcategory, category)")
    ap.add_argument("--no-summarizer", action="store_true", help="do not run Agent 1 (Summarizer)")
    ap.add_argument("--no-model-check", action="store_true", help="skip the model ID / served-model check")
    ap.add_argument("--batch-size", type=int, default=800, help="codes / key points per sub-categorization call")
    ap.add_argument("--max-tokens", type=int, default=16000, help="max output tokens per model call")
    ap.add_argument("--target-categories", default="3-7", help='e.g. "12-16"')
    ap.add_argument("--max-label-words", type=int, default=2, help="max words in sub-category/category names")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-tools", action="store_true")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=1, help="repeat each model N times (stability tests)")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--resume", help="run_id to resume")
    ap.add_argument("--verbose", action="store_true", help="print every CrewAI agent step")
    a = ap.parse_args()

    extra_meta = None
    if a.github or a.github_file:
        links = clean_links(" ".join(a.github) if a.github else Path(a.github_file).read_text())
        segs, failed = segments_from_github(links, token=a.github_token, max_chars=a.max_chars)
        failed_rows = [{"GitHub link": f.url, "error": f.error} for f in failed]
        for f in failed_rows:
            print(f"! could not read {f['GitHub link']}: {f['error']}")
        if not segs:
            sys.exit("No GitHub link could be read")
        extra_meta = {"input_type": "github_links", "failed_links": failed_rows}
        files = []
    else:
        files = [f for pat in a.data for f in glob.glob(pat)]
    if extra_meta:
        pass
    elif not files:
        sys.exit("No input files found")
    elif len(files) == 1 and Path(files[0]).suffix.lower() in (".csv", ".xlsx", ".xls"):
        if not a.text_col:
            sys.exit("--text-col is required for tables")
        df = read_table(files[0], Path(files[0]).read_bytes())
        segs = segments_from_table(df, a.text_col, a.id_col, a.participant_col, Path(files[0]).name)
    else:
        segs = segments_from_texts([(Path(f).name, Path(f).read_bytes()) for f in files], a.segment)
    print(f"{len(segs)} segments loaded")

    for model in a.model:
        for r in range(a.repeat):
            cfg = RunConfig(model_id=model, research_question=a.rq, study_context=a.context,
                            output_language=a.language, coding_mode=a.coding_mode,
                            max_codes_per_segment=a.max_codes, temperature=a.temperature,
                            seed=a.seed, use_tools=not a.no_tools, max_concurrency=a.concurrency,
                            runs_dir=a.runs_dir, resume_run_id=a.resume, verbose=a.verbose,
                            coding_unit=a.coding_unit, use_summarizer=not a.no_summarizer,
                            verify_model=not a.no_model_check,
                            code_batch_size=a.batch_size, max_tokens=a.max_tokens,
                            target_categories=a.target_categories, max_label_words=a.max_label_words,
                            output_columns=a.columns or (
                                ["summary", "key_point" if a.coding_unit == "key_point" else "open_code",
                                 "subcategory", "category"]))
            print(f"\n=== {model} · {a.coding_unit} (repeat {r + 1}/{a.repeat}) ===")
            st = run_analysis(segs, cfg, progress=lambda s, d, t, m: print(f"[{s}] {d}/{t} {m}"),
                              extra_meta=extra_meta)
            mc = st.meta.get("model_check") or {}
            if mc:
                print(f"Model check: requested {mc.get('requested_model')} -> served by "
                      f"{mc.get('served_model')} via {mc.get('provider') or '?'}")
            if a.excel:
                out = Path(a.excel)
                if len(a.model) > 1 or a.repeat > 1:
                    out = out.with_name(f"{out.stem}_{model.replace('/', '-')}_{r + 1}{out.suffix}")
                write_results_excel(input_results_df(st), out,
                                    failed=(extra_meta or {}).get("failed_links"),
                                    info={"model": model, "run_id": st.run_id})
                print(f"Excel: {out}")
            print(json.dumps(st.audit, indent=2))
            print(f"Results: {st.run_dir}")


if __name__ == "__main__":
    main()
