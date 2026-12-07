# LLM-Based Agentic System for Thematic Analysis

This repository contains the code of an **LLM-based agentic system for thematic
analysis**.

The LLM-based agentic system is built with [CrewAI](https://www.crewai.com/) and
follows the main phases of thematic analysis (Braun & Clarke, 2006). Four
specialised agents turn raw qualitative data into a traceable hierarchy:

```
data item ──► summary ──► open code / key point ──► sub-category ──► category
              Agent 1        Agent 2                  Agent 3          Agent 4
```

All LLMs are called through [OpenRouter](https://openrouter.ai) with **one API
key**, so the same system can be run with different LLMs (e.g. GPT-5.6 Sol,
Claude Opus 5.5, Gemini 4 Carbon) using identical prompts and settings.

---

## Repository structure

```
.
├── app.py                  Streamlit user interface
├── run_cli.py              command-line runner
├── resume_run.py           continue a stopped run / rebuild output files
├── config/models.yaml      LLM presets (OpenRouter model IDs) and defaults
├── data/                   small demo dataset
├── src/thematic/
│   ├── flow.py             CrewAI Flow that orchestrates the four agents
│   ├── crews/              one crew per phase; prompts in config/*.yaml
│   ├── schemas.py          structured output of every agent (Pydantic)
│   ├── tools.py            quote / key-point verification tool
│   ├── llm.py              OpenRouter access and model check
│   ├── github_loader.py    GitHub links -> data items
│   ├── data_loader.py      CSV / XLSX / TXT / DOCX input
│   ├── validation.py       audit metrics
│   └── export.py           Excel, CSV, JSON and Markdown output
└── tests/                  offline tests with a fake LLM (no API cost)
```

---

## 1. Agents

| # | Agent | Input | Output |
|---|-------|-------|--------|
| 1 | Summarizer | one data item | short summary |
| 2 | Open Coder **or** Key Point Extractor | data item + summary | an open code (short label) **or** a key point copied verbatim from the data item |
| 3 | Sub-category Developer | all codes / key points | sub-categories with definitions |
| 4 | Category Developer | all sub-categories | categories (themes) with definitions |

* Agents are defined in YAML (role, goal, backstory) and built with CrewAI's
  `@CrewBase`, `@agent`, `@task` and `@crew`. A CrewAI **Flow** orchestrates the
  crews and holds the shared state.
* Every task returns **structured output** validated against a Pydantic schema.
* IDs of data items, codes, sub-categories and categories are assigned by the
  code, not by the LLM. Invented or duplicated IDs are discarded and logged.
* Key points are checked against the data item and labelled `exact`,
  `repaired` or `not_found`.
* All prompts are in `src/thematic/crews/*/config/agents.yaml` and `tasks.yaml`.

## 2. Installation

Python 3.12 is recommended (tested with crewai 1.15.28).

```bash
# Apple-silicon Mac with Anaconda/Miniconda:
CONDA_SUBDIR=osx-arm64 conda create -n thematic python=3.12 -y
conda activate thematic
# (other systems: python -m venv .venv && source .venv/bin/activate)

pip install -r requirements.txt
cp .env.example .env        # then put your OpenRouter key into .env
python -m pytest tests -q   # offline tests, no API cost
```

`.env` contains:

```
OPENROUTER_API_KEY=your-key-here
GITHUB_TOKEN=               # optional: higher GitHub rate limit, private repos
```

> **Never commit `.env`.** It is listed in `.gitignore`.

## 3. Running the system

**User interface**

```bash
streamlit run app.py
```

1. Choose the LLM(s) in the sidebar and click **Test connection**.
2. In **🔎 Analyse**, choose the input type: GitHub links, pasted text or an
   uploaded file (CSV / XLSX / TXT / DOCX).
3. Choose what Agent 2 produces (**open codes** or **key points**), the output
   columns, and enter the research question.
4. Press **▶ Run analysis**. Results appear on screen and/or as an Excel file.
5. Earlier runs can be opened in **📊 Results** and compared in
   **⚖️ Compare runs**.

**Command line**

```bash
# GitHub links (one per line in links.txt), key points, Excel output
python run_cli.py --github-file links.txt \
  --model openai/gpt-5.6-sol --model anthropic/claude-opus-5.5 --model google/gemini-4-carbon \
  --coding-unit key_point \
  --rq "What types of issues do developers face in open-source microservices systems?" \
  --max-tokens 32000 --batch-size 800 --max-label-words 2 --target-categories 3-7 \
  --concurrency 4 --excel results.xlsx

# CSV / XLSX table
python run_cli.py --data data/sample_interviews.csv --text-col response \
  --id-col id --participant-col participant --model openai/gpt-5.6-sol
```

Run `python run_cli.py --help` for all options.

## 4. Stopped runs and output files

Every data item is saved as soon as it is coded (`checkpoint_coding.jsonl`), so
a run that stops (credit limit, network error, computer asleep) can be continued
without repeating or changing completed work:

```bash
python resume_run.py                         # lists stopped runs and their progress
python resume_run.py runs/<run_folder> --parallel 4
```

If an analysis finished but an output file is missing, rebuild all files from
the saved `results.json` without any model calls:

```bash
python resume_run.py runs/<run_folder> --export-only
```

## 5. Output of a run

Each run creates a folder `runs/<date-time>_<model>_<id>/` with:

| File | Content |
|------|---------|
| `github_results.xlsx` / `results_table.xlsx` | one row per data item: link or text, summary, code / key point, sub-category, category |
| `codebook.xlsx` | hierarchy, categories, sub-categories, codes, data items, audit, ID issues, run information |
| `results.json` | complete results |
| `report.md` | readable summary of the categories |
| `run_config.json` | model ID, all settings, copy of all prompts, software versions, SHA-256 of the input data, model check (which model and provider answered), timestamps |
| `segments.jsonl`, `checkpoint_coding.jsonl` | input data items and saved progress (used by `resume_run.py`) |

## 6. Settings used in the study

| Setting | Value |
|---------|-------|
| LLMs | `openai/gpt-5.6-sol`, `anthropic/claude-opus-5.5`, `google/gemini-4-carbon` |
| Temperature | 0 |
| Seed | 42 |
| Max output tokens | 32,000 |
| Codes per input | 1 (single) |
| Batch size (sub-categorisation) | 800 |
| Max words in sub-category / category names | 2 |
| Target number of categories | 3–7 |

The exact settings of every run are stored in its `run_config.json`.

---

## 7. Notes and limitations

* **Data privacy:** data items are sent to the model providers through
  OpenRouter. Do not process sensitive data without the necessary approvals.
* **Reproducibility:** temperature 0 and a fixed seed are used, but LLM outputs
  are not guaranteed to be identical across repeated runs. Model versions offered
  by providers can change over time.
* **Token statistics:** the token and request counts in the audit are taken from
  CrewAI's usage counter, which accumulates over a run; they overestimate the
  real usage. Use the OpenRouter activity page for exact token usage and cost.
* **Human reference data** of the study are not included in this repository;
  they are available from the original publications.

---

## Citation

If you use this code, please cite our paper:

```bibtex
@article{<key>,
  title   = {<paper title>},
  author  = {<authors>},
  journal = {<venue>},
  year    = {<year>}
}
```

## License

<Add a license, e.g. MIT.>
