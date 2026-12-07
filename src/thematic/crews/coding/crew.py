"""Coding crew, run once per data segment (sequential process).

    Agent 1  Summarizer          (optional)  -> summary + key points of the content
    Agent 2  Open Coder          (open-code mode)  -> short code(s) + verbatim quote
       or    Key Point Extractor (key-point mode)  -> verbatim key point(s) from the input

Agent 2 receives Agent 1's output as task context when the Summarizer is used.
"""

from __future__ import annotations

from typing import Any, Optional

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task

from ...schemas import CodingOutput, KeyPointOutput, SummaryOutput
from ...tools import QuoteVerifierTool


@CrewBase
class CodingCrew:
    """Summarize one segment (optional), then open-code it or extract its key point(s)."""

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(self, llm: Any, segment_text: str = "", use_tools: bool = True,
                 verbose: bool = False, max_retries: int = 3,
                 log_file: Optional[str] = None, coding_unit: str = "open_code",
                 use_summarizer: bool = True) -> None:
        self.llm = llm
        self.segment_text = segment_text
        self.use_tools = use_tools
        self.verbose = verbose
        self.max_retries = max_retries
        self.log_file = log_file
        self.coding_unit = coding_unit
        self.use_summarizer = use_summarizer

    def _tools(self) -> list:
        return [QuoteVerifierTool(source_text=self.segment_text)] if self.use_tools else []

    # ---- agents ---------------------------------------------------------------
    @agent
    def summarizer(self) -> Agent:
        return Agent(config=self.agents_config["summarizer"], llm=self.llm,
                     allow_delegation=False, max_iter=5,
                     max_retry_limit=self.max_retries, verbose=self.verbose)

    @agent
    def open_coder(self) -> Agent:
        return Agent(config=self.agents_config["open_coder"], llm=self.llm, tools=self._tools(),
                     allow_delegation=False, max_iter=8,
                     max_retry_limit=self.max_retries, verbose=self.verbose)

    @agent
    def key_point_extractor(self) -> Agent:
        return Agent(config=self.agents_config["key_point_extractor"], llm=self.llm,
                     tools=self._tools(), allow_delegation=False, max_iter=8,
                     max_retry_limit=self.max_retries, verbose=self.verbose)

    # ---- tasks ----------------------------------------------------------------
    @task
    def summarize_segment(self) -> Task:
        return Task(config=self.tasks_config["summarize_segment"], output_pydantic=SummaryOutput)

    @task
    def code_segment(self) -> Task:
        return Task(config=self.tasks_config["code_segment"], output_pydantic=CodingOutput)

    @task
    def extract_key_points(self) -> Task:
        return Task(config=self.tasks_config["extract_key_points"], output_pydantic=KeyPointOutput)

    # ---- crew -----------------------------------------------------------------
    @crew
    def crew(self) -> Crew:
        unit_task = self.extract_key_points() if self.coding_unit == "key_point" else self.code_segment()
        if self.use_summarizer:
            summary_task = self.summarize_segment()
            summary_task.context = []
            unit_task.context = [summary_task]          # Agent 2 sees Agent 1's summary
            tasks = [summary_task, unit_task]
        else:
            unit_task.context = []                      # no summary: Agent 2 works on the raw text
            tasks = [unit_task]
        agents = []
        for t in tasks:
            if t.agent not in agents:
                agents.append(t.agent)
        kwargs: dict[str, Any] = {"output_log_file": self.log_file} if self.log_file else {}
        return Crew(agents=agents, tasks=tasks, process=Process.sequential,
                    verbose=self.verbose, **kwargs)
