"""Sub-categorization crew: Agent 3 (Sub-category Developer)."""

from __future__ import annotations

from typing import Any, Optional

from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task

from ...schemas import SubCategoryOutput


@CrewBase
class SubCategoryCrew:
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    def __init__(self, llm: Any, verbose: bool = False, max_retries: int = 3,
                 log_file: Optional[str] = None) -> None:
        self.llm = llm
        self.verbose = verbose
        self.max_retries = max_retries
        self.log_file = log_file

    @agent
    def subcategory_developer(self) -> Agent:
        return Agent(
            config=self.agents_config["subcategory_developer"],
            llm=self.llm,
            allow_delegation=False,
            max_iter=5,
            max_retry_limit=self.max_retries,
            verbose=self.verbose,
        )

    @task
    def build_subcategories(self) -> Task:
        return Task(config=self.tasks_config["build_subcategories"],
                    output_pydantic=SubCategoryOutput)

    @crew
    def crew(self) -> Crew:
        kwargs: dict[str, Any] = {}
        if self.log_file:
            kwargs["output_log_file"] = self.log_file
        return Crew(agents=self.agents, tasks=self.tasks,
                    process=Process.sequential, verbose=self.verbose, **kwargs)
