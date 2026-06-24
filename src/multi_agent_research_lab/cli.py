"""Command-line entrypoint for the lab starter."""

from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import StudentTodoError
from multi_agent_research_lab.core.schemas import ResearchQuery, AgentResult, AgentName
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.logging import configure_logging

app = typer.Typer(help="Multi-Agent Research Lab starter CLI")
console = Console()


def _init() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)


@app.command()
def baseline(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run a minimal single-agent baseline placeholder."""

    _init()
    request = ResearchQuery(query=query)
    state = ResearchState(request=request)
    from multi_agent_research_lab.services.llm_client import LLMClient
    from multi_agent_research_lab.evaluation.benchmark import BenchmarkMetrics
    from time import perf_counter
    
    llm = LLMClient()
    system_prompt = "You are a helpful research assistant. Answer the query directly."
    
    started = perf_counter()
    response = llm.complete(system_prompt, query)
    latency = perf_counter() - started
    
    state.final_answer = response.content
    state.agent_results.append(
        AgentResult(agent=AgentName.WRITER, content=response.content, metadata={"cost_usd": response.cost_usd})
    )
    
    metrics = BenchmarkMetrics(
        run_name="baseline",
        latency_seconds=latency,
        estimated_cost_usd=response.cost_usd,
        quality_score=5.0
    )
    
    console.print(Panel.fit(state.final_answer, title="Single-Agent Baseline"))
    console.print(metrics.model_dump_json(indent=2))


@app.command("multi-agent")
def multi_agent(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run the multi-agent workflow skeleton."""

    _init()
    state = ResearchState(request=ResearchQuery(query=query))
    workflow = MultiAgentWorkflow()
    try:
        result = workflow.run(state)
    except StudentTodoError as exc:
        console.print(Panel.fit(str(exc), title="Expected TODO", style="yellow"))
        raise typer.Exit(code=2) from exc
    console.print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    app()
