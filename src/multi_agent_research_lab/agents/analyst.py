"""Analyst agent skeleton."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentResult, AgentName
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient


class AnalystAgent(BaseAgent):
    """Turns research notes into structured insights."""

    name = "analyst"

    def __init__(self):
        self.llm_client = LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.analysis_notes`."""
        if not state.research_notes:
            return state

        system_prompt = "You are a critical research analyst. Review the provided research notes. Extract key claims, compare viewpoints, and flag weak evidence or missing information."
        user_prompt = f"Research Notes:\n{state.research_notes}\n\nPlease provide your critical analysis."
        
        response = self.llm_client.complete(system_prompt, user_prompt)
        state.analysis_notes = response.content
        
        state.add_trace_event("analyst_run", {"cost_usd": response.cost_usd})
        state.agent_results.append(AgentResult(
            agent=AgentName.ANALYST,
            content=response.content,
            metadata={"cost_usd": response.cost_usd}
        ))
        
        return state
