"""Writer agent skeleton."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentResult, AgentName
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient


class WriterAgent(BaseAgent):
    """Produces final answer from research and analysis notes."""

    name = "writer"

    def __init__(self):
        self.llm_client = LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.final_answer`."""
        if not state.research_notes:
            return state

        system_prompt = f"You are an expert technical writer. Synthesize a comprehensive answer for the target audience: {state.request.audience}. Include citations from the provided notes."
        user_prompt = f"Query: {state.request.query}\n\nResearch Notes:\n{state.research_notes}\n\nAnalysis Notes:\n{state.analysis_notes or 'None'}\n\nPlease write the final response."
        
        response = self.llm_client.complete(system_prompt, user_prompt)
        state.final_answer = response.content
        
        state.add_trace_event("writer_run", {"cost_usd": response.cost_usd})
        state.agent_results.append(AgentResult(
            agent=AgentName.WRITER,
            content=response.content,
            metadata={"cost_usd": response.cost_usd}
        ))
        
        return state
