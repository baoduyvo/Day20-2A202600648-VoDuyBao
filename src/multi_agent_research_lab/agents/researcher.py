"""Researcher agent skeleton."""

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentResult, AgentName
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient
from multi_agent_research_lab.services.search_client import SearchClient


class ResearcherAgent(BaseAgent):
    """Collects sources and creates concise research notes."""

    name = "researcher"

    def __init__(self):
        self.search_client = SearchClient()
        self.llm_client = LLMClient()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.sources` and `state.research_notes`."""
        query = state.request.query
        max_sources = state.request.max_sources
        
        # 1. Search for sources
        sources = self.search_client.search(query, max_results=max_sources)
        state.sources.extend(sources)
        
        # 2. Compile sources into text for LLM
        sources_text = "\n\n".join([f"Source: {s.title} ({s.url})\nContent: {s.snippet}" for s in sources])
        
        # 3. Use LLM to summarize and create research notes
        system_prompt = "You are a professional researcher. Summarize the provided sources to answer the user's query. Include citations."
        user_prompt = f"Query: {query}\n\nSources:\n{sources_text}\n\nPlease provide detailed research notes based strictly on the sources above."
        
        response = self.llm_client.complete(system_prompt, user_prompt)
        state.research_notes = response.content
        
        # 4. Add trace and result
        state.add_trace_event("researcher_run", {"cost_usd": response.cost_usd, "sources_count": len(sources)})
        state.agent_results.append(AgentResult(
            agent=AgentName.RESEARCHER,
            content=response.content,
            metadata={"cost_usd": response.cost_usd}
        ))
        
        return state
