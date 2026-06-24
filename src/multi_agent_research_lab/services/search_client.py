"""Search client abstraction for ResearcherAgent."""

from duckduckgo_search import DDGS
from multi_agent_research_lab.core.schemas import SourceDocument


class SearchClient:
    """Provider-agnostic search client skeleton."""

    def __init__(self):
        self.ddgs = DDGS()

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Search for documents relevant to a query."""
        results = self.ddgs.text(query, max_results=max_results)
        
        sources = []
        for r in results:
            sources.append(
                SourceDocument(
                    title=r.get("title", "No Title"),
                    url=r.get("href", ""),
                    snippet=r.get("body", "")
                )
            )
        return sources
