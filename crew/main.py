# crew/main.py
import sys
from pathlib import Path

# Support both `python -m crew.main` and direct `python crew/main.py` execution.
if __package__ in (None, ""):
    project_root = str(Path(__file__).resolve().parents[1])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from crewai import Crew

from crew.citations import validate_citations
from crew.tasks import task_answer, task_gather
from crew.tools import get_retrieved_links, reset_retrieval_state


def kickoff_query(query: str, domain_directive: str) -> str:
    reset_retrieval_state()
    crew = Crew(
        agents=[task_gather.agent, task_answer.agent],
        tasks=[task_gather, task_answer],
        verbose=True,
    )
    result = crew.kickoff(inputs={
        "query": query,
        "domain_directive": domain_directive,
    })
    report = validate_citations(str(result), get_retrieved_links())
    return report.text

if __name__ == "__main__":
    from crew.tasks import DOMAIN_DIRECTIVES

    q = "How do recent AI chip export controls affect global AI competitiveness?"
    ans = kickoff_query(q, DOMAIN_DIRECTIVES["general"])
    print("\n=== FINAL ANSWER ===\n")
    print(ans)
