"""Command-line entry point.

    python -m research_swarm.cli "How do state-space models compare to
    transformers for long-context reasoning?"
"""
from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from dotenv import load_dotenv

from research_swarm.graph import build_graph
from research_swarm.llm.backend import get_llm


def main(argv: Optional[List[str]] = None) -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(
        prog="research-swarm",
        description="Self-correcting multi-agent research assistant built on open models.",
    )
    parser.add_argument("query", help="The research question to investigate.")
    parser.add_argument("-o", "--output", default="report.md", help="Where to write the markdown report.")
    parser.add_argument("-n", "--sub-questions", type=int, default=3, help="Number of sub-questions to plan.")
    parser.add_argument("-i", "--max-iterations", type=int, default=2, help="Max planner/critic refine loops.")
    args = parser.parse_args(argv)

    llm = get_llm()
    app = build_graph(llm, num_sub_questions=args.sub_questions, max_iterations=args.max_iterations)

    final_state = app.invoke(
        {"query": args.query, "iteration": 0, "max_iterations": args.max_iterations}
    )

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(final_state["report"])

    print(f"Report written to {args.output} (critique score: {final_state.get('critique_score')}/10)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
