"""Small CLI for exercising the durable Phase 1 graph."""

from __future__ import annotations

import argparse
import json

from talent_scout.graph import build_graph


def main() -> None:
    parser = argparse.ArgumentParser(description="TalentScout AI Phase 1")
    parser.add_argument("--role", required=True)
    parser.add_argument("--location")
    parser.add_argument("--seniority")
    parser.add_argument("--thread-id", required=True)
    parser.add_argument("--user-id", help="Optional stable ID for explicit preference memory.")
    args = parser.parse_args()
    graph = build_graph()
    state = graph.invoke({"user_id": args.user_id, "request": {"role": args.role, "location": args.location, "seniority": args.seniority}, "broaden_attempts": 0}, {"configurable": {"thread_id": args.thread_id}})
    print(json.dumps(state, indent=2, default=str))
    print("If the graph interrupted, resume from Python with talent_scout.graph.resume(graph, thread_id, payload).")


if __name__ == "__main__":
    main()
