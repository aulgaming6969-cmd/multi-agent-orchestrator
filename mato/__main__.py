"""CLI entry point for MATO."""

import asyncio
import argparse
import os
import sys

from .orchestrator import Orchestrator
from .config import Config


def main():
    parser = argparse.ArgumentParser(
        prog="mato",
        description="Multi-Agent Task Orchestrator - AI agents collaborating on complex tasks"
    )
    parser.add_argument("task", help="Task description for the orchestrator")
    parser.add_argument("--agents", default="research,coder,reviewer",
                       help="Comma-separated list of agents to use")
    parser.add_argument("--model", default=None,
                       help="Override the default model")
    parser.add_argument("--max-tokens", type=int, default=5_000_000,
                       help="Maximum token budget for the task")
    parser.add_argument("--config", default="mato.yaml",
                       help="Path to config file")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose output")
    parser.add_argument("--stream", action="store_true", default=True,
                       help="Stream agent outputs in real-time")

    args = parser.parse_args()

    config = Config.load(args.config if os.path.exists(args.config) else None)

    if args.model:
        config.orchestrator_model = args.model

    api_key = os.environ.get("MIMO_API_KEY", "")
    base_url = os.environ.get("MIMO_BASE_URL", "https://platform.xiaomimimo.com/v1")

    if not api_key:
        print("Error: MIMO_API_KEY environment variable not set", file=sys.stderr)
        sys.exit(1)

    orchestrator = Orchestrator(
        api_key=api_key,
        base_url=base_url,
        model=config.orchestrator_model,
        config=config,
    )

    agent_names = [a.strip() for a in args.agents.split(",")]

    async def run():
        print(f"🚀 MATO - Multi-Agent Task Orchestrator v{__import__('mato').__version__}")
        print(f"📋 Task: {args.task}")
        print(f"🤖 Agents: {', '.join(agent_names)}")
        print(f"💰 Token Budget: {args.max_tokens:,}")
        print("─" * 60)

        result = await orchestrator.run(
            task=args.task,
            agents=agent_names,
            max_tokens=args.max_tokens,
            stream=args.stream,
            verbose=args.verbose,
        )

        print("\n" + "─" * 60)
        print("✅ Task Complete")
        print(f"📊 Tokens Used: {result.token_usage.total:,}")
        print(f"⏱️  Duration: {result.duration:.1f}s")
        print(f"🔄 Agent Calls: {result.agent_calls}")
        print("─" * 60)
        print("\n📝 Result:\n")
        print(result.summary)

    asyncio.run(run())


if __name__ == "__main__":
    main()
