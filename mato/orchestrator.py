"""Main orchestrator - coordinates agents to solve complex tasks."""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Optional

from .agents import BaseAgent, AgentRole, AgentResult
from .agents.research import ResearchAgent
from .agents.coder import CoderAgent
from .agents.reviewer import ReviewerAgent
from .context import ContextStore
from .routing import TaskRouter
from .utils import TokenBudget, TokenUsage
from .config import Config


@dataclass
class OrchestratorResult:
    summary: str
    agent_results: list[AgentResult] = field(default_factory=list)
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    duration: float = 0.0
    agent_calls: int = 0
    routing_decisions: list = field(default_factory=list)


class Orchestrator:
    """Main orchestrator that coordinates multiple agents."""

    AGENT_REGISTRY = {
        "research": (ResearchAgent, AgentRole.RESEARCH),
        "coder": (CoderAgent, AgentRole.CODER),
        "reviewer": (ReviewerAgent, AgentRole.REVIEWER),
    }

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://platform.xiaomimimo.com/v1",
        model: str = "MiMo-Reasoning-R1",
        config: Optional[Config] = None,
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.config = config or Config()
        self.context = ContextStore(max_entries=self.config.context_store.max_entries)
        self.router = TaskRouter()
        self.token_budget = TokenBudget(max_tokens=self.config.token_budget)
        self._custom_agents: dict[str, BaseAgent] = {}

    def register_agent(self, agent: BaseAgent) -> None:
        """Register a custom agent."""
        self._custom_agents[agent.name] = agent

    def _create_agent(self, name: str) -> BaseAgent:
        """Create an agent instance by name."""
        if name in self._custom_agents:
            return self._custom_agents[name]

        if name not in self.AGENT_REGISTRY:
            raise ValueError(f"Unknown agent: {name}. Available: {list(self.AGENT_REGISTRY.keys())}")

        agent_cls, _ = self.AGENT_REGISTRY[name]
        agent_config = self.config.agents.get(name)

        return agent_cls(
            api_key=self.api_key,
            base_url=self.base_url,
            model=agent_config.model if agent_config else self.model,
            temperature=agent_config.temperature if agent_config else 0.2,
            max_tokens=agent_config.max_tokens if agent_config else 4096,
        )

    async def _decompose_task(self, task: str) -> list[str]:
        """Break a complex task into subtasks using the orchestrator model."""
        from .agents import BaseAgent

        class DecomposerAgent(BaseAgent):
            role = AgentRole.ORCHESTRATOR
            name = "decomposer"
            system_prompt = """You are a task decomposition specialist.
Break complex tasks into clear, actionable subtasks.
Output each subtask on a new line prefixed with '- '.
Keep subtasks focused and independent where possible."""

            async def execute(self, task, context=None):
                result = await self.reason(task)
                return AgentResult(content=result, agent_name=self.name, role=self.role)

        decomposer = DecomposerAgent(
            api_key=self.api_key,
            base_url=self.base_url,
            model=self.model,
        )

        result = await decomposer.reason(
            f"Decompose this task into subtasks:\n{task}\n\nList each subtask on a new line with '- ' prefix."
        )

        subtasks = [
            line.strip("- ").strip()
            for line in result.strip().split("\n")
            if line.strip().startswith("- ")
        ]

        return subtasks if subtasks else [task]

    async def _run_agent(
        self,
        agent: BaseAgent,
        task: str,
        context: Optional[dict] = None,
        verbose: bool = False,
    ) -> AgentResult:
        """Run a single agent with retry logic."""
        max_attempts = self.config.retry.max_attempts
        backoff = self.config.retry.backoff_factor

        for attempt in range(max_attempts):
            try:
                if verbose:
                    print(f"  🔄 [{agent.name}] Attempt {attempt + 1}/{max_attempts}")

                result = await agent.execute(task, context)

                # Record token usage
                self.token_budget.record(
                    agent_name=agent.name,
                    prompt_tokens=agent.total_tokens_used // 2,  # Approximate split
                    completion_tokens=agent.total_tokens_used // 2,
                    task_summary=task[:100],
                )

                if verbose:
                    print(f"  ✅ [{agent.name}] Complete ({agent.total_tokens_used:,} tokens)")

                return result

            except Exception as e:
                if attempt < max_attempts - 1:
                    wait = backoff ** attempt
                    if verbose:
                        print(f"  ⚠️  [{agent.name}] Error: {e}. Retrying in {wait}s...")
                    await asyncio.sleep(wait)
                else:
                    if verbose:
                        print(f"  ❌ [{agent.name}] Failed after {max_attempts} attempts: {e}")
                    return AgentResult(
                        content=f"Error: {str(e)}",
                        agent_name=agent.name,
                        role=agent.role,
                        metadata={"error": True},
                    )

    async def run(
        self,
        task: str,
        agents: Optional[list[str]] = None,
        max_tokens: Optional[int] = None,
        stream: bool = True,
        verbose: bool = False,
        decompose: bool = True,
    ) -> OrchestratorResult:
        """Run the orchestrator on a task."""
        start_time = time.time()

        if max_tokens:
            self.token_budget = TokenBudget(max_tokens=max_tokens)

        agent_names = agents or ["research", "coder", "reviewer"]
        available_roles = [self.AGENT_REGISTRY[n][1] for n in agent_names if n in self.AGENT_REGISTRY]

        # Route the task
        routing = self.router.route(task, available_roles)
        estimated_tokens = self.router.estimate_total_tokens(routing)

        if verbose:
            print(f"📊 Routing: {len(routing)} agents, ~{estimated_tokens:,} tokens estimated")
            for r in routing:
                print(f"   {r.priority}. {r.agent_role.value} - {r.reason}")

        # Check budget
        if not self.token_budget.can_afford(estimated_tokens):
            return OrchestratorResult(
                summary=f"Insufficient token budget. Need ~{estimated_tokens:,}, have {self.token_budget.remaining:,}",
                duration=time.time() - start_time,
            )

        # Execute agent pipeline
        results: list[AgentResult] = []
        agent_context: dict = {}

        for decision in sorted(routing, key=lambda d: d.priority):
            role_name = decision.agent_role.value
            if role_name not in agent_names:
                continue

            agent = self._create_agent(role_name)

            if verbose:
                print(f"\n🤖 Running: {agent.name} (priority: {decision.priority})")

            # Build context from previous agent results
            if results:
                for prev in results:
                    agent_context[prev.role.value] = prev.content

            result = await self._run_agent(agent, task, agent_context, verbose)
            results.append(result)

            # Store in shared context
            self.context.put(
                key=f"{role_name}_output",
                value=result.content,
                agent_name=agent.name,
            )

            # If reviewer requests changes and coder is available, re-run coder
            if (role_name == "reviewer"
                and result.metadata.get("needs_changes")
                and "coder" in agent_names
                and self.token_budget.can_afford(6000)):

                if verbose:
                    print("\n🔄 Reviewer requested changes. Re-running coder...")

                coder = self._create_agent("coder")
                agent_context["review_feedback"] = result.content
                revised = await self._run_agent(coder, task, agent_context, verbose)
                results.append(revised)
                self.context.put("revised_code", revised.content, coder.name)

        # Synthesize final result
        summary = self._synthesize(task, results)

        total_usage = TokenUsage(
            prompt=self.token_budget.used.prompt,
            completion=self.token_budget.used.completion,
            total=self.token_budget.used.total,
        )

        return OrchestratorResult(
            summary=summary,
            agent_results=results,
            token_usage=total_usage,
            duration=time.time() - start_time,
            agent_calls=len(results),
            routing_decisions=routing,
        )

    def _synthesize(self, task: str, results: list[AgentResult]) -> str:
        """Synthesize agent results into a final summary."""
        parts = [f"# Task: {task}\n"]

        for result in results:
            if result.metadata.get("error"):
                parts.append(f"## ⚠️ {result.agent_name} (Error)\n{result.content}\n")
            else:
                parts.append(f"## {result.agent_name}\n{result.content}\n")

        parts.append(f"\n---\n**Token Usage:** {self.token_budget.used.total:,}")
        parts.append(f"**Budget Remaining:** {self.token_budget.remaining:,}")

        return "\n".join(parts)
