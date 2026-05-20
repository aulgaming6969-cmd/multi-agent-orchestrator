"""Token budget tracking and management."""

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class TokenUsage:
    prompt: int = 0
    completion: int = 0
    total: int = 0
    cost_estimate: float = 0.0

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            prompt=self.prompt + other.prompt,
            completion=self.completion + other.completion,
            total=self.total + other.total,
            cost_estimate=self.cost_estimate + other.cost_estimate,
        )

    def __repr__(self) -> str:
        return f"TokenUsage(prompt={self.prompt:,}, completion={self.completion:,}, total={self.total:,})"


@dataclass
class AgentTokenLog:
    agent_name: str
    usage: TokenUsage
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    task_summary: str = ""


class TokenBudget:
    """Tracks and enforces token budget across all agents."""

    def __init__(self, max_tokens: int = 10_000_000):
        self.max_tokens = max_tokens
        self._used = TokenUsage()
        self._logs: list[AgentTokenLog] = []

    @property
    def used(self) -> TokenUsage:
        return self._used

    @property
    def remaining(self) -> int:
        return max(0, self.max_tokens - self._used.total)

    @property
    def utilization(self) -> float:
        """Return budget utilization as percentage."""
        if self.max_tokens == 0:
            return 0.0
        return (self._used.total / self.max_tokens) * 100

    def can_afford(self, estimated_tokens: int) -> bool:
        """Check if we have budget for the estimated token usage."""
        return self.remaining >= estimated_tokens

    def record(self, agent_name: str, prompt_tokens: int, completion_tokens: int, task_summary: str = "") -> None:
        """Record token usage from an agent."""
        usage = TokenUsage(
            prompt=prompt_tokens,
            completion=completion_tokens,
            total=prompt_tokens + completion_tokens,
        )
        self._used = self._used + usage
        self._logs.append(AgentTokenLog(
            agent_name=agent_name,
            usage=usage,
            task_summary=task_summary,
        ))

    def get_agent_usage(self, agent_name: str) -> TokenUsage:
        """Get total usage for a specific agent."""
        total = TokenUsage()
        for log in self._logs:
            if log.agent_name == agent_name:
                total = total + log.usage
        return total

    def get_summary(self) -> dict:
        """Get a summary of token usage."""
        agent_totals = {}
        for log in self._logs:
            if log.agent_name not in agent_totals:
                agent_totals[log.agent_name] = TokenUsage()
            agent_totals[log.agent_name] = agent_totals[log.agent_name] + log.usage

        return {
            "total_used": self._used.total,
            "total_budget": self.max_tokens,
            "remaining": self.remaining,
            "utilization_pct": round(self.utilization, 2),
            "by_agent": {name: usage.total for name, usage in agent_totals.items()},
            "num_calls": len(self._logs),
        }

    def __repr__(self) -> str:
        return f"<TokenBudget used={self._used.total:,}/{self.max_tokens:,} ({self.utilization:.1f}%)>"
