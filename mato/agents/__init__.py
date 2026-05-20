"""Base agent class and roles."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import httpx


class AgentRole(Enum):
    ORCHESTRATOR = "orchestrator"
    RESEARCH = "research"
    CODER = "coder"
    REVIEWER = "reviewer"
    SPECIALIST = "specialist"


@dataclass
class AgentResult:
    content: str
    agent_name: str
    role: AgentRole
    tokens_used: int = 0
    reasoning_steps: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class BaseAgent(ABC):
    """Base class for all MATO agents."""

    role: AgentRole = AgentRole.SPECIALIST
    name: str = "base-agent"
    system_prompt: str = "You are a helpful AI assistant."

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "MiMo-V2.5-32B",
        temperature: float = 0.2,
        max_tokens: int = 4096,
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._total_tokens = 0

    @property
    def total_tokens_used(self) -> int:
        return self._total_tokens

    async def reason(
        self,
        prompt: str,
        chain_of_thought: bool = False,
        context: Optional[str] = None,
    ) -> str:
        """Send a reasoning request to the AI model."""
        messages = [{"role": "system", "content": self.system_prompt}]

        if context:
            messages.append({"role": "user", "content": f"Context:\n{context}"})
            messages.append({"role": "assistant", "content": "I've reviewed the context. What would you like me to do?"})

        if chain_of_thought:
            prompt = f"{prompt}\n\nThink step by step. Show your reasoning process."

        messages.append({"role": "user", "content": prompt})

        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "stream": False,
                },
            )
            data = resp.json()

            usage = data.get("usage", {})
            self._total_tokens += usage.get("total_tokens", 0)

            return data["choices"][0]["message"]["content"]

    @abstractmethod
    async def execute(self, task: str, context: Optional[dict] = None) -> AgentResult:
        """Execute the agent's task. Must be implemented by subclasses."""
        ...

    async def validate_output(self, output: str) -> bool:
        """Optional validation step for agent output."""
        return True

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name} role={self.role.value}>"
