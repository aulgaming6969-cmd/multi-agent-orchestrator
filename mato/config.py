"""Configuration management for MATO."""

import os
from dataclasses import dataclass, field
from typing import Optional

import yaml


@dataclass
class RetryConfig:
    max_attempts: int = 3
    backoff_factor: float = 2.0
    fallback_model: str = "MiMo-V2.5-32B"


@dataclass
class AgentModelConfig:
    model: str = "MiMo-V2.5-32B"
    temperature: float = 0.2
    max_tokens: int = 4096


@dataclass
class ContextStoreConfig:
    backend: str = "memory"
    max_entries: int = 1000


@dataclass
class Config:
    orchestrator_model: str = "MiMo-Reasoning-R1"
    max_concurrent_agents: int = 5
    token_budget: int = 10_000_000
    timeout: int = 300
    agents: dict = field(default_factory=lambda: {
        "research": AgentModelConfig(model="MiMo-V2.5-32B", temperature=0.3, max_tokens=4096),
        "coder": AgentModelConfig(model="MiMo-Reasoning-R1", temperature=0.1, max_tokens=8192),
        "reviewer": AgentModelConfig(model="MiMo-V2.5-32B", temperature=0.2, max_tokens=4096),
    })
    context_store: ContextStoreConfig = field(default_factory=ContextStoreConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)

    @classmethod
    def load(cls, path: Optional[str] = None) -> "Config":
        """Load config from YAML file or use defaults."""
        if path is None or not os.path.exists(path):
            return cls()

        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}

        config = cls()

        if "orchestrator" in data:
            orch = data["orchestrator"]
            config.orchestrator_model = orch.get("model", config.orchestrator_model)
            config.max_concurrent_agents = orch.get("max_concurrent_agents", config.max_concurrent_agents)
            config.token_budget = orch.get("token_budget", config.token_budget)
            config.timeout = orch.get("timeout", config.timeout)

        if "agents" in data:
            for name, agent_data in data["agents"].items():
                config.agents[name] = AgentModelConfig(
                    model=agent_data.get("model", "MiMo-V2.5-32B"),
                    temperature=agent_data.get("temperature", 0.2),
                    max_tokens=agent_data.get("max_tokens", 4096),
                )

        if "context_store" in data:
            cs = data["context_store"]
            config.context_store = ContextStoreConfig(
                backend=cs.get("backend", "memory"),
                max_entries=cs.get("max_entries", 1000),
            )

        if "retry" in data:
            r = data["retry"]
            config.retry = RetryConfig(
                max_attempts=r.get("max_attempts", 3),
                backoff_factor=r.get("backoff_factor", 2.0),
                fallback_model=r.get("fallback_model", "MiMo-V2.5-32B"),
            )

        return config
