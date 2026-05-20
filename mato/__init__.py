"""
MATO - Multi-Agent Task Orchestrator
A framework for orchestrating AI agents that collaborate on complex tasks.
"""

__version__ = "0.1.0"

from .orchestrator import Orchestrator
from .agents.base import BaseAgent, AgentRole
from .config import Config

__all__ = ["Orchestrator", "BaseAgent", "AgentRole", "Config"]
