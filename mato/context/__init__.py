"""Shared context store for inter-agent communication."""

from dataclasses import dataclass, field
from typing import Any, Optional
from datetime import datetime
import json


@dataclass
class ContextEntry:
    key: str
    value: Any
    agent_name: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    metadata: dict = field(default_factory=dict)


class ContextStore:
    """In-memory context store for sharing data between agents."""

    def __init__(self, max_entries: int = 1000):
        self._store: dict[str, ContextEntry] = {}
        self._history: list[ContextEntry] = []
        self.max_entries = max_entries

    def put(self, key: str, value: Any, agent_name: str, metadata: Optional[dict] = None) -> None:
        """Store a value in the context."""
        entry = ContextEntry(
            key=key,
            value=value,
            agent_name=agent_name,
            metadata=metadata or {},
        )
        self._store[key] = entry
        self._history.append(entry)

        # Evict oldest entries if over limit
        if len(self._store) > self.max_entries:
            oldest_key = next(iter(self._store))
            del self._store[oldest_key]

    def get(self, key: str) -> Optional[Any]:
        """Retrieve a value from the context."""
        entry = self._store.get(key)
        return entry.value if entry else None

    def get_entry(self, key: str) -> Optional[ContextEntry]:
        """Retrieve a full context entry."""
        return self._store.get(key)

    def get_by_agent(self, agent_name: str) -> dict[str, Any]:
        """Get all entries from a specific agent."""
        return {
            k: v.value for k, v in self._store.items()
            if v.agent_name == agent_name
        }

    def get_all(self) -> dict[str, Any]:
        """Get all stored values."""
        return {k: v.value for k, v in self._store.items()}

    def get_history(self, limit: int = 50) -> list[ContextEntry]:
        """Get recent history entries."""
        return self._history[-limit:]

    def clear(self) -> None:
        """Clear all stored context."""
        self._store.clear()
        self._history.clear()

    def export_json(self) -> str:
        """Export context store as JSON."""
        return json.dumps(
            {k: {"value": v.value, "agent": v.agent_name, "ts": v.timestamp}
             for k, v in self._store.items()},
            indent=2,
        )

    @property
    def size(self) -> int:
        return len(self._store)

    def __repr__(self) -> str:
        return f"<ContextStore entries={self.size} max={self.max_entries}>"
