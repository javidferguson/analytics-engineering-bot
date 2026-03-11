"""
Dynamic tool registry.
Loads tool definitions from config/tools.yaml and dynamically imports tool functions.
Adding a new tool = create the function + add an entry to tools.yaml.
"""
from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import structlog
import yaml
from langchain_core.tools import BaseTool

log = structlog.get_logger(__name__)


class ToolRegistry:
    """Loads and vends tools per agent from a YAML configuration."""

    def __init__(self, config: dict[str, Any]):
        self._config = config
        self._tool_cache: dict[str, list[BaseTool]] = {}

    @classmethod
    def from_config(cls, config_path: str) -> "ToolRegistry":
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Tool config not found: {config_path}")
        with open(path) as f:
            config = yaml.safe_load(f)
        return cls(config)

    def get_tools(self, agent_name: str) -> list[BaseTool]:
        """Return instantiated LangChain tools for the given agent."""
        if agent_name in self._tool_cache:
            return self._tool_cache[agent_name]

        agent_config = self._config.get("agents", {}).get(agent_name, {})
        tool_defs = agent_config.get("tools", [])
        tools: list[BaseTool] = []

        for tool_def in tool_defs:
            try:
                module = importlib.import_module(tool_def["module"])
                fn = getattr(module, tool_def["function"])
                tools.append(fn)
                log.info(
                    "tool.registered",
                    agent=agent_name,
                    tool=tool_def["name"],
                )
            except Exception as e:
                log.error(
                    "tool.load_failed",
                    agent=agent_name,
                    tool=tool_def.get("name"),
                    error=str(e),
                )

        self._tool_cache[agent_name] = tools
        return tools

    def get_datasources(self) -> list[dict[str, str]]:
        return self._config.get("datasources", [])
