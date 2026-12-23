import importlib
from typing import Dict, List, Type

from .abstract_tool import Tool, ToolValidationError
from ._tool_table import TOOL_MODULES

TOOL_NAMES: List[str] = sorted(TOOL_MODULES.keys())

# Single source of truth for tool_name -> class, built from `_tool_table.TOOL_MODULES`
# (see that file's docstring for why this stays data-driven instead of one-off
# `from .xxx import YyyTool` lines: it's the same table `tools/tool_execute.py`
# uses for its own lazy, per-subprocess loading, so the two can never drift again).
TOOL_NAME_TO_CLASS: Dict[str, Type[Tool]] = {}
for _name, (_module_path, _class_name) in TOOL_MODULES.items():
    _module = importlib.import_module(_module_path)
    TOOL_NAME_TO_CLASS[_name] = getattr(_module, _class_name)
del _name, _module_path, _class_name, _module

TOOL_CLASSES: List[Type[Tool]] = [TOOL_NAME_TO_CLASS[name] for name in TOOL_NAMES]


def tool_function_schemas(tool_classes: List[Type[Tool]] | None = None) -> List[Dict[str, object]]:
    """Model-facing function-calling schemas for each tool (see `Tool.to_function_schema`).

    Callers render their own wire convention on top (see `tool_call_formats.py`,
    consumed by `interface.protocol.build_system_prompt`).
    """
    tool_classes = tool_classes or TOOL_CLASSES
    return [tool_cls.to_function_schema() for tool_cls in tool_classes]


__all__ = [
    "Tool",
    "ToolValidationError",
    "TOOL_NAMES",
    "TOOL_CLASSES",
    "TOOL_NAME_TO_CLASS",
    "tool_function_schemas",
]
