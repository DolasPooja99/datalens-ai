"""
registry.py — SkillRegistry.

Holds all registered skills and provides:
  to_claude_tools()         → list of tool defs for the Claude API
  dispatch(name, args, db)  → run a skill by name
  all()                     → list of all Skill instances
  names()                   → list of registered skill names
"""

from typing import Dict, List, Optional
from .base import Skill


class SkillRegistry:
    def __init__(self):
        self._skills: Dict[str, Skill] = {}

    def register(self, skill: Skill):
        if not skill.name:
            raise ValueError(f"{skill.__class__.__name__} must set a non-empty name.")
        self._skills[skill.name] = skill

    def get(self, name: str) -> Optional[Skill]:
        return self._skills.get(name)

    def all(self) -> List[Skill]:
        return list(self._skills.values())

    def names(self) -> List[str]:
        return list(self._skills.keys())

    def to_claude_tools(self) -> list[dict]:
        """Return skill definitions in the format the Claude API expects."""
        return [s.to_claude_tool() for s in self._skills.values()]

    def dispatch(self, name: str, args: dict, db_path: str) -> dict:
        """Execute a skill by name. Returns an error dict for unknown skills."""
        skill = self._skills.get(name)
        if skill is None:
            return {"error": f"Unknown skill: '{name}'. Available: {self.names()}"}
        try:
            return skill.execute(args, db_path)
        except Exception as e:
            return {"success": False, "error": str(e)}
