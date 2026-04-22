"""
base.py — Abstract Skill contract.

Every skill declares:
  name          — matches the tool name Claude will call
  description   — shown to Claude to decide when to use this skill
  input_schema  — JSON Schema describing the tool's input arguments
  execute()     — runs the skill and returns a result dict

Adding a new skill:
  1. Create src/skills/my_skill.py with a class that inherits Skill
  2. Register it in src/skills/__init__.py — that's it.
  Agent picks it up automatically.
"""


class Skill:
    name: str = ""
    description: str = ""
    input_schema: dict = {"type": "object", "properties": {}, "required": []}

    def execute(self, args: dict, db_path: str) -> dict:
        raise NotImplementedError(f"Skill '{self.name}' must implement execute()")

    def to_claude_tool(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
