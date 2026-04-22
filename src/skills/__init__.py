"""
skills/__init__.py — Auto-registers all skills and exposes the registry.

To add a new skill:
  1. Create src/skills/my_skill.py  (inherit from Skill, set name/description/input_schema/execute)
  2. Import and register it below — the agent picks it up automatically.
"""

from .registry import SkillRegistry
from .query_skill   import QuerySkill
from .chart_skill   import ChartSkill
from .report_skill  import ReportSkill
from .profile_skill import ProfileSkill
from .clean_skill   import CleanSkill
from .outlier_skill import OutlierSkill
from .feature_skill import FeatureSkill
from .ml_skill      import MLSkill

registry = SkillRegistry()
registry.register(QuerySkill())
registry.register(ChartSkill())
registry.register(ReportSkill())
registry.register(ProfileSkill())
registry.register(CleanSkill())
registry.register(OutlierSkill())
registry.register(FeatureSkill())
registry.register(MLSkill())
