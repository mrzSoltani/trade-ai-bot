import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).parents[1]

class RlIsolationTests(unittest.TestCase):
    def test_rl_lab_has_no_mt5_import(self) -> None:
        source = "\n".join(path.read_text(encoding="utf-8") for path in (ROOT / "app").rglob("*.py"))
        self.assertNotIn("MetaTrader5", source)
        self.assertIn("return False", source)

    def test_rl_execution_endpoint_is_forbidden(self) -> None:
        tree = ast.parse((ROOT / "app" / "main.py").read_text(encoding="utf-8"))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "HTTPException"]
        self.assertTrue(any(any(isinstance(arg, ast.Constant) and arg.value == 403 for arg in call.args) or any(getattr(keyword.value, "value", None) == 403 for keyword in call.keywords) for call in calls))

    def test_prediction_endpoint_does_not_enable_broker_execution(self) -> None:
        source = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
        self.assertIn('@app.post("/predict"', source)
        self.assertIn('@app.post("/execute")', source)
        self.assertIn("RL_RESEARCH_ONLY_NO_EXECUTION_ENDPOINT", source)
