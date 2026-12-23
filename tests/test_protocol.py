"""Audit runtime strings statically so readers can check them without model packages."""

import ast
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]


def literals(path):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    result = {}
    for stmt in tree.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            try:
                result[stmt.targets[0].id] = ast.literal_eval(stmt.value)
            except (ValueError, TypeError):
                continue
    return result


class RuntimeStrings(unittest.TestCase):
    def test_sentiment_prompts(self):
        prompts = json.loads(
            (ROOT / "protocol/prompts_sentiment.json").read_text(encoding="utf-8")
        )
        masked = literals("experiments/text/netw.py")
        for lang in ("en", "zh"):
            x = prompts["bert_" + lang]
            self.assertEqual(
                [x["suffix"][k] for k in ("P0", "P1", "P2")], masked["PROMPTS"][lang]
            )
            self.assertEqual(x["words"], masked["WORDS"][lang])
            self.assertTrue(all(s.count("[MASK]") == 1 for s in x["suffix"].values()))
        zh = prompts["bert_zh"]
        for key, value in literals(zh["source"])["SUFFIXES"].items():
            self.assertEqual(zh["suffix"][key], value)
        for lang, fields in [
            ("zh", ("SUFFIX", "QWORDS", "QIDS")),
            ("en", ("ENG_SUFFIX", "ENG_LABS", "ENG_IDS")),
        ]:
            x = prompts["qwen_" + lang]
            code = literals(x["source"])
            self.assertEqual(
                [code[k] for k in fields], [x[k] for k in ("suffix", "words", "ids")]
            )
            self.assertEqual(len(set(x["ids"])), 3)
        self.assertTrue(prompts["qwen_en"]["suffix"].startswith("\n"))
        self.assertTrue(all(k.startswith(" ") for k in prompts["qwen_en"]["words"]))

    def test_unrelated_text(self):
        x = json.loads(
            (ROOT / "protocol/prompts_plain_text.json").read_text(encoding="utf-8")
        )
        self.assertIsNone(x["template"])
        self.assertEqual(x["suffix"], "")
        for k in (
            "special_tokens",
            "add_generation_prompt",
            "sampling",
            "AV_supplied",
            "labels_used_for_fitting",
            "task_detector",
        ):
            self.assertIs(x[k], False)
        self.assertTrue((ROOT / x["source"]).is_file())
        self.assertTrue((ROOT / x["runtime_action"]).is_file())

    def test_documentation_links(self):
        for doc in [*ROOT.glob("README*.md"), *(ROOT / "docs").glob("*.md")]:
            for target in re.findall(
                r"\[[^\]]+\]\(([^)]+)\)", doc.read_text(encoding="utf-8")
            ):
                if target.startswith("https://"):
                    continue
                path = (doc.parent / target.split("#")[0]).resolve()
                self.assertTrue(
                    path.is_relative_to(ROOT) and path.exists(), (doc.name, target)
                )


if __name__ == "__main__":
    unittest.main()
