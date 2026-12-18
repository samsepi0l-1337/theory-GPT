"""Offline regressions: execute the page's parser and generation functions without providers."""
import ast
import inspect
import json
import re
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

PAGE = Path(__file__).resolve().parents[1] / "Streamlit" / "pages" / "03_QuizGPT.py"


class QuizTests(unittest.TestCase):
    def setUp(self):
        calls, global_cache = [], {}

        class Chain:
            def __ror__(self, _):
                return self

            def __or__(self, _):
                return self

            def invoke(self, docs):
                content = tuple(doc.page_content for doc in docs)
                calls.append(content)
                if content == ("retry",) and calls.count(content) == 1:
                    raise RuntimeError("fixture provider failure")
                return {"source": content}

        def cached(**_):
            def decorate(func):
                def wrapped(*args):
                    values = inspect.signature(func).bind(*args).arguments
                    key = tuple(value for name, value in values.items() if not name.startswith("_"))
                    if key not in global_cache:
                        global_cache[key] = func(*args)
                    return global_cache[key]
                return wrapped
            return decorate

        class Spinner:
            def __enter__(self):
                pass

            def __exit__(self, *_):
                pass

        st = SimpleNamespace(session_state={}, cache_data=cached, spinner=lambda _: Spinner())
        namespace = dict(json=json, re=re, sha256=sha256, st=st, BaseOutputParser=object,
                         questions_chain=Chain(), formatting_chain=Chain(), output_parser=object())
        tree = ast.parse(PAGE.read_text(encoding="utf-8"))
        names = {"JsonOutputParser", "format_docs", "run_quiz_chain"}
        nodes = [node for node in tree.body if getattr(node, "name", None) in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(PAGE), "exec"), namespace)
        self.parse = namespace["JsonOutputParser"]().parse
        self.run_generation = namespace["run_quiz_chain"]
        self.st, self.calls = st, calls

    def quiz(self, text, kind="File", label="same.txt"):
        docs = [SimpleNamespace(page_content=text)]
        if inspect.isfunction(self.run_generation) and len(inspect.signature(self.run_generation).parameters) == 3:
            return self.run_generation(docs, kind, label)
        return self.run_generation(docs, label)

    def test_preserves_json_substrings_and_literal_fences(self):
        obj = {"questions": [{"answer": "Read package.json with ```json.load()```."}]}
        text = json.dumps(obj)
        for wrapped in (text, f"```json\n{text}\n```", f"```JSON\n{text}\n```"):
            self.assertEqual(self.parse(wrapped), obj)
        with self.assertRaises(ValueError):
            self.parse(f"prose ```json\n{text}\n```")

    def test_reuses_only_unchanged_input_within_the_session(self):
        self.assertEqual(self.quiz("A"), {"source": ("A",)})
        self.assertEqual(self.quiz("A"), {"source": ("A",)})
        self.assertEqual(self.quiz("B"), {"source": ("B",)})  # Same filename
        self.assertEqual(self.quiz("B", "Wikipedia Article"), {"source": ("B",)})
        self.st.session_state = {}
        self.assertEqual(self.quiz("B", "Wikipedia Article"), {"source": ("B",)})
        self.assertEqual(self.calls, [("A",), ("B",), ("B",), ("B",)])

    def test_uncached_failure_can_be_retried(self):
        with self.assertRaises(RuntimeError):
            self.quiz("retry")
        self.assertEqual(self.quiz("retry"), {"source": ("retry",)})
        self.assertEqual(self.quiz("retry"), {"source": ("retry",)})
        self.assertEqual(self.calls, [("retry",)] * 2)
