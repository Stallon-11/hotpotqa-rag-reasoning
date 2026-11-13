"""Offline prompt-selection tests; all files are temporary and all API calls mocked."""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import baseline_local as baseline


class PromptVersionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="hotpot_prompt_test_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.requests = []
        self.clients = []
        self.rows = [
            {"_id": "synthetic-1", "question": "Question one?", "answer": "PRIVATE_GOLD",
             "type": "bridge", "context": [["PRIVATE_CONTEXT", ["PRIVATE_SENTENCE"]]],
             "supporting_facts": [["PRIVATE_SUPPORT", 0]]},
            {"_id": "synthetic-2", "question": "Question two?", "answer": "PRIVATE_GOLD_2",
             "type": "comparison", "context": [], "supporting_facts": []},
        ]
        self.write_json(self.root / "data/synthetic.json", self.rows)

        def create(**kwargs):
            self.requests.append(copy.deepcopy(kwargs))
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="mock answer"), finish_reason="stop")],
                usage=SimpleNamespace(total_tokens=12), model="mock-returned-model",
            )

        def client(**kwargs):
            self.clients.append(kwargs)
            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        openai = ModuleType("openai")
        openai.OpenAI = client
        dotenv = ModuleType("dotenv")
        dotenv.load_dotenv = lambda *args, **kwargs: None
        evaluator = SimpleNamespace(f1_score=lambda prediction, gold: (0.0, 0.0, 0.0),
                                    exact_match_score=lambda prediction, gold: False)
        patches = [
            patch.object(baseline, "ROOT", self.root),
            patch.object(baseline, "evaluator", return_value=evaluator),
            patch.dict(sys.modules, {"openai": openai, "dotenv": dotenv}),
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": "synthetic-offline-key"}, clear=True),
            patch.object(socket, "getaddrinfo", side_effect=AssertionError("Network forbidden")),
            patch.object(socket, "create_connection", side_effect=AssertionError("Network forbidden")),
            patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden")),
            patch.object(socket.socket, "connect_ex", side_effect=AssertionError("Network forbidden")),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    @staticmethod
    def write_json(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def invoke(self, *flags, run_id="prompt_test", execute=True):
        args = ["--data", "data/synthetic.json", "--limit", "2", "--run-id", run_id, *flags]
        if execute:
            args.append("--execute")
        with contextlib.redirect_stdout(io.StringIO()) as output:
            baseline.main(args)
        return output.getvalue()

    def config_path(self, run_id="prompt_test"):
        return self.root / "results" / run_id / "config.json"

    def read_config(self, run_id="prompt_test"):
        return json.loads(self.config_path(run_id).read_text(encoding="utf-8"))

    def assert_prompt_metadata(self, config, version, text):
        self.assertEqual(config["prompt_version"], version)
        self.assertEqual(config["prompt"], text)
        self.assertEqual(config["prompt_sha256"], hashlib.sha256(text.encode("utf-8")).hexdigest())
        self.assertIsInstance(config["prompt_source"], str)
        self.assertTrue(config["prompt_source"])
        self.assertNotIn("synthetic-offline-key", json.dumps(config))

    def test_default_preserves_user_minimal_prompt(self):
        self.assertEqual(baseline.DEFAULT_PROMPT_VERSION, "minV1")
        self.assertEqual(baseline.PROMPTS["minV1"], "answers questions")
        version, text, source = baseline.resolve_prompt()
        self.assertEqual((version, text), ("minV1", "answers questions"))
        self.assertTrue(source)

    def test_original_short_prompts_are_available_without_rewriting(self):
        self.assertEqual(baseline.PROMPTS["midV1"],
                         "You are a precise factual question-answering system. "
                         "Return only the shortest complete final answer, without explanation or Markdown. "
                         "For yes/no questions, output exactly yes or no. "
                         "For dates and numbers, include the detail requested by the question.")
        self.assertEqual(baseline.PROMPTS["longV1"],
                         "You are a factual question-answering system.\n"
                         "Return only the concise, complete final answer.\n"
                         "Do not include explanations, intermediate reasoning, citations,\n"
                         "introductory phrases, or Markdown.\n"
                         'For yes/no questions, return exactly "yes" or "no".\n'
                         "Include all information needed to answer the question,\n"
                         "such as the complete requested date or all requested names.")

    def test_custom_relative_file_resolves_from_project_root(self):
        text = "Custom fixed prompt.\nKeep this newline.\n"
        (self.root / "custom.txt").write_text(text, encoding="utf-8")
        version, actual, source = baseline.resolve_prompt(prompt_file=Path("custom.txt"))
        self.assertEqual((version, actual, source), ("custom", text, "custom.txt"))

    def test_custom_absolute_file_outside_root(self):
        with tempfile.TemporaryDirectory(prefix="external_prompt_test_") as temporary:
            path = Path(temporary) / "prompt.txt"
            path.write_text("External fixed prompt", encoding="utf-8")
            version, text, source = baseline.resolve_prompt(prompt_file=path)
            self.assertEqual((version, text, source), ("custom", "External fixed prompt", str(path.resolve())))

    def test_missing_or_blank_custom_prompt_fails_without_api(self):
        for name, text in (("missing.txt", None), ("empty.txt", ""), ("blank.txt", " \n\t")):
            with self.subTest(name=name):
                if text is not None:
                    (self.root / name).write_text(text, encoding="utf-8")
                with self.assertRaises(SystemExit):
                    self.invoke("--prompt-file", name)
        self.assertEqual(self.clients, [])
        self.assertFalse((self.root / "results").exists())

    def test_list_prompts_needs_neither_data_nor_client(self):
        with patch.object(baseline, "load_samples", side_effect=AssertionError("No dataset read")):
            with contextlib.redirect_stdout(io.StringIO()) as output:
                baseline.main(["--list-prompts"])
        for version in ("minV1", "midV1", "longV1"):
            self.assertIn(version, output.getvalue())
        self.assertEqual(self.clients, [])
        self.assertFalse((self.root / "results").exists())

    def test_preview_does_not_construct_client_or_write_results(self):
        output = self.invoke("--prompt-version", "longV1", execute=False)
        self.assertIn("longV1", output)
        self.assertEqual(self.clients, [])
        self.assertFalse((self.root / "results").exists())

    def test_prompt_version_and_file_are_mutually_exclusive(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                self.invoke("--prompt-version", "minV1", "--prompt-file", "custom.txt")
        self.assertEqual(error.exception.code, 2)
        self.assertEqual(self.clients, [])

    def test_each_builtin_is_used_in_isolated_question_only_messages(self):
        for version in ("minV1", "midV1", "longV1"):
            with self.subTest(version=version):
                offset = len(self.requests)
                flag = "--prompt" if version == "concise_v1" else "--prompt-version"
                self.invoke(flag, version, run_id=version)
                self.assert_prompt_metadata(self.read_config(version), version, baseline.PROMPTS[version])
                self.assertEqual(len(self.requests) - offset, 2)
                for request, row in zip(self.requests[offset:], self.rows):
                    self.assertEqual(request["messages"], [
                        {"role": "system", "content": baseline.PROMPTS[version]},
                        {"role": "user", "content": row["question"]},
                    ])
                    self.assertEqual(request["extra_body"], {"thinking": {"type": "disabled"}})
                    self.assertNotIn("PRIVATE_", json.dumps(request))

    def test_custom_text_and_hash_match_actual_request(self):
        text = "Custom answer format.\nPreserve exact text.\n"
        (self.root / "custom.txt").write_text(text, encoding="utf-8")
        self.invoke("--prompt-file", "custom.txt")
        self.assert_prompt_metadata(self.read_config(), "custom", text)
        self.assertEqual(self.read_config()["prompt_source"], "custom.txt")
        self.assertEqual(self.requests[0]["messages"][0]["content"], text)

    def test_changing_version_rejects_same_run_without_overwriting(self):
        self.invoke()
        previous = self.config_path().read_bytes()
        with self.assertRaises(SystemExit):
            self.invoke("--prompt-version", "concise_v1")
        self.assertEqual(self.config_path().read_bytes(), previous)
        self.assertEqual(len(self.requests), 2)

    def test_changing_text_of_same_version_rejects_resume(self):
        self.invoke()
        with patch.dict(baseline.PROMPTS, {"minV1": "Changed text, same name"}):
            with self.assertRaises(SystemExit):
                self.invoke()
        self.assertEqual(len(self.requests), 2)

    def test_changing_custom_file_rejects_same_run(self):
        path = self.root / "custom.txt"
        path.write_text("Original custom text", encoding="utf-8")
        self.invoke("--prompt-file", "custom.txt")
        previous = self.config_path().read_bytes()
        path.write_text("Changed custom text", encoding="utf-8")
        with self.assertRaises(SystemExit):
            self.invoke("--prompt-file", "custom.txt")
        self.assertEqual(self.config_path().read_bytes(), previous)
        self.assertEqual(len(self.requests), 2)

    def make_legacy_config(self):
        self.invoke()
        config = self.read_config()
        for key in ("prompt_version", "prompt_source", "prompt_sha256"):
            del config[key]
        self.write_json(self.config_path(), config)

    def test_legacy_default_resumes_without_rewriting_legacy_config(self):
        self.make_legacy_config()
        previous = self.config_path().read_bytes()
        records_path = self.config_path().with_name("records.json")
        records = json.loads(records_path.read_text(encoding="utf-8"))
        del records[self.rows[1]["_id"]]
        self.write_json(records_path, records)
        self.invoke()
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(self.requests[-1]["messages"][0]["content"], "answers questions")
        self.assertEqual(self.config_path().read_bytes(), previous)

    def test_legacy_compatibility_does_not_ignore_changed_original_fields(self):
        self.make_legacy_config()
        previous = self.config_path().read_bytes()
        for flags in (("--prompt-version", "concise_v1"), ("--model", "different-model")):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                self.invoke(*flags)
        self.assertEqual(self.config_path().read_bytes(), previous)
        self.assertEqual(len(self.requests), 2)

    def test_partial_prompt_metadata_is_not_treated_as_legacy(self):
        self.invoke()
        config = self.read_config()
        del config["prompt_sha256"]
        self.write_json(self.config_path(), config)
        with self.assertRaises(SystemExit):
            self.invoke()
        self.assertEqual(len(self.requests), 2)


if __name__ == "__main__":
    unittest.main()
