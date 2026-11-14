"""Offline Mistral integration tests; synthetic keys and no network access."""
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
from unittest.mock import Mock, patch

import baseline_local as deepseek
import baseline_mistral_api as baseline


class MistralAPITests(unittest.TestCase):
    KEY = "synthetic-mistral-key-for-offline-tests"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="hotpot_mistral_test_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.requests = []
        self.clients = []
        self.rows = [
            {"_id": "one", "question": "Question one?", "answer": "PRIVATE_GOLD",
             "type": "bridge", "context": [["PRIVATE_CONTEXT", ["PRIVATE_SENTENCE"]]],
             "supporting_facts": [["PRIVATE_SUPPORT", 0]]},
            {"_id": "two", "question": "Question two?", "answer": "PRIVATE_GOLD_2",
             "type": "comparison", "context": [], "supporting_facts": []},
        ]
        self.write_json(self.root / "data/synthetic.json", self.rows)

        def create(**kwargs):
            self.requests.append(copy.deepcopy(kwargs))
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content="mock answer"), finish_reason="stop")],
                usage=SimpleNamespace(total_tokens=12), model="mock-returned-model",
            )

        self.create = Mock(side_effect=create)

        def client(**kwargs):
            self.clients.append(kwargs)
            return SimpleNamespace(chat=SimpleNamespace(
                completions=SimpleNamespace(create=self.create)))

        openai = ModuleType("openai")
        openai.OpenAI = client
        dotenv = ModuleType("dotenv")
        self.load_dotenv = Mock(return_value=False)
        dotenv.load_dotenv = self.load_dotenv
        evaluator = SimpleNamespace(
            f1_score=lambda prediction, gold: (0.0, 0.0, 0.0),
            exact_match_score=lambda prediction, gold: False,
        )
        patches = [
            patch.object(baseline, "ROOT", self.root),
            patch.object(baseline, "evaluator", return_value=evaluator),
            patch.dict(sys.modules, {"openai": openai, "dotenv": dotenv}),
            patch.dict(os.environ, {"MISTRAL_API_KEY": self.KEY}, clear=True),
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

    def invoke(self, *flags, run_id="mistral_test", limit=2, execute=True):
        args = ["--data", "data/synthetic.json", "--limit", str(limit)]
        if run_id is not None:
            args.extend(["--run-id", run_id])
        args.extend(flags)
        if execute:
            args.append("--execute")
        with contextlib.redirect_stdout(io.StringIO()) as output:
            baseline.main(args)
        return output.getvalue()

    def result_dir(self, run_id="mistral_test"):
        return self.root / "results" / run_id

    def read_result(self, name, run_id="mistral_test"):
        return json.loads((self.result_dir(run_id) / name).read_text(encoding="utf-8"))

    def snapshot(self, run_id="mistral_test"):
        return {path.name: path.read_bytes() for path in self.result_dir(run_id).iterdir()}

    def assert_no_key_saved(self, output):
        self.assertNotIn(self.KEY, output)
        for path in (self.root / "results").rglob("*.json"):
            self.assertNotIn(self.KEY, path.read_text(encoding="utf-8"))

    def test_default_request_uses_mistral_and_disables_reasoning(self):
        output = self.invoke(run_id=None)
        self.assertEqual(len(self.clients), 1)
        self.assertEqual(self.clients[0]["api_key"], self.KEY)
        self.assertEqual(self.clients[0]["base_url"], "https://api.mistral.ai/v1")
        self.load_dotenv.assert_called_once_with(self.root / ".env")
        self.assertEqual(len(self.requests), 2)
        for request, row in zip(self.requests, self.rows):
            self.assertEqual(request["model"], "mistral-small-latest")
            self.assertEqual(request["messages"], [
                {"role": "system", "content": "answers questions"},
                {"role": "user", "content": row["question"]},
            ])
            self.assertEqual(request["temperature"], 0)
            self.assertEqual(request["max_tokens"], 128)
            self.assertEqual(request["extra_body"], {"reasoning_effort": "none"})
            self.assertNotIn("PRIVATE_", json.dumps(request))
        config = self.read_result("config.json", "mistral_direct_smoke_v1")
        self.assertEqual(config["provider"], "mistral")
        self.assertEqual(config["base_url"], "https://api.mistral.ai/v1")
        self.assertEqual(config["reasoning_effort"], "none")
        self.assertNotIn("thinking", config)
        self.assertEqual(config["prompt_version"], "minV1")
        self.assertEqual(self.read_result("metrics.json", "mistral_direct_smoke_v1")["status"],
                         "COMPLETE")
        self.assert_no_key_saved(output)

    def test_deepseek_key_cannot_substitute_for_missing_mistral_key(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "synthetic-deepseek-key"}, clear=True):
            with self.assertRaisesRegex(SystemExit, "MISTRAL_API_KEY"):
                self.invoke()
        self.assertEqual(self.clients, [])
        self.assertFalse((self.root / "results").exists())

    def test_preview_and_prompt_listing_need_no_key_client_or_dotenv(self):
        self.load_dotenv.side_effect = AssertionError("Preview must not load .env")
        with patch.dict(os.environ, {}, clear=True):
            output = self.invoke("--prompt-version", "longV1", execute=False)
            self.assertIn("Preview only", output)
            with patch.object(baseline, "load_samples", side_effect=AssertionError("No dataset read")):
                with contextlib.redirect_stdout(io.StringIO()) as listing:
                    baseline.main(["--list-prompts"])
        for name in ("minV1", "midV1", "longV1"):
            self.assertIn(name, listing.getvalue())
        self.assertEqual(self.clients, [])
        self.assertEqual(self.requests, [])
        self.load_dotenv.assert_not_called()
        self.assertFalse((self.root / "results").exists())

    def test_prompt_texts_and_custom_prompt_behavior_are_preserved(self):
        self.assertEqual(baseline.PROMPTS, deepseek.PROMPTS)
        text = "Return a short answer.\nPreserve this exact newline.\n"
        (self.root / "custom.txt").write_text(text, encoding="utf-8")
        self.invoke("--prompt-file", "custom.txt")
        self.assertEqual(self.requests[0]["messages"][0]["content"], text)
        config = self.read_result("config.json")
        self.assertEqual(config["prompt_version"], "custom")
        self.assertEqual(config["prompt_source"], "custom.txt")
        self.assertEqual(config["prompt_sha256"], hashlib.sha256(text.encode("utf-8")).hexdigest())
        for flag in ("--prompt-version", "--prompt"):
            with self.subTest(flag=flag):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        self.invoke(flag, "minV1", "--prompt-file", "custom.txt")
                self.assertEqual(error.exception.code, 2)
        self.assertEqual(len(self.requests), 2)

    def test_resume_requests_only_missing_answers_then_skips_completed_run(self):
        self.invoke()
        config_before = (self.result_dir() / "config.json").read_bytes()
        records = self.read_result("records.json")
        del records["two"]
        self.write_json(self.result_dir() / "records.json", records)
        self.invoke()
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(self.requests[-1]["messages"][-1]["content"], "Question two?")
        self.assertEqual(self.read_result("metrics.json")["completed"], 2)
        self.invoke()
        self.assertEqual(len(self.requests), 3)
        self.assertEqual((self.result_dir() / "config.json").read_bytes(), config_before)

    def test_model_prompt_or_selected_questions_cannot_resume_same_run(self):
        self.invoke()
        before = self.snapshot()
        attempts = [(("--model", "another-model"), 2),
                    (("--prompt-version", "midV1"), 2),
                    ((), 1)]
        for flags, limit in attempts:
            with self.subTest(flags=flags, limit=limit):
                with self.assertRaisesRegex(SystemExit, "different configuration"):
                    self.invoke(*flags, limit=limit)
                self.assertEqual(self.snapshot(), before)
                self.assertEqual(len(self.requests), 2)
                self.assertEqual(len(self.clients), 1)

    def test_other_provider_or_endpoint_results_are_not_reused_or_overwritten(self):
        self.invoke()
        original_config = self.read_result("config.json")
        for field, value in (("provider", "deepseek"), ("base_url", "https://api.deepseek.com")):
            with self.subTest(field=field):
                incompatible = dict(original_config, **{field: value})
                self.write_json(self.result_dir() / "config.json", incompatible)
                before = self.snapshot()
                with self.assertRaisesRegex(SystemExit, "different configuration"):
                    self.invoke()
                self.assertEqual(self.snapshot(), before)
                self.assertEqual(len(self.requests), 2)
                self.assertEqual(len(self.clients), 1)

    def test_partial_prompt_metadata_is_rejected_without_changing_results(self):
        self.invoke()
        original_config = self.read_result("config.json")
        metadata = {"prompt_version", "prompt_source", "prompt_sha256"}
        partial_sets = [
            {"prompt_version"}, {"prompt_source"}, {"prompt_sha256"},
            {"prompt_version", "prompt_source"},
            {"prompt_version", "prompt_sha256"},
            {"prompt_source", "prompt_sha256"},
        ]
        for retained in partial_sets:
            with self.subTest(retained=sorted(retained)):
                incomplete = {key: value for key, value in original_config.items()
                              if key not in metadata or key in retained}
                self.write_json(self.result_dir() / "config.json", incomplete)
                before = self.snapshot()
                with self.assertRaisesRegex(SystemExit, "incomplete prompt metadata"):
                    self.invoke()
                self.assertEqual(self.snapshot(), before)
                self.assertEqual(len(self.requests), 2)
                self.assertEqual(len(self.clients), 1)

    def test_api_error_redacts_key_and_keeps_partial_results_resumable(self):
        ordinary_response = self.create.side_effect

        def fail_second(**kwargs):
            if len(self.requests) == 1:
                raise RuntimeError("Rejected credential " + self.KEY)
            return ordinary_response(**kwargs)

        self.create.side_effect = fail_second
        output = self.invoke()
        self.assertIn("[REDACTED]", output)
        self.assert_no_key_saved(output)
        self.assertEqual(set(self.read_result("records.json")), {"one"})
        self.assertEqual(self.read_result("metrics.json")["status"], "PARTIAL")
        self.create.side_effect = ordinary_response
        output = self.invoke()
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[-1]["messages"][-1]["content"], "Question two?")
        self.assertEqual(self.read_result("metrics.json")["status"], "COMPLETE")
        self.assert_no_key_saved(output)


if __name__ == "__main__":
    unittest.main()
