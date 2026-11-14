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
        self.scorer = SimpleNamespace(
            f1_score=Mock(return_value=(0.0, 0.0, 0.0)),
            exact_match_score=Mock(return_value=False),
        )
        patches = [
            patch.object(baseline, "ROOT", self.root),
            patch.object(baseline, "evaluator", return_value=self.scorer),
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

    def invoke(self, *flags, run_id="mistral_test", limit=2, execute=True, expect_exit=None):
        args = ["--data", "data/synthetic.json", "--limit", str(limit)]
        if run_id is not None:
            args.extend(["--run-id", run_id])
        args.extend(flags)
        if execute:
            args.append("--execute")
        with contextlib.redirect_stdout(io.StringIO()) as output:
            if expect_exit is None:
                baseline.main(args)
            else:
                with self.assertRaises(SystemExit) as error:
                    baseline.main(args)
                self.assertEqual(error.exception.code, expect_exit)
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

    def test_ministral_models_omit_reasoning_options_and_record_null(self):
        for size in ("3b", "8b", "14b"):
            for version in ("latest", "2512"):
                model = f"ministral-{size}-{version}"
                with self.subTest(model=model):
                    offset = len(self.requests)
                    self.invoke("--model", model, run_id=model)
                    self.assertEqual(len(self.requests) - offset, 2)
                    for request in self.requests[offset:]:
                        self.assertEqual(request["model"], model)
                        self.assertNotIn("reasoning_effort", request)
                        self.assertNotIn("extra_body", request)
                        self.assertEqual(request["temperature"], 0)
                        self.assertEqual(request["max_tokens"], 128)
                    config = self.read_result("config.json", model)
                    self.assertEqual(config["model"], model)
                    self.assertIsNone(config["reasoning_effort"])
                    self.assertEqual(self.read_result("metrics.json", model)["status"],
                                     "COMPLETE")

    def test_high_reasoning_and_token_budget_reach_request_and_config(self):
        for flag in ("--reasoning-effort", "--reasoning_effort"):
            with self.subTest(flag=flag):
                run_id = flag.lstrip("-")
                offset = len(self.requests)
                self.invoke(flag, "high", "--max-tokens", "2048", run_id=run_id)
                for request in self.requests[offset:]:
                    self.assertEqual(request["extra_body"], {"reasoning_effort": "high"})
                    self.assertEqual(request["max_tokens"], 2048)
                self.assertEqual(len(self.requests) - offset, 2)
                config = self.read_result("config.json", run_id)
                self.assertEqual(config["reasoning_effort"], "high")
                self.assertEqual(config["max_tokens"], 2048)

    def test_auto_selects_compatible_large_effort_and_omits_unknown_model_option(self):
        cases = [
            ("mistral-large-4", "low"),
            ("mistral-large-4-0", "low"),
            ("mistral-large-latest", "low"),
            ("unknown-model-for-offline-test", None),
        ]
        for model, expected in cases:
            with self.subTest(model=model):
                offset = len(self.requests)
                self.invoke("--model", model, run_id=model)
                self.assertEqual(len(self.requests) - offset, 2)
                for request in self.requests[offset:]:
                    if expected is None:
                        self.assertNotIn("extra_body", request)
                    else:
                        self.assertEqual(request["extra_body"], {"reasoning_effort": expected})
                self.assertEqual(self.read_result("config.json", model)["reasoning_effort"], expected)

    def test_explicit_efforts_pass_through_for_unknown_models(self):
        for effort in ("none", "low", "medium", "high", "omit"):
            with self.subTest(effort=effort):
                offset = len(self.requests)
                self.invoke("--model", "unknown-model-for-offline-test",
                            "--reasoning-effort", effort, run_id=effort)
                for request in self.requests[offset:]:
                    if effort == "omit":
                        self.assertNotIn("extra_body", request)
                    else:
                        self.assertEqual(request["extra_body"], {"reasoning_effort": effort})
                expected = None if effort == "omit" else effort
                self.assertEqual(self.read_result("config.json", effort)["reasoning_effort"], expected)

    def test_known_reasoning_models_accept_their_supported_efforts(self):
        cases = [("mistral-small-2603", "high"),
                 ("mistral-medium-3-5", "none"),
                 ("mistral-medium-3", "high"),
                 ("mistral-medium-latest", "high"),
                 ("mistral-large-4", "medium"),
                 ("mistral-large-latest", "high")]
        for model, effort in cases:
            with self.subTest(model=model, effort=effort):
                offset = len(self.requests)
                self.invoke("--model", model, "--reasoning-effort", effort, run_id=model)
                self.assertEqual(len(self.requests) - offset, 2)
                for request in self.requests[offset:]:
                    self.assertEqual(request["extra_body"], {"reasoning_effort": effort})
                self.assertEqual(self.read_result("config.json", model)["reasoning_effort"], effort)

    def test_unsupported_known_model_efforts_fail_before_data_or_client_access(self):
        cases = []
        for model in ("mistral-small-2603", "mistral-small-latest",
                      "mistral-medium-3-5", "mistral-medium-3", "mistral-medium-latest"):
            cases.extend((model, effort) for effort in ("low", "medium"))
        cases.extend((model, "none") for model in
                     ("mistral-large-4", "mistral-large-4-0", "mistral-large-latest"))
        for size in ("3b", "8b", "14b"):
            for version in ("latest", "2512"):
                cases.extend((f"ministral-{size}-{version}", effort)
                             for effort in ("none", "low", "medium", "high"))
        with patch.object(baseline, "load_samples", side_effect=AssertionError("No dataset read")):
            for model, effort in cases:
                with self.subTest(model=model, effort=effort):
                    with contextlib.redirect_stderr(io.StringIO()):
                        with self.assertRaises(SystemExit):
                            self.invoke("--model", model, "--reasoning-effort", effort)
        self.assertEqual(self.clients, [])
        self.create.assert_not_called()
        self.load_dotenv.assert_not_called()
        self.assertFalse((self.root / "results").exists())

    def test_invalid_budget_or_effort_is_rejected_by_cli_without_loading_data(self):
        flags = [("--max-tokens", value) for value in ("0", "-1", "1.5", "not-a-number")]
        flags.append(("--reasoning-effort", "ultra"))
        with patch.object(baseline, "load_samples", side_effect=AssertionError("No dataset read")):
            for option, value in flags:
                with self.subTest(option=option, value=value):
                    with contextlib.redirect_stderr(io.StringIO()):
                        self.invoke(option, value, expect_exit=2)
        self.assertEqual(self.clients, [])
        self.create.assert_not_called()
        self.assertFalse((self.root / "results").exists())

    def test_changed_effort_or_token_budget_cannot_resume_same_run(self):
        self.invoke()
        before = self.snapshot()
        for flags in (("--reasoning-effort", "high"), ("--max-tokens", "512")):
            with self.subTest(flags=flags):
                with self.assertRaisesRegex(SystemExit, "different configuration"):
                    self.invoke(*flags)
                self.assertEqual(self.snapshot(), before)
                self.assertEqual(len(self.requests), 2)
                self.assertEqual(len(self.clients), 1)

    def test_equivalent_auto_and_explicit_efforts_resume_existing_records(self):
        for model, explicit in (("mistral-small-latest", "none"),
                                ("ministral-14b-2512", "omit")):
            with self.subTest(model=model, explicit=explicit):
                offset = len(self.requests)
                self.invoke("--model", model, run_id=model)
                config_before = (self.result_dir(model) / "config.json").read_bytes()
                records = self.read_result("records.json", model)
                del records["two"]
                self.write_json(self.result_dir(model) / "records.json", records)
                self.invoke("--model", model, "--reasoning-effort", explicit, run_id=model)
                self.assertEqual(len(self.requests) - offset, 3)
                self.assertEqual(self.requests[-1]["messages"][-1]["content"], "Question two?")
                self.assertEqual((self.result_dir(model) / "config.json").read_bytes(), config_before)
                self.invoke("--model", model, run_id=model)
                self.assertEqual(len(self.requests) - offset, 3)
                self.assertEqual(self.read_result("metrics.json", model)["status"], "COMPLETE")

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

    def test_mixed_content_chunks_score_and_save_only_final_text(self):
        ordinary_response = self.create.side_effect
        chunks = [
            {"type": "thinking", "text": "PRIVATE_DECOY",
             "thinking": [{"type": "text", "text": "PRIVATE_THOUGHT"}]},
            SimpleNamespace(type="thinking", text="PRIVATE_OBJECT_DECOY",
                            thinking=[SimpleNamespace(type="text", text="PRIVATE_OBJECT_THOUGHT")]),
            {"type": "text", "text": "  final "},
            SimpleNamespace(type="text", text="answer  "),
        ]

        def respond_with_chunks(**kwargs):
            response = ordinary_response(**kwargs)
            response.choices[0].message.content = chunks
            return response

        self.create.side_effect = respond_with_chunks
        output = self.invoke("--reasoning-effort", "high")
        expected_scores = [("final answer", row["answer"]) for row in self.rows]
        self.assertEqual([item.args for item in self.scorer.f1_score.call_args_list], expected_scores)
        self.assertEqual([item.args for item in self.scorer.exact_match_score.call_args_list], expected_scores)
        records = self.read_result("records.json")
        self.assertEqual([records[row["_id"]]["prediction"] for row in self.rows],
                         ["final answer", "final answer"])
        self.assertEqual(self.read_result("predictions.json")["answer"],
                         {"one": "final answer", "two": "final answer"})
        for private_text in ("PRIVATE_DECOY", "PRIVATE_THOUGHT",
                             "PRIVATE_OBJECT_DECOY", "PRIVATE_OBJECT_THOUGHT"):
            self.assertNotIn(private_text, output)
            for path in self.result_dir().glob("*.json"):
                self.assertNotIn(private_text, path.read_text(encoding="utf-8"))

    def test_thinking_only_truncation_is_an_empty_answer_with_length_metrics(self):
        ordinary_response = self.create.side_effect

        def respond_with_thinking_only(**kwargs):
            response = ordinary_response(**kwargs)
            response.choices[0].message.content = [
                {"type": "thinking", "thinking": [{"type": "text", "text": "private thought"}]}]
            response.choices[0].finish_reason = "length"
            return response

        self.create.side_effect = respond_with_thinking_only
        self.invoke("--reasoning-effort", "high", "--max-tokens", "1")
        self.assertEqual([item.args[0] for item in self.scorer.f1_score.call_args_list], ["", ""])
        self.assertEqual(self.read_result("predictions.json")["answer"], {"one": "", "two": ""})
        metrics = self.read_result("metrics.json")
        self.assertEqual(metrics["empty"], 2)
        self.assertEqual(metrics["truncated"], 2)
        self.assertEqual(metrics["completed"], 2)
        self.assertEqual(metrics["status"], "COMPLETE")

    def test_extract_answer_normalizes_plain_values_and_rejects_bad_shapes(self):
        self.assertEqual(baseline.extract_answer(" \n final answer \t"), "final answer")
        self.assertEqual(baseline.extract_answer(None), "")
        self.assertEqual(baseline.extract_answer([]), "")
        invalid = [
            123,
            {"type": "text", "text": "invalid top-level dict"},
            [None],
            [{"text": "missing type"}],
            [{"type": "text"}],
            [{"type": "text", "text": None}],
            [SimpleNamespace(type="text", text=123)],
            [{"type": "image_url", "image_url": "unused-image"}],
        ]
        for content in invalid:
            with self.subTest(content=content):
                with self.assertRaises(ValueError):
                    baseline.extract_answer(content)

    def test_malformed_content_preserves_completed_answers_and_exits_nonzero(self):
        ordinary_response = self.create.side_effect

        def malformed_second(**kwargs):
            response = ordinary_response(**kwargs)
            if len(self.requests) == 2:
                response.choices[0].message.content = [{"type": "text", "text": 123}]
            return response

        self.create.side_effect = malformed_second
        output = self.invoke("--reasoning-effort", "high", expect_exit=1)
        self.assertIn("ValueError", output)
        self.assertEqual(self.create.call_count, 2)
        self.assertEqual(self.scorer.f1_score.call_count, 1)
        self.assertEqual(set(self.read_result("records.json")), {"one"})
        self.assertEqual(self.read_result("predictions.json")["answer"], {"one": "mock answer"})
        metrics = self.read_result("metrics.json")
        self.assertEqual((metrics["completed"], metrics["planned"], metrics["status"]),
                         (1, 2, "PARTIAL"))
        self.create.side_effect = ordinary_response
        self.invoke("--reasoning-effort", "high")
        self.assertEqual(self.create.call_count, 3)
        self.assertEqual(self.requests[-1]["messages"][-1]["content"], "Question two?")
        self.assertEqual(self.read_result("metrics.json")["status"], "COMPLETE")

    def test_api_error_redacts_key_and_keeps_partial_results_resumable(self):
        ordinary_response = self.create.side_effect

        def fail_second(**kwargs):
            if len(self.requests) == 1:
                raise RuntimeError("Rejected credential " + self.KEY)
            return ordinary_response(**kwargs)

        self.create.side_effect = fail_second
        output = self.invoke(expect_exit=1)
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

    def test_first_api_error_exits_nonzero_and_saves_empty_partial_summary(self):
        self.create.side_effect = RuntimeError("reasoning_effort is not enabled for this model")
        output = self.invoke("--model", "ministral-3b-latest", expect_exit=1)
        self.assertIn("reasoning_effort is not enabled for this model", output)
        self.assertEqual(self.create.call_count, 1)
        self.assertEqual(len(self.clients), 1)
        self.assertFalse((self.result_dir() / "records.json").exists())
        self.assertEqual(self.read_result("metrics.json"),
                         {"completed": 0, "planned": 2, "status": "PARTIAL"})
        self.assertEqual(self.read_result("predictions.json"), {"answer": {}, "sp": {}})
        self.assert_no_key_saved(output)


if __name__ == "__main__":
    unittest.main()
