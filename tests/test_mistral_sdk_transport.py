"""Exercise the installed OpenAI SDK with an entirely in-memory HTTP transport."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import baseline_mistral_api as baseline


HTTP_MODULE = ("httpx2" if importlib.util.find_spec("httpx2") is not None else "httpx")


@unittest.skipUnless(all(importlib.util.find_spec(name) is not None
                         for name in ("openai", HTTP_MODULE, "dotenv")),
                     "Install the baseline dependencies to test the real SDK transport")
class MistralSDKTransportTests(unittest.TestCase):
    def test_serialized_effort_and_chunk_responses_with_real_sdk(self):
        httpx = __import__(HTTP_MODULE)
        from openai import OpenAI as RealOpenAI

        cases = [
            ("mistral-small-2603", "high", [
                {"type": "thinking", "thinking": [{"type": "text", "text": "UNSCORED_TRACE"}]},
                {"type": "text", "text": " final answer "},
            ], "final answer"),
            ("ministral-14b-2512", "omit", " final answer ", "final answer"),
        ]
        for model, effort, content, expected_answer in cases:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "data.json").write_text(json.dumps([
                    {"_id": "one", "question": "Synthetic question?", "answer": expected_answer}
                ]), encoding="utf-8")
                captured = []

                def handle(request):
                    self.assertEqual(str(request.url), "https://api.mistral.ai/v1/chat/completions")
                    self.assertEqual(request.headers["authorization"], "Bearer synthetic-sdk-key")
                    captured.append(json.loads(request.content))
                    return httpx.Response(200, json={
                        "id": "synthetic-completion", "object": "chat.completion", "created": 1,
                        "model": model,
                        "choices": [{"index": 0, "finish_reason": "stop",
                                     "message": {"role": "assistant", "content": content}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 40, "total_tokens": 50},
                    })

                with httpx.Client(transport=httpx.MockTransport(handle), trust_env=False) as http:
                    def client(**kwargs):
                        return RealOpenAI(**kwargs, http_client=http)

                    evaluator = SimpleNamespace(
                        f1_score=lambda prediction, gold: (float(prediction == gold), 0, 0),
                        exact_match_score=lambda prediction, gold: prediction == gold,
                    )
                    with contextlib.ExitStack() as stack:
                        stack.enter_context(patch.object(baseline, "ROOT", root))
                        stack.enter_context(patch.object(baseline, "evaluator", return_value=evaluator))
                        stack.enter_context(patch("openai.OpenAI", side_effect=client))
                        stack.enter_context(patch("dotenv.load_dotenv", return_value=False))
                        stack.enter_context(patch.dict(os.environ, {"MISTRAL_API_KEY": "synthetic-sdk-key"}, clear=True))
                        stack.enter_context(patch.object(socket.socket, "connect", side_effect=AssertionError("No network")))
                        stack.enter_context(patch.object(socket, "getaddrinfo", side_effect=AssertionError("No network")))
                        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                        baseline.main([
                            "--data", "data.json", "--limit", "1", "--run-id", "sdk_test",
                            "--model", model, "--reasoning-effort", effort,
                            "--max-tokens", "4096", "--execute",
                        ])

                self.assertEqual(len(captured), 1)
                self.assertEqual(captured[0]["model"], model)
                self.assertEqual(captured[0]["max_tokens"], 4096)
                self.assertNotIn("extra_body", captured[0])
                if effort == "omit":
                    self.assertNotIn("reasoning_effort", captured[0])
                else:
                    self.assertEqual(captured[0]["reasoning_effort"], effort)
                result_dir = root / "results/sdk_test"
                records = json.loads((result_dir / "records.json").read_text(encoding="utf-8"))
                self.assertEqual(records["one"]["prediction"], expected_answer)
                self.assertEqual(records["one"]["em"], 1)
                for output in result_dir.glob("*.json"):
                    self.assertNotIn("UNSCORED_TRACE", output.read_text(encoding="utf-8"))
                    self.assertNotIn("synthetic-sdk-key", output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
