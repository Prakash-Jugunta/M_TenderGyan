import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from openai import BadRequestError, InternalServerError

import src.benchmark_pipeline as pipeline
from src.judge import (
    FIELD_GROUPS,
    REQUIRED_FIELDS,
    build_judge_prompts,
    deterministic_json_score,
    evaluate_candidates_with_judge,
)
from src.providers import api_error_details, call_candidate, call_nemotron_judge
from src.statistics_analysis import run_statistics


def _candidate_output():
    result: dict[str, object] = {field: "value" for field in REQUIRED_FIELDS}
    result["products_table"] = []
    return json.dumps(result)


def _judge_group_response(fields, labels, score_by_label, insufficient_field=None):
    evidence_status = {
        field: "insufficient" if field == insufficient_field else "sufficient"
        for field in fields
    }
    field_scores = {}
    for field in fields:
        field_scores[field] = {}
        for label in labels:
            correctness, completeness, groundedness = score_by_label[label]
            field_scores[field][label] = {
                "factual_correctness": correctness,
                "completeness": completeness,
                "groundedness": groundedness,
            }
    feedback = {
        label: {
            "strengths": [f"{label} strength"],
            "unsupported_claims": [],
            "missing_fields": [],
            "field_issues": [],
            "summary": f"{label} summary",
        }
        for label in labels
    }
    return json.dumps({
        "evidence_status": evidence_status,
        "field_scores": field_scores,
        "candidate_feedback": feedback,
    })


class JudgeTests(unittest.TestCase):
    def test_field_groups_cover_all_required_fields(self):
        grouped_fields = [field for _, fields in FIELD_GROUPS for field in fields]
        self.assertEqual(set(grouped_fields), set(REQUIRED_FIELDS))
        self.assertEqual(len(grouped_fields), len(REQUIRED_FIELDS))
        self.assertLessEqual(max(len(fields) for _, fields in FIELD_GROUPS), 4)

    def test_prompt_keeps_candidates_anonymous_and_uses_original_evidence(self):
        _, user = build_judge_prompts(
            "Tender number: T-123; due date: 2030-01-01",
            {
                "Candidate A": {"tender_number": "T-123"},
                "Candidate B": {"tender_number": "T-999"},
                "Candidate C": {"tender_number": "T-123"},
            },
            '{"tender_number": "Complete tender reference number"}',
            ("tender_number",),
            ["Candidate A", "Candidate B", "Candidate C"],
        )
        self.assertIn("T-123", user)
        self.assertIn("tender_number evidence", user)
        self.assertIn("None of the candidates is a reference answer or ground truth", user)
        self.assertIn("evidence_status", user)
        self.assertNotIn("DeepSeek", user)
        self.assertNotIn("Sarvam", user)

    def test_judge_aggregates_group_scores_for_all_candidates(self):
        answers = {
            "Gemini": _candidate_output(),
            "DeepSeek": _candidate_output(),
            "Sarvam": _candidate_output(),
        }
        labels = ["Candidate A", "Candidate B", "Candidate C"]
        score_by_label = {
            "Candidate A": (80, 60, 100),
            "Candidate B": (70, 50, 90),
            "Candidate C": (60, 40, 80),
        }
        calls = []

        def fake_call(*args):
            user = args[3]
            _, fields = FIELD_GROUPS[len(calls)]
            calls.append(user)
            return {
                "raw_response": _judge_group_response(fields, labels, score_by_label),
                "finish_reason": "stop",
                "latency_seconds": 0.1,
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }

        with patch("src.judge.call_nemotron_judge", side_effect=fake_call):
            result = evaluate_candidates_with_judge(
                object(),
                "nvidia/nemotron-test",
                "Tender number: T-123",
                answers,
                '{"tender_number": "Tender number"}',
            )

        self.assertEqual(len(calls), len(FIELD_GROUPS))
        self.assertEqual(result["evaluation_status"], "completed")
        self.assertEqual(result["candidates"]["Gemini"]["weighted_score"], 82)
        self.assertEqual(result["candidates"]["DeepSeek"]["weighted_score"], 73)
        self.assertEqual(result["candidates"]["Sarvam"]["weighted_score"], 64)
        self.assertEqual(result["candidates"]["Gemini"]["summary"], "Candidate A summary")
        self.assertNotIn("Gemini", calls[0])

    def test_evidence_gaps_are_not_scored_as_candidate_errors(self):
        answers = {name: _candidate_output() for name in ("Gemini", "DeepSeek", "Sarvam")}
        labels = ["Candidate A", "Candidate B", "Candidate C"]
        scores = {label: (80, 70, 90) for label in labels}
        calls = []

        def fake_call(*args):
            calls.append(args)
            index = len(calls)
            index -= 1
            _, fields = FIELD_GROUPS[index]
            return {
                "raw_response": _judge_group_response(
                    fields, labels, scores,
                    insufficient_field="due_date" if "due_date" in fields else None,
                ),
                "finish_reason": "stop",
                "latency_seconds": 0.1,
                "usage": None,
            }

        with patch("src.judge.call_nemotron_judge", side_effect=fake_call):
            result = evaluate_candidates_with_judge(
                object(), "nvidia/nemotron-test", "Partial source", answers,
                '{"due_date": "Submission deadline"}',
            )

        for candidate in result["candidates"].values():
            self.assertIsNone(candidate["field_scores"]["due_date"])
            self.assertEqual(candidate["evidence_status"]["due_date"], "insufficient")
            self.assertEqual(candidate["scored_field_count"], len(REQUIRED_FIELDS) - 1)
            self.assertIsNotNone(candidate["weighted_score"])

    def test_failed_group_leaves_no_tender_level_score(self):
        answers = {name: _candidate_output() for name in ("Gemini", "DeepSeek", "Sarvam")}
        labels = ["Candidate A", "Candidate B", "Candidate C"]
        scores = {label: (80, 80, 80) for label in labels}
        calls = []

        def fake_call(*args):
            calls.append(args)
            index = len(calls)
            index -= 1
            if index == 0:
                raise RuntimeError("judge request rejected")
            _, fields = FIELD_GROUPS[index]
            return {
                "raw_response": _judge_group_response(fields, labels, scores),
                "finish_reason": "stop",
                "latency_seconds": 0.1,
                "usage": None,
            }

        with patch("src.judge.call_nemotron_judge", side_effect=fake_call):
            result = evaluate_candidates_with_judge(
                object(), "nvidia/nemotron-test", "PDF evidence", answers,
                '{"tender_number": "reference"}',
            )

        self.assertEqual(result["evaluation_status"], "failed")
        self.assertEqual(len(calls), len(FIELD_GROUPS))
        self.assertTrue(all(item["weighted_score"] is None for item in result["candidates"].values()))

    def test_json_validity_is_deterministic(self):
        score, audit = deterministic_json_score('{"tender_number": "T-1"}')
        self.assertEqual(score, round(100 / len(REQUIRED_FIELDS), 2))
        self.assertTrue(audit["is_valid_json_object"])
        self.assertEqual(deterministic_json_score("not json")[0], 0)

    def test_nemotron_request_disables_thinking(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content='{"ok": true}'),
                finish_reason="stop",
            )],
            usage=None,
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=Mock(return_value=response)),
            )
        )
        with patch("src.providers.env", side_effect=lambda *args: args[1] if len(args) > 1 else ""):
            call_nemotron_judge(client, "nvidia/test", "system", "user")
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(
            request["extra_body"]["chat_template_kwargs"]["enable_thinking"],
            False,
        )
        self.assertEqual(request["max_tokens"], 4096)

    def test_api_error_details_include_status_and_body(self):
        class ApiError(Exception):
            status_code = 404
            code = "not_found"
            body = {"error": {"message": "model unavailable"}}

        details = api_error_details(ApiError("request failed"))
        self.assertEqual(details["status_code"], 404)
        self.assertEqual(details["code"], "not_found")
        self.assertEqual(details["body"], {"error": {"message": "model unavailable"}})

    def test_gemini_retries_temporary_503_then_succeeds(self):
        response = Mock(status_code=503, headers={}, request=Mock(method="POST", url="https://example.test"))
        temporary_error = InternalServerError(
            "service unavailable",
            response=response,
            body={"error": {"status": "UNAVAILABLE"}},
        )
        settings = {
            "GEMINI_MAX_ATTEMPTS": "3",
            "GEMINI_RETRY_DELAY_SECONDS": "2",
            "GEMINI_MAX_OUTPUT_TOKENS": "16000",
        }
        with (
            patch("src.providers.env", side_effect=lambda name, default="": settings.get(name, default)),
            patch("src.providers._call", side_effect=[
                temporary_error,
                {"answer": '{"ok": true}', "finish_reason": "stop"},
            ]) as request,
            patch("src.providers.time.sleep") as sleep,
        ):
            result = call_candidate("Gemini", object(), "gemini-test", "prompt")

        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(2)
        self.assertEqual(result["answer"], '{"ok": true}')

    def test_gemini_does_not_retry_permanent_api_errors(self):
        response = Mock(status_code=400, headers={}, request=Mock(method="POST", url="https://example.test"))
        permanent_error = BadRequestError(
            "invalid request",
            response=response,
            body={"error": {"status": "INVALID_ARGUMENT"}},
        )
        with (
            patch("src.providers._call", side_effect=permanent_error) as request,
            patch("src.providers.time.sleep") as sleep,
        ):
            with self.assertRaises(BadRequestError):
                call_candidate("Gemini", object(), "gemini-test", "prompt")

        request.assert_called_once()
        sleep.assert_not_called()


class PipelineTests(unittest.TestCase):
    def test_evaluation_cache_key_tracks_judge_output_budget(self):
        metadata = {"pdf_sha256": "pdf-hash", "prompt_sha256": "prompt-hash"}
        candidate_hashes = {"Gemini": "answer-hash"}
        budget = "4096"
        with patch(
            "src.benchmark_pipeline.env",
            side_effect=lambda name, default="": budget if name == "NVIDIA_JUDGE_MAX_OUTPUT_TOKENS" else default,
        ):
            first = pipeline._evaluation_cache_key(metadata, candidate_hashes)
            budget = "8192"
            second = pipeline._evaluation_cache_key(metadata, candidate_hashes)
        self.assertNotEqual(first, second)

    def test_generation_caches_matching_candidate_outputs(self):
        class Client:
            def close(self):
                pass

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            batch = root / "pdfs"
            batch.mkdir()
            (batch / "tender.pdf").write_bytes(b"PDF")
            clients = {name: Client() for name in ("Gemini", "DeepSeek", "Sarvam")}
            calls = []
            with (
                patch.object(pipeline, "RESULTS_ROOT", root / "results"),
                patch("src.benchmark_pipeline.create_candidate_clients", return_value=clients),
                patch("src.benchmark_pipeline.extract_pdf_text", return_value=("original PDF text", [])),
                patch("src.benchmark_pipeline.call_candidate", side_effect=lambda name, *_: (
                    calls.append(name) or {"answer": f"{name} output"}
                )),
            ):
                experiment = pipeline.run_generation(batch, 1, "cache-test")
                pipeline.run_generation(batch, 1, "cache-test")

            self.assertEqual(len(calls), 3)
            self.assertTrue((experiment / "inputs" / "tender").is_dir())
            self.assertEqual(len(list((experiment / "candidates").rglob("*.json"))), 3)

    def test_evaluation_reuses_saved_outputs_without_regeneration(self):
        class Client:
            def close(self):
                pass

        labels = {
            "Gemini": (80, 70, 90),
            "DeepSeek": (70, 60, 80),
            "Sarvam": (60, 50, 70),
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            batch = root / "pdfs"
            batch.mkdir()
            (batch / "tender.pdf").write_bytes(b"PDF")
            clients = {name: Client() for name in labels}
            candidate_results = {
                name: {
                    "weighted_score": score[0],
                    "scores": {
                        "factual_correctness": score[0],
                        "completeness": score[1],
                        "groundedness": score[2],
                        "json_validity": 100,
                    },
                    "field_scores": {"due_date": None},
                    "evidence_status": {"due_date": "insufficient"},
                    "strengths": [],
                    "unsupported_claims": [],
                    "missing_fields": [],
                    "field_issues": [],
                    "summary": "checked",
                    "json_audit": {},
                    "scored_field_count": len(REQUIRED_FIELDS),
                }
                for name, score in labels.items()
            }
            judge_result = {
                "judge_model": "nvidia/test",
                "evaluation_status": "completed",
                "candidates": candidate_results,
                "groups": [],
                "failures": [],
                "latency_seconds": 1,
                "judge_prompt_sha256": "prompt",
            }
            with (
                patch.object(pipeline, "RESULTS_ROOT", root / "results"),
                patch("src.benchmark_pipeline.create_candidate_clients", return_value=clients),
                patch("src.benchmark_pipeline.extract_pdf_text", return_value=("original PDF text", [])),
                patch("src.benchmark_pipeline.call_candidate", side_effect=lambda name, *_: {"answer": f"{name} output"}),
                patch("src.benchmark_pipeline.create_nvidia_judge_client", return_value=Client()),
                patch(
                    "src.benchmark_pipeline.evaluate_candidates_with_judge",
                    return_value=judge_result,
                ) as evaluate,
            ):
                experiment = pipeline.run_generation(batch, 1, "evaluation-cache-test")
                first = pipeline.run_evaluation(1, "evaluation-cache-test")
                second = pipeline.run_evaluation(1, "evaluation-cache-test")

            self.assertEqual(evaluate.call_count, 1)
            self.assertEqual(first[0]["status"], "completed")
            self.assertEqual(second[0]["model_scores"]["Gemini"], 80)
            self.assertTrue((experiment / "reports" / "comparison.csv").exists())
            self.assertTrue((experiment / "reports" / "comparison.html").exists())


class StatisticsTests(unittest.TestCase):
    def test_statistics_exclude_partial_or_unfinished_tenders(self):
        rows = [
            {
                "status": "completed",
                "comparison_eligible": True,
                "model_scores": {"Gemini": 80, "DeepSeek": 81, "Sarvam": 82},
            },
            {
                "status": "partial",
                "comparison_eligible": True,
                "model_scores": {"Gemini": 10, "DeepSeek": 10, "Sarvam": 10},
            },
            {
                "status": "completed",
                "comparison_eligible": True,
                "model_scores": {"Gemini": 90, "DeepSeek": None, "Sarvam": 92},
            },
        ]
        result = run_statistics(rows, min_n=2)
        self.assertEqual(result["eligible_tenders"], 1)
        self.assertEqual(result["model_descriptives"]["Gemini"]["mean"], 80)


if __name__ == "__main__":
    unittest.main()
