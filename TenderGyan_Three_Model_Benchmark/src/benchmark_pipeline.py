import csv
import hashlib
import html
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from .config import (
    CANDIDATE_MODELS,
    NVIDIA_BASE_URL,
    NVIDIA_JUDGE_MODEL,
    ROOT,
    WEIGHTS,
    env,
)
from .judge import evaluate_candidates_with_judge
from .pdf_utils import extract_pdf_text
from .providers import (
    api_error_details,
    call_candidate,
    create_candidate_clients,
    create_nvidia_judge_client,
)
from .statistics_analysis import run_statistics
from .tendergyan_prompt import (
    build_tender_overview_instructions,
    build_tender_overview_prompt,
    prepare_tender_content,
)

RESULTS_ROOT = ROOT / "results"
PDF_DIR = ROOT / "data" / "pdfs"
PROMPT_SOURCE = ROOT / "src" / "tendergyan_prompt.py"
PIPELINE_SCHEMA_VERSION = 1


def sha256_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _generation_settings():
    return {
        "GEMINI_MAX_OUTPUT_TOKENS": env("GEMINI_MAX_OUTPUT_TOKENS", "16000"),
        "DEEPSEEK_MAX_OUTPUT_TOKENS": env("DEEPSEEK_MAX_OUTPUT_TOKENS", "16000"),
        "SARVAM_MAX_OUTPUT_TOKENS": env("SARVAM_MAX_OUTPUT_TOKENS", "24000"),
        "SARVAM_REASONING_EFFORT": env("SARVAM_REASONING_EFFORT", "low"),
    }


def _experiment_config():
    return {
        "schema_version": PIPELINE_SCHEMA_VERSION,
        "candidate_models": CANDIDATE_MODELS,
        "generation_settings": _generation_settings(),
        "prompt_source_sha256": sha256_file(PROMPT_SOURCE),
    }


def _canonical_hash(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256_text(encoded)


def resolve_experiment(experiment_name=None):
    config = _experiment_config()
    config_hash = _canonical_hash(config)
    if experiment_name:
        if Path(experiment_name).name != experiment_name or experiment_name in {".", ".."}:
            raise ValueError("Experiment name must be a single folder name.")
        name = experiment_name
    else:
        name = f"experiment_{config_hash[:12]}"

    experiment_dir = RESULTS_ROOT / name
    manifest_path = experiment_dir / "experiment.json"
    if manifest_path.exists():
        existing = _read_json(manifest_path)
        if existing.get("config_hash") != config_hash:
            raise ValueError(
                f"Experiment {name} has a different model or prompt configuration. "
                "Choose a new --experiment name to preserve existing outputs."
            )
    else:
        experiment_dir.mkdir(parents=True, exist_ok=True)
        write_json(manifest_path, {
            "experiment": name,
            "config_hash": config_hash,
            "configuration": config,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        })
    return experiment_dir


def _append_failure(experiment_dir, *, pdf, stage, error, model=None, error_details=None):
    details = error_details if error_details is not None else api_error_details(error)
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pdf": pdf,
        "stage": stage,
        "model": model,
        "error_type": details.get("error_type", type(error).__name__),
        "error": str(error),
        "error_details": details,
    }
    log_path = experiment_dir / "failure_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def _candidate_cache_key(metadata, model_name, experiment_manifest):
    return _canonical_hash({
        "source_pdf_sha256": metadata["pdf_sha256"],
        "prompt_sha256": metadata["prompt_sha256"],
        "model_name": model_name,
        "model_id": CANDIDATE_MODELS[model_name],
        "generation_settings": experiment_manifest["configuration"]["generation_settings"],
        "pipeline_schema_version": PIPELINE_SCHEMA_VERSION,
    })


def _candidate_artifact_path(experiment_dir, source_pdf, model_name, cache_key):
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(source_pdf).stem)
    return experiment_dir / "candidates" / slug / f"{model_name.lower()}_{cache_key[:16]}.json"


def _prepare_input(pdf_path, experiment_dir):
    raw_text, links = extract_pdf_text(pdf_path)
    enhanced_content = prepare_tender_content(raw_text)
    extraction_instructions = build_tender_overview_instructions(links)
    prompt = build_tender_overview_prompt(enhanced_content, links)
    pdf_hash = sha256_file(pdf_path)
    prompt_hash = sha256_text(prompt)
    input_dir = experiment_dir / "inputs" / pdf_path.stem / pdf_hash[:16]
    input_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "extracted_text.txt").write_text(raw_text, encoding="utf-8")
    (input_dir / "shared_prompt.txt").write_text(prompt, encoding="utf-8")
    (input_dir / "extraction_instructions.txt").write_text(extraction_instructions, encoding="utf-8")
    metadata = {
        "source_pdf": pdf_path.name,
        "pdf_sha256": pdf_hash,
        "raw_text_sha256": sha256_text(raw_text),
        "enhanced_content_sha256": sha256_text(enhanced_content),
        "prompt_sha256": prompt_hash,
        "raw_text_characters": len(raw_text),
        "enhanced_content_characters": len(enhanced_content),
        "embedded_links": links,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_relative_path": str(input_dir.relative_to(experiment_dir)),
    }
    write_json(input_dir / "preprocessing_metadata.json", metadata)
    return input_dir, metadata, prompt


def _pdf_paths(batch_dir, limit):
    if limit is not None and limit < 1:
        raise ValueError("--limit must be a positive integer.")
    if not batch_dir.is_dir():
        raise FileNotFoundError(f"PDF folder does not exist: {batch_dir}")
    paths = sorted(
        (path for path in batch_dir.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda path: path.name.casefold(),
    )
    if not paths:
        raise FileNotFoundError(f"No PDF files found in: {batch_dir}")
    return paths[:limit] if limit is not None else paths


def run_generation(batch_dir=PDF_DIR, limit=1, experiment_name=None):
    experiment_dir = resolve_experiment(experiment_name)
    manifest = _read_json(experiment_dir / "experiment.json")
    pdfs = _pdf_paths(Path(batch_dir), limit)
    clients = create_candidate_clients()
    generated = 0
    cached = 0

    try:
        for index, pdf_path in enumerate(pdfs, start=1):
            print(f"[{index}/{len(pdfs)}] Preparing {pdf_path.name}")
            try:
                input_dir, metadata, prompt = _prepare_input(pdf_path, experiment_dir)
            except Exception as exc:
                _append_failure(
                    experiment_dir,
                    pdf=pdf_path.name,
                    stage="pdf_preprocessing",
                    error=exc,
                )
                print("Preprocessing failed:", exc)
                continue

            for model_name, model_id in CANDIDATE_MODELS.items():
                cache_key = _candidate_cache_key(metadata, model_name, manifest)
                output_path = _candidate_artifact_path(
                    experiment_dir, pdf_path.name, model_name, cache_key,
                )
                if output_path.exists():
                    existing = _read_json(output_path)
                    if (
                        existing.get("status") == "completed"
                        and existing.get("cache_key") == cache_key
                        and existing.get("model_id") == model_id
                    ):
                        cached += 1
                        print(f"  {model_name}: reused saved output")
                        continue

                try:
                    result = call_candidate(
                        model_name, clients[model_name], model_id, prompt,
                    )
                    answer = result.pop("answer")
                    artifact = {
                        "status": "completed",
                        "candidate": model_name,
                        "model_id": model_id,
                        "cache_key": cache_key,
                        "source_pdf": pdf_path.name,
                        "pdf_sha256": metadata["pdf_sha256"],
                        "prompt_sha256": metadata["prompt_sha256"],
                        "answer_sha256": sha256_text(answer),
                        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                        "raw_response": answer,
                        "provider_metadata": result,
                    }
                    write_json(output_path, artifact)
                    text_path = output_path.with_suffix(".txt")
                    text_path.write_text(answer, encoding="utf-8")
                    generated += 1
                    print(f"  {model_name}: saved")
                except Exception as exc:
                    failure = _append_failure(
                        experiment_dir,
                        pdf=pdf_path.name,
                        stage="candidate_generation",
                        model=model_name,
                        error=exc,
                    )
                    write_json(input_dir / f"{model_name.lower()}_failure.json", failure)
                    print(f"  {model_name}: failed ({exc})")
    finally:
        for client in clients.values():
            client.close()

    print(f"Generation complete: {generated} generated, {cached} reused.")
    print("Experiment:", experiment_dir)
    return experiment_dir


def _latest_input_directories(experiment_dir):
    metadata_paths = sorted(
        (experiment_dir / "inputs").glob("*/*/preprocessing_metadata.json"),
        key=lambda path: path.as_posix().casefold(),
    )
    latest = {}
    for metadata_path in metadata_paths:
        metadata = _read_json(metadata_path)
        source_pdf = metadata["source_pdf"]
        previous = latest.get(source_pdf)
        if previous is None or metadata["created_at_utc"] > previous[0]:
            latest[source_pdf] = (metadata["created_at_utc"], metadata_path.parent, metadata)
    return [latest[name][1:] for name in sorted(latest, key=str.casefold)]


def _load_saved_candidate_outputs(experiment_dir, metadata, manifest):
    outputs = {}
    hashes = {}
    missing = []
    for model_name in CANDIDATE_MODELS:
        cache_key = _candidate_cache_key(metadata, model_name, manifest)
        path = _candidate_artifact_path(experiment_dir, metadata["source_pdf"], model_name, cache_key)
        if not path.exists():
            missing.append(model_name)
            continue
        artifact = _read_json(path)
        if (
            artifact.get("status") != "completed"
            or artifact.get("cache_key") != cache_key
            or artifact.get("model_id") != CANDIDATE_MODELS[model_name]
        ):
            missing.append(model_name)
            continue
        answer = artifact.get("raw_response")
        if not isinstance(answer, str) or sha256_text(answer) != artifact.get("answer_sha256"):
            missing.append(model_name)
            continue
        outputs[model_name] = artifact
        hashes[model_name] = artifact["answer_sha256"]
    return outputs, hashes, missing


def _evaluation_cache_key(metadata, candidate_hashes):
    return _canonical_hash({
        "source_pdf_sha256": metadata["pdf_sha256"],
        "prompt_sha256": metadata["prompt_sha256"],
        "candidate_answer_sha256": candidate_hashes,
        "candidate_models": CANDIDATE_MODELS,
        "judge_model": NVIDIA_JUDGE_MODEL,
        "judge_base_url": NVIDIA_BASE_URL,
        "judge_max_output_tokens": env("NVIDIA_JUDGE_MAX_OUTPUT_TOKENS", "4096"),
        "judge_source_sha256": sha256_file(Path(__file__).with_name("judge.py")),
    })


def _load_evaluation_cache(experiment_dir, source_pdf, cache_key):
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(source_pdf).stem)
    path = experiment_dir / "evaluations" / slug / f"nemotron_{cache_key[:16]}.json"
    if path.exists():
        artifact = _read_json(path)
        if artifact.get("status") == "completed" and artifact.get("evaluation_cache_key") == cache_key:
            return path, artifact
    return path, None


def _append_failed_evaluation(experiment_dir, input_dir, metadata, missing):
    message = "Missing valid saved candidate outputs: " + ", ".join(missing)
    error = RuntimeError(message)
    failure = _append_failure(
        experiment_dir,
        pdf=metadata["source_pdf"],
        stage="saved_output_evaluation",
        error=error,
    )
    record = {
        "status": "failed",
        "source_pdf": metadata["source_pdf"],
        "pdf_sha256": metadata["pdf_sha256"],
        "input_relative_path": str(input_dir.relative_to(experiment_dir)),
        "missing_candidates": missing,
        "comparison_eligible": False,
        "model_scores": {name: None for name in CANDIDATE_MODELS},
        "failures": [failure],
        "evaluation_cache_key": _canonical_hash({
            "pdf_sha256": metadata["pdf_sha256"],
            "missing_candidates": missing,
        }),
    }
    return record


def _evaluation_record(experiment_dir, input_dir, metadata, candidate_outputs, judge_result, cache_key):
    candidate_results = judge_result["candidates"]
    model_scores = {
        name: candidate_results.get(name, {}).get("weighted_score")
        for name in CANDIDATE_MODELS
    }
    eligible = all(
        isinstance(score, (int, float)) and math.isfinite(score)
        for score in model_scores.values()
    )
    status = "completed" if eligible and judge_result["evaluation_status"] == "completed" else "partial"
    return {
        "status": status,
        "source_pdf": metadata["source_pdf"],
        "pdf_sha256": metadata["pdf_sha256"],
        "prompt_sha256": metadata["prompt_sha256"],
        "input_relative_path": str(input_dir.relative_to(experiment_dir)),
        "evaluation_cache_key": cache_key,
        "judge_model": NVIDIA_JUDGE_MODEL,
        "candidate_artifacts": {
            name: {
                "model_id": artifact["model_id"],
                "cache_key": artifact["cache_key"],
                "answer_sha256": artifact["answer_sha256"],
            }
            for name, artifact in candidate_outputs.items()
        },
        "comparison_eligible": eligible,
        "model_scores": model_scores,
        "candidates": candidate_results,
        "judge_evaluation": judge_result,
    }


def _write_evaluation_record(experiment_dir, record, cache_key):
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(record["source_pdf"]).stem)
    output_dir = experiment_dir / "evaluations" / slug
    output_dir.mkdir(parents=True, exist_ok=True)
    if record["status"] == "completed":
        path = output_dir / f"nemotron_{cache_key[:16]}.json"
    else:
        suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        path = output_dir / f"nemotron_{cache_key[:16]}_attempt_{suffix}.json"
    write_json(path, record)
    return path


def _report_summary(records):
    rows = [
        {
            "source_pdf": record["source_pdf"],
            "status": record["status"],
            "comparison_eligible": record.get("comparison_eligible", False),
            "model_scores": record.get("model_scores", {}),
        }
        for record in records
    ]
    complete = [row for row in rows if row["status"] == "completed" and row["comparison_eligible"]]
    means = {
        model: round(mean(row["model_scores"][model] for row in complete), 2) if complete else None
        for model in CANDIDATE_MODELS
    }
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_models": CANDIDATE_MODELS,
        "judge_model": NVIDIA_JUDGE_MODEL,
        "total_pdfs": len(rows),
        "fully_evaluated_pdfs": len(complete),
        "partial_or_failed_pdfs": len(rows) - len(complete),
        "score_weights": WEIGHTS,
        "model_means_on_complete_tenders": means,
        "tender_results": rows,
        "statistics": run_statistics(rows, min_n=int(env("MIN_TENDERS_FOR_INFERENCE", "7"))),
        "interpretation_warning": (
            "Nemotron scores are model-based evaluations, not verified ground truth. "
            "Gemini is a comparison candidate, not the reference answer."
        ),
    }


def _esc(value):
    return html.escape("" if value is None else str(value))


def _build_html_report(experiment_dir, summary, records):
    score_rows = []
    detail_sections = []
    for record in records:
        model_cells = "".join(
            f"<td>{_esc(record.get('model_scores', {}).get(model))}</td>"
            for model in CANDIDATE_MODELS
        )
        score_rows.append(
            f"<tr><td>{_esc(record['source_pdf'])}</td><td>{_esc(record['status'])}</td>"
            f"{model_cells}</tr>"
        )
        candidate_sections = []
        for model, result in record.get("candidates", {}).items():
            issues = "".join(
                f"<li><b>{_esc(issue.get('field'))}</b> {_esc(issue.get('issue_type'))}: "
                f"{_esc(issue.get('explanation'))}<br><small>{_esc(issue.get('evidence'))}</small></li>"
                for issue in result.get("field_issues", [])
                if isinstance(issue, dict)
            )
            field_rows = "".join(
                f"<tr><td>{_esc(field)}</td>"
                + "".join(f"<td>{_esc((values or {}).get(dim))}</td>" for dim in ("factual_correctness", "completeness", "groundedness"))
                + f"<td>{_esc(result.get('evidence_status', {}).get(field))}</td></tr>"
                for field, values in result.get("field_scores", {}).items()
            )
            candidate_sections.append(
                f"<details><summary>{_esc(model)} — {_esc(result.get('weighted_score'))}/100</summary>"
                f"<p>Correctness: {_esc(result.get('scores', {}).get('factual_correctness'))} | "
                f"Completeness: {_esc(result.get('scores', {}).get('completeness'))} | "
                f"Groundedness: {_esc(result.get('scores', {}).get('groundedness'))} | "
                f"JSON validity: {_esc(result.get('scores', {}).get('json_validity'))}</p>"
                f"<p>{_esc(result.get('summary'))}</p>"
                f"<h4>Unsupported claims</h4><ul>{''.join(f'<li>{_esc(item)}</li>' for item in result.get('unsupported_claims', [])) or '<li>None reported</li>'}</ul>"
                f"<h4>Missing fields</h4><ul>{''.join(f'<li>{_esc(item)}</li>' for item in result.get('missing_fields', [])) or '<li>None reported</li>'}</ul>"
                f"<h4>Field scores</h4><table><thead><tr><th>Field</th><th>Correctness</th><th>Completeness</th><th>Groundedness</th><th>Evidence status</th></tr></thead><tbody>{field_rows}</tbody></table>"
                f"<h4>Evidence issues</h4><ul>{issues or '<li>None reported</li>'}</ul></details>"
            )
        failures = record.get("failures", [])
        if record.get("judge_evaluation"):
            failures = record["judge_evaluation"].get("failures", [])
        failure_list = "".join(
            f"<li>{_esc(item.get('group'))}: {_esc(item.get('error'))}</li>"
            for item in failures
        )
        detail_sections.append(
            f"<section><h2>{_esc(record['source_pdf'])}</h2><p>Status: {_esc(record['status'])} | "
            f"Statistics eligible: {_esc(record.get('comparison_eligible', False))}</p>"
            f"{''.join(candidate_sections)}"
            f"{'<h3>Failed evaluations</h3><ul>' + failure_list + '</ul>' if failure_list else ''}</section>"
        )

    stats = summary["statistics"]
    desc_rows = "".join(
        f"<tr><td>{_esc(model)}</td><td>{_esc(data.get('n'))}</td><td>{_esc(data.get('mean'))}</td>"
        f"<td>{_esc(data.get('sd'))}</td><td>{_esc(data.get('ci95_mean'))}</td></tr>"
        for model, data in stats.get("model_descriptives", {}).items()
    )
    html_text = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Tender benchmark</title>
<style>body{{font:15px Arial,sans-serif;max-width:1300px;margin:2rem auto;padding:0 1rem;color:#172033}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}}td,th{{border:1px solid #ccd5e0;padding:.5rem;text-align:left;vertical-align:top}}
th{{background:#edf2f7}}section{{background:#fff;border:1px solid #dce3ec;border-radius:8px;padding:1rem;margin:1rem 0}}
details{{border-top:1px solid #dce3ec;padding:.8rem 0}}summary{{cursor:pointer;font-weight:bold}}
small{{color:#64748b}}.warning{{background:#fff8e8;padding:1rem}}</style></head><body>
<h1>TenderGyan candidate comparison</h1><p>Experiment: {_esc(experiment_dir.name)}</p>
<p>Judge: {_esc(NVIDIA_JUDGE_MODEL)} | Generated: {_esc(summary['created_at_utc'])}</p>
<p class="warning">{_esc(summary['interpretation_warning'])}</p>
<p>PDFs: {summary['total_pdfs']} | Fully evaluated: {summary['fully_evaluated_pdfs']} | Partial/failed: {summary['partial_or_failed_pdfs']}</p>
<h2>Tender scores</h2><table><thead><tr><th>PDF</th><th>Status</th>
{''.join(f'<th>{_esc(name)}</th>' for name in CANDIDATE_MODELS)}</tr></thead><tbody>{''.join(score_rows)}</tbody></table>
<h2>Statistics</h2><p>{_esc(stats.get('status'))}</p>
<table><thead><tr><th>Candidate</th><th>N</th><th>Mean</th><th>SD</th><th>95% CI</th></tr></thead><tbody>{desc_rows}</tbody></table>
<h2>Failed evaluations and details</h2>{''.join(detail_sections)}
</body></html>"""
    return html_text


def _write_reports(experiment_dir, records):
    reports_dir = experiment_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary = _report_summary(records)
    summary["failure_log_file"] = "failure_log.jsonl"
    write_json(reports_dir / "summary.json", summary)

    with (reports_dir / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["pdf", "status", "eligible_for_statistics", *[f"{name.lower()}_score" for name in CANDIDATE_MODELS]])
        for record in records:
            writer.writerow([
                record["source_pdf"],
                record["status"],
                record.get("comparison_eligible", False),
                *[record.get("model_scores", {}).get(name) for name in CANDIDATE_MODELS],
            ])
    (reports_dir / "comparison.html").write_text(
        _build_html_report(experiment_dir, summary, records),
        encoding="utf-8",
    )
    return summary, reports_dir


def run_evaluation(limit=1, experiment_name=None):
    experiment_dir = resolve_experiment(experiment_name)
    manifest = _read_json(experiment_dir / "experiment.json")
    inputs = _latest_input_directories(experiment_dir)
    if not inputs:
        raise FileNotFoundError("No saved inputs found. Run run_generation.py first.")
    if limit is not None and limit < 1:
        raise ValueError("--limit must be a positive integer.")
    inputs = inputs[:limit] if limit is not None else inputs

    judge_client = None
    records = []
    try:
        for index, (input_dir, metadata) in enumerate(inputs, start=1):
            print(f"[{index}/{len(inputs)}] Evaluating saved outputs for {metadata['source_pdf']}")
            candidate_outputs, candidate_hashes, missing = _load_saved_candidate_outputs(
                experiment_dir, metadata, manifest,
            )
            if missing:
                record = _append_failed_evaluation(experiment_dir, input_dir, metadata, missing)
                _write_evaluation_record(experiment_dir, record, record["evaluation_cache_key"])
                records.append(record)
                print("Evaluation skipped; missing:", ", ".join(missing))
                continue

            cache_key = _evaluation_cache_key(metadata, candidate_hashes)
            cached_path, cached = _load_evaluation_cache(
                experiment_dir, metadata["source_pdf"], cache_key,
            )
            if cached is not None:
                records.append(cached)
                print(f"  Reused evaluation: {cached_path.name}")
                continue

            raw_text = (input_dir / "extracted_text.txt").read_text(encoding="utf-8")
            instructions = (input_dir / "extraction_instructions.txt").read_text(encoding="utf-8")
            if sha256_text(raw_text) != metadata["raw_text_sha256"]:
                failure = _append_failure(
                    experiment_dir,
                    pdf=metadata["source_pdf"],
                    stage="saved_input_validation",
                    error=ValueError("Saved extracted text hash does not match preprocessing metadata."),
                )
                failed_record = {
                    "status": "failed",
                    "source_pdf": metadata["source_pdf"],
                    "pdf_sha256": metadata["pdf_sha256"],
                    "comparison_eligible": False,
                    "model_scores": {name: None for name in CANDIDATE_MODELS},
                    "failures": [failure],
                    "evaluation_cache_key": cache_key,
                }
                _write_evaluation_record(experiment_dir, failed_record, cache_key)
                records.append(failed_record)
                continue

            answers = {
                name: artifact["raw_response"]
                for name, artifact in candidate_outputs.items()
            }
            try:
                if judge_client is None:
                    judge_client = create_nvidia_judge_client()
                judge_result = evaluate_candidates_with_judge(
                    judge_client,
                    NVIDIA_JUDGE_MODEL,
                    raw_text,
                    answers,
                    instructions,
                )
                record = _evaluation_record(
                    experiment_dir, input_dir, metadata, candidate_outputs, judge_result, cache_key,
                )
                _write_evaluation_record(experiment_dir, record, cache_key)
                for failure in judge_result.get("failures", []):
                    _append_failure(
                        experiment_dir,
                        pdf=metadata["source_pdf"],
                        stage="judge_evaluation",
                        model=f"{NVIDIA_JUDGE_MODEL} -> {failure['group']}",
                        error=RuntimeError(failure["error"]),
                        error_details=failure.get("error_details"),
                    )
                records.append(record)
                print("  Status:", record["status"], "Scores:", record["model_scores"])
            except Exception as exc:
                failure = _append_failure(
                    experiment_dir,
                    pdf=metadata["source_pdf"],
                    stage="judge_evaluation",
                    model=NVIDIA_JUDGE_MODEL,
                    error=exc,
                )
                failed_record = {
                    "status": "failed",
                    "source_pdf": metadata["source_pdf"],
                    "pdf_sha256": metadata["pdf_sha256"],
                    "comparison_eligible": False,
                    "model_scores": {name: None for name in CANDIDATE_MODELS},
                    "failures": [failure],
                }
                _write_evaluation_record(experiment_dir, failed_record, cache_key)
                records.append(failed_record)
                print("  Evaluation failed:", exc)
    finally:
        if judge_client is not None:
            judge_client.close()

    summary, reports_dir = _write_reports(experiment_dir, records)
    print("Evaluation complete:", summary["fully_evaluated_pdfs"], "fully evaluated.")
    print("Reports:", reports_dir)
    return records
