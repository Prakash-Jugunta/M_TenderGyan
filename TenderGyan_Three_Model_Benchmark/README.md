# TenderGyan Three-Model Benchmark

A standalone benchmark that generates Tender Overview candidates from the same PDF for **Gemini, DeepSeek, and Sarvam**, then evaluates the saved outputs with one independent **NVIDIA Nemotron** judge. Candidate generation and evaluation are separate stages so outputs can be reviewed, reused, and evaluated without regenerating them. The original TenderGyan application is not modified.

The starter `data/pdfs/` folder contains the nine PDFs from the prototype archive. Add or replace PDFs there to run your own dataset.

## Setup (Windows PowerShell)

Use Python 3.11 or newer:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set your API keys and, if needed, model IDs in `.env`. Required keys:

- `GEMINI_API_KEY`
- `DEEPSEEK_API_KEY`
- `SARVAM_API_KEY`
- `NVIDIA_API_KEY`

The defaults are in `.env.example`. `GEMINI_MODEL` defaults to `gemini-2.5-flash`; the configured model ID is intentionally not changed automatically based on diagnostics.

## Check Gemini access

These optional checks use the Google GenAI SDK installed by `requirements.txt`. They load `.env` without printing the key. First list models available to the configured key:

```powershell
python -c "from dotenv import load_dotenv; import os; from google import genai; load_dotenv(); client=genai.Client(api_key=os.environ['GEMINI_API_KEY']); print('\n'.join(model.name for model in client.models.list()))"
```

Then test minimal generation using the currently configured Gemini model:

```powershell
python -c "from dotenv import load_dotenv; import os; from google import genai; load_dotenv(); client=genai.Client(api_key=os.environ['GEMINI_API_KEY']); response=client.models.generate_content(model=os.getenv('GEMINI_MODEL', 'gemini-2.5-flash'), contents='Reply with OK.'); print(response.text)"
```

In the recorded diagnostic, listing models worked, but generation with `gemini-2.5-flash` returned a 404 indicating it was unavailable to new users and recommending `gemini-3.8-flash`. Verify current access with your own key; if you choose another model, set `GEMINI_MODEL` in `.env`.

## Two-stage workflow

Start with one PDF (the default) to verify provider access, costs, and output quality before scaling up:

```powershell
python run_generation.py
python run_evaluation.py
```

Generate candidates for a different folder or a larger batch:

```powershell
python run_generation.py --batch "D:\TenderDataset" --limit 3
```

Evaluate the saved outputs from the same experiment. Both commands default to the model/prompt fingerprint experiment name. To choose an explicit experiment name, use it for **both** commands:

```powershell
python run_generation.py --experiment pilot-01
python run_evaluation.py --experiment pilot-01
```

For convenience, `run_benchmark.py` runs generation followed by evaluation:

```powershell
python run_benchmark.py --batch "D:\TenderDataset" --limit 1
```

The runner does not silently substitute one candidate provider for another. Provider, preprocessing, missing-output, and judge failures are recorded. Evaluation reads and validates saved candidate artifacts; it does not call candidate APIs. Successful candidate outputs and completed judge evaluations are reused when their input, prompt, models, and relevant settings match. A failed or partial evaluation is not cached as completed, so it can be retried.

Gemini retries transient connection errors, timeouts, and HTTP 408/429/5xx responses up to three total attempts, with exponential backoff starting at two seconds. Set `GEMINI_MAX_ATTEMPTS` and `GEMINI_RETRY_DELAY_SECONDS` in `.env` to adjust this; permanent client errors such as HTTP 400 are not retried. After a temporary failure is recorded, rerunning the same generation command retries the missing candidate output while reusing successful cached candidates.

## Processing and scoring

For each PDF, the pipeline extracts the original text and embedded links with PyMuPDF, creates a shared Tender Overview prompt, and sends that same prompt to all three candidate models. It preserves the full extracted source text for evaluation; it does not truncate the PDF text to fit judge requests. The judge evaluates smaller field groups separately using relevant source evidence and the corresponding candidate fields.

Nemotron evaluates factual correctness, completeness, and groundedness per field. Python calculates JSON validity from the complete candidate output, then combines field-level results into a weighted tender-level score:

| Dimension | Weight |
|---|---:|
| Factual correctness | 40% |
| Completeness | 25% |
| Groundedness | 25% |
| JSON validity | 10% |

Fields marked as lacking sufficient PDF evidence are excluded from the relevant field averages, rather than treated as candidate errors. A completed tender-level score requires all field groups to evaluate successfully. Partial and failed evaluations are reported separately and excluded from complete-tender statistics.

The tender/PDF is the unit of analysis. Descriptive statistics and paired model comparisons use only tenders with completed scores for all three candidates. The default inferential reporting threshold is seven complete tenders; this is a minimum reporting gate, not a power calculation. Judge-based scores are estimates, not ground truth, so manually verify a sample of fields against their PDFs.

## Results and caching

Results are stored under `results/<experiment>/`:

- `experiment.json` — experiment configuration fingerprint.
- `inputs/<pdf>/<hash>/` — extracted full text, shared prompt, extraction instructions, and preprocessing metadata.
- `candidates/<pdf>/` — raw candidate responses and provider metadata, keyed by input/configuration hashes.
- `evaluations/<pdf>/` — detailed field-level scores, explanations, evidence status, and evaluation failures.
- `failure_log.jsonl` — timestamped preprocessing, candidate-generation, and judge errors with available structured API details.
- `reports/summary.json` — tender results, complete-tender statistics, and score weights.
- `reports/comparison.csv` — one row per tender with status and candidate scores.
- `reports/comparison.html` — candidate comparison, field-level judge explanations, evidence issues, and failed evaluations.

If you explicitly name an experiment and then change the candidate model or prompt configuration, the pipeline refuses to mix new outputs with the existing experiment. Choose a new experiment name to keep both runs.

## Limitations and security

- Live candidate and NVIDIA judge requests have not been validated end-to-end here. Confirm API access, configured model availability, and provider limits with your keys.
- Gemini generation returned the access error described above in the recorded diagnostic; this may vary by account and can be checked with the commands above.
- Scanned PDFs without selectable text fail preprocessing; OCR is not included.
- Never share `.env`, API keys, or credentials. The prototype archive's populated `.env` was not copied into this project; `.env.example` contains placeholders only.
