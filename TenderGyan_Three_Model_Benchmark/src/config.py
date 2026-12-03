from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def required(name: str) -> str:
    value = env(name)
    if not value or value.startswith("your_"):
        raise RuntimeError(f"Please set {name} in your .env file.")
    return value


CANDIDATE_MODELS = {
    "Gemini": env("GEMINI_MODEL", "gemini-2.5-flash"),
    "DeepSeek": env("DEEPSEEK_MODEL", "deepseek-v4-flash"),
    "Sarvam": env("SARVAM_MODEL", "sarvam-105b"),
}
NVIDIA_JUDGE_MODEL = env("NVIDIA_JUDGE_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
NVIDIA_BASE_URL = env("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
WEIGHTS = {
    "factual_correctness": 0.40,
    "completeness": 0.25,
    "groundedness": 0.25,
    "json_validity": 0.10,
}
