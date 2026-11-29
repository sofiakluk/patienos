"""Runtime settings, read from environment variables or a `.env` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- LLM (provider-agnostic; see patienos.llm) ---
    llm_provider: str = "anthropic"
    llm_model: str = "claude-sonnet-5-5"
    # Voice needs a fast first token: low effort and no up-front thinking.
    llm_effort: str | None = "low"
    llm_thinking: str | None = "between_tools"  # Sonnet 5.5's "thinking off"
    llm_max_tokens: int = 1024
    anthropic_api_key: str | None = None
    # LLM_PROVIDER=claude-cli: dev stopgap that runs the logged-in `claude` CLI
    # (claude.ai plan) instead of calling the API with a key.
    claude_cli_path: str = "claude"
    # LLM_PROVIDER=openai: any OpenAI-compatible Chat Completions API.
    # shortcut: defaults to Claude's OpenAI-compatible endpoint for development;
    # set LLM_BASE_URL to the real provider (or empty for api.openai.com) later.
    llm_base_url: str | None = "https://api.anthropic.com/v1/"
    llm_api_key: str | None = None
    # Feelings (patienos.feelings): small fast model that appraises each doctor turn.
    # Empty = same model as the patient. FEELINGS=false turns the whole layer off.
    feelings: bool = True
    appraisal_model: str | None = None
    # Doctor's tone of voice via Pipecat Voice Reader (local model, needs the
    # pipecat-ai[expressivity] extra; skipped when missing). Loudness/pace always run.
    voice_tone: bool = True
    # Fact map: a second LLM call after each reply names the facts the patient revealed.
    facts_tracking: bool = True
    facts_model: str | None = None  # empty = LLM_MODEL; a small model (e.g. claude-haiku-5-5) is enough

    # --- Speech ---
    deepgram_api_key: str | None = None
    deepgram_model: str = "nova-3"
    cartesia_api_key: str | None = None
    cartesia_voice_id: str = "86e30c1d-714b-4074-a1f2-1cb6b552fb49"  # male and "other" patients (Carson)
    cartesia_female_voice_id: str = "db408a93-859c-4a0a-b6a2-220c074cc90d"  # female patients (Hana)

    # --- Content ---
    cases_dir: Path = PROJECT_ROOT / "data" / "cases"
    personalities_dir: Path = PROJECT_ROOT / "data" / "personalities"
    # Tests a doctor can order (patienos.investigations) and their images, served at /media.
    investigations_file: Path = PROJECT_ROOT / "data" / "investigations.json"
    media_dir: Path = PROJECT_ROOT / "data" / "media"
    default_case: str = "sarah_celiac_unclear"
    default_personality: str = "chatty"
    conversations_db: Path = PROJECT_ROOT / "var" / "conversations.db"  # SQLite, created on use

    # --- Post-call debrief (see patienos.debrief): built from the live fact checks ---
    debrief_enabled: bool = True
    debriefs_dir: Path = PROJECT_ROOT / "debriefs"
    # Grades the suspected diagnosis typed after the call (patienos.diagnosis).
    diagnosis_model: str | None = None  # empty = LLM_MODEL
    # OSCE examiner (patienos.examiner): marks the consultation skills from the transcript.
    # Starts at hang-up, so it works while the student types the diagnosis.
    osce_exam: bool = True
    osce_model: str | None = None  # empty = LLM_MODEL (Sonnet: thorough and steady)
    osce_effort: str = "low"
    osce_timeout_s: float = 60.0  # then the mark sheet estimates those items instead

    # --- Tracing (Langfuse via OpenTelemetry) ---
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    tracing_console: bool = False  # also print spans to stdout

    # --- Safeguarding (zero-latency parallel classifier) ---
    safeguard_enabled: bool = True
    safeguard_model: str = "claude-haiku-5-5"
    safeguard_timeout_s: float = 4.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
