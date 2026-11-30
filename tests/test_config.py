import pytest

from auto_analyzer.config import ConfigurationError, completion_url, load_settings


@pytest.mark.parametrize("base", ["https://maas.example", "https://maas.example/", "https://maas.example/v1/",
                                   "https://maas.example/v1/chat/completions"])
def test_maas_url_accepts_root_or_v1(base):
    assert completion_url(base) == "https://maas.example/v1/chat/completions"


@pytest.mark.parametrize("base", ["file:///tmp/a", "https://key@example.com", "https://maas.example?key=hidden",
                                   "https://maas.example:invalid", "https://[invalid"])
def test_url_does_not_embed_credentials(base):
    with pytest.raises(ConfigurationError):
        completion_url(base)


def test_dotenv_and_shell_precedence_without_exposing_key(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text('MAAS_BASE_URL=https://maas.example/v1\nMAAS_API_KEY=private-example\n'
                    'AUTORAG_GENERATION_MODELS="generation-a"\n')
    monkeypatch.setenv("ANALYZER_MODEL", "generation-b")
    settings = load_settings(path)
    assert settings.model == "generation-b"
    assert settings.api_key.get_secret_value() == "private-example"
    assert "private-example" not in repr(settings)


def test_default_completion_cap_is_bounded(tmp_path, monkeypatch):
    monkeypatch.delenv("ANALYZER_MAX_TOKENS", raising=False)
    path = tmp_path / ".env"
    path.write_text("MAAS_BASE_URL=https://maas.example\nAUTORAG_GENERATION_MODELS=a\n")
    assert load_settings(path).max_tokens == 1200


def test_default_ragas_completion_cap_is_bounded(tmp_path, monkeypatch):
    monkeypatch.delenv("RAGAS_MAX_TOKENS", raising=False)
    path = tmp_path / ".env"
    path.write_text("MAAS_BASE_URL=https://maas.example\nAUTORAG_GENERATION_MODELS=a\n")
    assert load_settings(path).ragas_max_tokens == 2000


def test_default_ragas_retries_are_bounded(tmp_path, monkeypatch):
    monkeypatch.delenv("RAGAS_RETRIES", raising=False)
    path = tmp_path / ".env"
    path.write_text("MAAS_BASE_URL=https://maas.example\nAUTORAG_GENERATION_MODELS=a\n")
    assert load_settings(path).ragas_retries == 3


def test_multiple_generation_models_require_explicit_selection(tmp_path, monkeypatch):
    monkeypatch.delenv("ANALYZER_MODEL", raising=False)
    path = tmp_path / ".env"
    path.write_text("MAAS_BASE_URL=https://maas.example\nAUTORAG_GENERATION_MODELS=a,b\n")
    with pytest.raises(ConfigurationError, match="ANALYZER_MODEL"):
        load_settings(path)


def test_invalid_limits_are_configuration_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYZER_TIMEOUT_SECONDS", "nan")
    path = tmp_path / ".env"
    path.write_text("MAAS_BASE_URL=https://maas.example\nAUTORAG_GENERATION_MODELS=a\n")
    with pytest.raises(ConfigurationError, match="limits"):
        load_settings(path)


@pytest.mark.parametrize("value,expected", [(None, True), ("true", True), ("false", False)])
def test_stream_setting_defaults_on_for_existing_env_files(tmp_path, monkeypatch, value, expected):
    monkeypatch.delenv("ANALYZER_STREAM", raising=False)
    path = tmp_path / ".env"
    path.write_text("MAAS_BASE_URL=https://maas.example\nAUTORAG_GENERATION_MODELS=a\n"
                    + (f"ANALYZER_STREAM={value}\n" if value is not None else ""))
    assert load_settings(path).stream is expected


def test_invalid_stream_setting_is_configuration_error(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYZER_STREAM", "sometimes")
    path = tmp_path / ".env"
    path.write_text("MAAS_BASE_URL=https://maas.example\nAUTORAG_GENERATION_MODELS=a\n")
    with pytest.raises(ConfigurationError, match="ANALYZER_STREAM"):
        load_settings(path)


@pytest.mark.parametrize("model,override,expected", [
    ("publishers/test/models/qwen3-8b-fp8-dynamic", None, False),
    ("publishers/test/models/qwen3-8b-fp8-dynamic", "true", True),
    ("another-model", None, None),
    ("another-model", "false", False),
])
def test_qwen_reports_disable_thinking_unless_explicitly_enabled(tmp_path, monkeypatch, model, override, expected):
    monkeypatch.delenv("ANALYZER_ENABLE_THINKING", raising=False)
    monkeypatch.delenv("ANALYZER_MODEL", raising=False)
    path = tmp_path / ".env"
    path.write_text(f"MAAS_BASE_URL=https://maas.example\nAUTORAG_GENERATION_MODELS={model}\n"
                    + (f"ANALYZER_ENABLE_THINKING={override}\n" if override is not None else ""))
    assert load_settings(path).enable_thinking is expected
