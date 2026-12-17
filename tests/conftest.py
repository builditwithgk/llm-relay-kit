import pytest

from llm_relay_kit import catalog


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """No test may touch the user's real home folder or fetch anything from the internet."""
    monkeypatch.setenv(catalog.HOME_ENV, str(tmp_path / "home"))
    monkeypatch.setenv(catalog.NO_UPDATE_ENV, "1")
    for name in ("NVIDIA_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
