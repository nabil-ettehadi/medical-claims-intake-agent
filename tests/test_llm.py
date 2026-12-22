"""Where the LLM model's client finds the API key (llm.get_client). No API call: a client is only made."""

import os

import pytest

from intake import llm


@pytest.fixture
def nowhere(tmp_path, monkeypatch):
    """No key anywhere: none in the environment, no .env in the repository or in the current folder. (setenv
    first, so that after the test the environment is put back as it was, whatever get_client set in it.)"""
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    repository, here = tmp_path / "repository", tmp_path / "here"
    repository.mkdir()
    here.mkdir()
    monkeypatch.setattr(llm, "REPO_ROOT", repository)
    monkeypatch.chdir(here)
    return repository, here


def test_without_a_key_it_stops_and_says_where_to_put_one(nowhere):
    with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY is not set"):
        llm.get_client()


def test_the_key_in_the_environment_comes_first(nowhere, monkeypatch):
    repository, here = nowhere
    (repository / ".env").write_text("ANTHROPIC_API_KEY=from-the-repository\n", encoding="utf-8")
    (here / ".env").write_text("ANTHROPIC_API_KEY=from-the-current-folder\n", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-the-environment")
    assert llm.get_client().api_key == "from-the-environment"


def test_a_copy_of_the_repository_uses_its_own_env_file(nowhere):
    repository, here = nowhere
    (repository / ".env").write_text("ANTHROPIC_API_KEY=from-the-repository\n", encoding="utf-8")
    (here / ".env").write_text("ANTHROPIC_API_KEY=from-the-current-folder\n", encoding="utf-8")
    assert llm.get_client().api_key == "from-the-repository"


def test_from_a_env_file_in_the_current_folder_only_the_key_is_taken(nowhere):
    _, here = nowhere
    (here / ".env").write_text("ANTHROPIC_API_KEY=from-the-current-folder\nANTHROPIC_BASE_URL=http://127.0.0.1:9\n",
                               encoding="utf-8")
    client = llm.get_client()
    assert client.api_key == "from-the-current-folder"
    assert "ANTHROPIC_BASE_URL" not in os.environ and "127.0.0.1" not in str(client.base_url)
