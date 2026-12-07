from pathlib import Path

import pytest
from obstore.store import LocalStore

import prime_rl.utils.ckpt_store as ckpt_store
from prime_rl.utils.ckpt_store import fetch_remote_model_files, is_model_file, remote_model_files_dir

STEP_URL = "s3://bucket/run/checkpoints/step_7"
MODEL_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "modeling_custom.py",
]
CHECKPOINT_FILES = [
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    ".metadata",
    "trainer/.metadata",
    "trainer/__0_0.distcp",
    "trainer/mapping.json",
    "orchestrator/progress.pt",
    "weight/model.safetensors",
]


@pytest.fixture
def remote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "remote"
    for name in MODEL_FILES + CHECKPOINT_FILES:
        path = root / "step_7" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    stores = {"s3://bucket/run/checkpoints": LocalStore(root)}
    monkeypatch.setattr(ckpt_store, "from_url", lambda url: stores[url])
    return root


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("config.json", True),
        ("tokenizer.model", True),
        ("qwen.tiktoken", True),
        ("preprocessor_config.json", True),
        ("chat_template.jinja", True),
        ("model.safetensors", False),
        ("model.safetensors.index.json", False),
        ("__0_0.distcp", False),
        ("optimizer.pt", False),
        (".metadata", False),
    ],
)
def test_only_small_model_files_are_fetched(name: str, expected: bool):
    assert is_model_file(name) is expected


def test_fetches_model_files_of_a_remote_step_without_weights(remote: Path, tmp_path: Path):
    local_dir = fetch_remote_model_files(STEP_URL, cache_dir=tmp_path / "cache")

    assert local_dir == remote_model_files_dir(STEP_URL, tmp_path / "cache")
    assert local_dir.name == "step_7"
    assert sorted(path.name for path in local_dir.iterdir()) == sorted(MODEL_FILES)
    assert (local_dir / "config.json").read_text() == "config.json"
    # Fetching again (another rank or process) rewrites the same files in place
    assert fetch_remote_model_files(STEP_URL, cache_dir=tmp_path / "cache") == local_dir
    assert sorted(path.name for path in local_dir.iterdir()) == sorted(MODEL_FILES)


def test_a_remote_step_without_config_json_is_rejected(remote: Path, tmp_path: Path):
    (remote / "step_7" / "config.json").unlink()

    with pytest.raises(FileNotFoundError, match="has no config.json"):
        fetch_remote_model_files(STEP_URL, cache_dir=tmp_path / "cache")
