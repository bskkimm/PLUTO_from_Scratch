import subprocess
import pytest
from pluto.runtime_identity import checkout_identity


def test_checkout_identity_rejects_uncommitted_changes_and_wrong_revision(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.name", "Test"], check=True
    )
    subprocess.run(
        ["git", "-C", str(tmp_path), "config", "user.email", "test@example.com"],
        check=True,
    )
    f = tmp_path / "source.py"
    f.write_text("value = 1\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "source.py"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "test",
        ],
        check=True,
    )
    sha = subprocess.check_output(
        ["git", "-C", str(tmp_path), "rev-parse", "HEAD"], text=True
    ).strip()
    assert checkout_identity(f, sha)["commit"] == sha
    with pytest.raises(ValueError, match="pinned"):
        checkout_identity(f, "0" * 40)
    f.write_text("value = 2\n")
    with pytest.raises(ValueError, match="clean"):
        checkout_identity(f, sha)


def test_opencv_provider_accepts_standard_or_headless_and_rejects_ambiguous(
    monkeypatch,
):
    import importlib.metadata
    from pluto.runtime_identity import opencv_provider

    installed = {"opencv-python": "4.10"}

    def version(name):
        if name not in installed:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(importlib.metadata, "version", version)
    assert opencv_provider() == {"opencv-python": "4.10"}
    installed.clear()
    installed["opencv-python-headless"] = "4.11"
    assert opencv_provider() == {"opencv-python-headless": "4.11"}
    installed["opencv-python"] = "4.10"
    with pytest.raises(ValueError, match="exactly one"):
        opencv_provider()
