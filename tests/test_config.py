"""Tests du chargement de la configuration et de la résolution des chemins."""

import importlib
import pkgutil
from pathlib import Path

import pytest

import src
from src import config as cfg_module
from src.config import check_drive_root, ensure_dirs, load_config, resolve_paths

REQUIRED_SECTIONS = {
    "seed",
    "paths",
    "audio",
    "datasets",
    "splits",
    "baseline",
    "logmel",
    "cnn",
    "training",
    "augment",
    "evaluation",
}


def test_config_has_all_sections():
    config = load_config()
    assert REQUIRED_SECTIONS <= set(config)


def test_window_is_coherent():
    """La fenêtre commune doit être plus longue que le seuil d'écartement des clips."""
    audio = load_config()["audio"]
    assert 0 < audio["min_clip_s"] <= audio["window_s"]
    assert audio["window_s"] * audio["sample_rate_hz"] == pytest.approx(8000)


def test_ddl_filename_fields_cover_real_name():
    """Les champs du nom DDL ne se chevauchent pas et couvrent un vrai nom (54 caractères).

    Seuls écarts permis : les deux tirets qui séparent vol, session et séquence
    (constaté sur le vrai zip, ex. `...R310321-T012-006211.wav`).
    """
    fields = load_config()["datasets"]["ddl"]["filename_fields"]
    spans = sorted(fields.values())
    assert spans[0][0] == 0
    for (_, end), (start, _) in zip(spans, spans[1:], strict=False):
        assert start - end in (0, 1)
    assert spans[-1][1] == len("20210331180849PRO41931490312878R310321-T012-006211")


def test_local_paths_stay_inside_repo(monkeypatch):
    monkeypatch.setattr(cfg_module, "is_colab", lambda: False)
    paths = resolve_paths(load_config())
    assert paths.raw.is_relative_to(cfg_module.REPO_ROOT)
    assert paths.manifests.parent == paths.drive


def test_colab_paths_use_drive_override(monkeypatch):
    monkeypatch.setattr(cfg_module, "is_colab", lambda: True)
    paths = resolve_paths(load_config(), drive_root="/tmp/autre-drive")
    assert paths.drive == Path("/tmp/autre-drive")
    assert paths.raw == Path("/content/raw")


def test_ensure_dirs_creates_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg_module, "is_colab", lambda: False)
    paths = resolve_paths(load_config(), drive_root=tmp_path / "drive")
    paths = type(paths)(**{**paths.__dict__, "raw": tmp_path / "raw"})
    ensure_dirs(paths, create_drive_root=True)
    assert paths.results.is_dir() and paths.raw.is_dir()


def test_missing_drive_root_is_not_created(tmp_path, monkeypatch):
    """Sans raccourci Drive, on doit échouer au lieu de créer un dossier vide homonyme."""
    monkeypatch.setattr(cfg_module, "is_colab", lambda: True)
    paths = resolve_paths(load_config(), drive_root=tmp_path / "absent")
    with pytest.raises(FileNotFoundError):
        check_drive_root(paths)
    with pytest.raises(FileNotFoundError):
        ensure_dirs(paths)
    assert not paths.drive.exists()


def test_all_modules_import():
    """Chaque module de src/ s'importe sans erreur."""
    for module in pkgutil.walk_packages(src.__path__, prefix="src."):
        importlib.import_module(module.name)
