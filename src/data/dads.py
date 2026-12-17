"""Chargement et préparation du jeu DADS pour l'entraînement et la validation."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol

import librosa
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.config import ProjectPaths

log: logging.Logger = logging.getLogger(__name__)
DADS_MANIFEST_COLUMNS: tuple[str, ...] = (
    "window_id",
    "audio_path",
    "audio_index",
    "label",
    "split",
    "hash_audio",
)


class AudioSamples(Protocol):
    """Attributs utiles renvoyés par `AudioDecoder.get_all_samples()`."""

    data: object
    sample_rate: int


class AudioDecoderLike(Protocol):
    """Interface minimale du décodeur audio Hugging Face."""

    def get_all_samples(self) -> AudioSamples:
        """Décode un extrait et renvoie ses échantillons et sa fréquence."""


def load_dads_dataset(
    dataset_name: str, cache_dir: str | Path
) -> Mapping[str, Iterable[Mapping[str, Any]]]:
    """Télécharge ou recharge DADS depuis le cache local de la session Colab.

    Paramètres
    ----------
    dataset_name : identifiant Hugging Face du jeu de données.
    cache_dir : répertoire local (par exemple `/content/raw/huggingface`).

    Retour
    ------
    DatasetDict contenant les exemples du jeu de données.
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_path)
    os.environ["HF_HUB_CACHE"] = str(cache_path / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(cache_path / "datasets")

    from datasets import load_dataset

    dataset = load_dataset(dataset_name, cache_dir=str(cache_path / "datasets"))
    if set(dataset.keys()) != {"train"}:
        raise ValueError(
            "DADS doit contenir uniquement le split `train` utilisé pour "
            f"train/validation ; splits trouvés : {sorted(dataset.keys())}."
        )
    train_split = dataset["train"]
    if not {"audio", "label"}.issubset(train_split.features):
        raise ValueError("Le split DADS doit contenir les colonnes `audio` et `label`.")
    return dataset


def decode_audio(audio_decoder: AudioDecoderLike) -> tuple[NDArray[np.float32], int]:
    """Décode un AudioDecoder et réduit ses voies en une onde mono float32.

    Paramètres
    ----------
    audio_decoder : objet AudioDecoder Hugging Face avec `get_all_samples()`.

    Retour
    ------
    Couple `(onde_mono, frequence_hz)` ; l'onde a la forme `(n_echantillons,)`.
    """
    samples = audio_decoder.get_all_samples()
    data = samples.data
    if hasattr(data, "detach"):
        data = data.detach().cpu()
    if hasattr(data, "numpy"):
        data = data.numpy()
    waveform = np.asarray(data, dtype=np.float32)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=0, dtype=np.float32)
    elif waveform.ndim != 1:
        raise ValueError(
            "L'audio décodé doit être mono ou de forme "
            f"(n_voies, n_echantillons), forme reçue : {waveform.shape}."
        )
    sample_rate_hz = int(samples.sample_rate)
    if sample_rate_hz <= 0 or waveform.size == 0:
        raise ValueError("L'audio décodé doit avoir des échantillons et une fréquence valide.")
    if not np.isfinite(waveform).all():
        raise ValueError("L'audio décodé contient des valeurs non finies.")
    return np.ascontiguousarray(waveform), sample_rate_hz


def hash_audio(waveform: NDArray[np.float32], sample_rate_hz: int) -> str:
    """Calcule l'identifiant SHA-256 de l'onde mono avant rééchantillonnage.

    Paramètres
    ----------
    waveform : onde mono float32 décodée, de forme `(n_echantillons,)`.
    sample_rate_hz : fréquence d'échantillonnage d'origine, en Hz.

    Retour
    ------
    Empreinte SHA-256 complète utilisée pour grouper les doublons exacts.
    """
    canonical = np.ascontiguousarray(waveform, dtype="<f4")
    digest = hashlib.sha256()
    digest.update(sample_rate_hz.to_bytes(4, byteorder="little", signed=False))
    digest.update(canonical.tobytes())
    return digest.hexdigest()


def make_dads_windows(
    waveform: NDArray[np.float32],
    input_rate_hz: int,
    config: Mapping[str, Any],
    rng: np.random.Generator,
) -> NDArray[np.int16]:
    """Rééchantillonne, complète si nécessaire, puis découpe une onde en fenêtres PCM.

    Paramètres
    ----------
    waveform : onde mono float32 décodée, de forme `(n_echantillons,)`.
    input_rate_hz : fréquence d'échantillonnage de l'onde, en Hz.
    config : configuration complète du projet, notamment `audio`.
    rng : générateur NumPy initialisé avec la graine du projet.

    Retour
    ------
    Fenêtres PCM int16 de forme `(n_fenetres, window_samples)` ; clips trop courts
    renvoient un tableau vide à deux dimensions.
    """
    audio_config = config["audio"]
    sample_rate_hz = int(audio_config["sample_rate_hz"])
    window_samples = int(round(sample_rate_hz * float(audio_config["window_s"])))
    hop_samples = int(round(sample_rate_hz * float(audio_config["hop_s"])))
    min_clip_samples = int(round(sample_rate_hz * float(audio_config["min_clip_s"])))
    if min(window_samples, hop_samples, min_clip_samples, input_rate_hz) <= 0:
        raise ValueError("Les fréquences et durées audio doivent être strictement positives.")

    if input_rate_hz != sample_rate_hz:
        waveform = librosa.resample(
            waveform, orig_sr=input_rate_hz, target_sr=sample_rate_hz
        ).astype(np.float32, copy=False)
    if waveform.size < min_clip_samples:
        return np.empty((0, window_samples), dtype=np.int16)

    if waveform.size < window_samples:
        noise_rms = 10.0 ** (float(audio_config["pad_noise_dbfs"]) / 20.0)
        padding = rng.normal(loc=0.0, scale=noise_rms, size=window_samples - waveform.size).astype(
            np.float32
        )
        waveform = np.concatenate((waveform, padding))

    n_windows = 1 + (waveform.size - window_samples) // hop_samples
    window_view = np.lib.stride_tricks.sliding_window_view(waveform, window_samples)
    selected = window_view[::hop_samples][:n_windows]
    pcm = np.rint(np.clip(selected, -1.0, 1.0) * 32767.0)
    return np.ascontiguousarray(pcm.astype(np.int16))


def _validate_manifest_and_array(
    manifest_path: Path, array_path: Path, window_samples: int
) -> pd.DataFrame:
    """Vérifie le schéma, l'indexation et l'absence de fuite d'un manifeste existant."""
    manifest = pd.read_csv(manifest_path)
    if tuple(manifest.columns) != DADS_MANIFEST_COLUMNS:
        raise ValueError(f"Colonnes de manifeste inattendues : {manifest.columns.tolist()}.")
    if manifest.empty or manifest["hash_audio"].isna().any():
        raise ValueError("Le manifeste DADS doit contenir des fenêtres et des hash_audio.")
    if (
        manifest["hash_audio"].astype(str).str.strip().eq("").any()
        or not manifest["audio_path"].eq("dads/dads.npy").all()
        or not manifest["label"].isin((0, 1)).all()
        or not manifest["split"].isin(("train", "val")).all()
    ):
        raise ValueError("Le manifeste DADS contient des chemins, labels ou splits invalides.")
    if manifest["window_id"].duplicated().any():
        raise ValueError("Les window_id du manifeste DADS doivent être uniques.")
    if (manifest.groupby("hash_audio")["split"].nunique() > 1).any():
        raise ValueError("Fuite de données : un hash_audio apparaît dans train et val.")
    indices = pd.to_numeric(manifest["audio_index"], errors="coerce")
    if indices.isna().any() or not np.array_equal(
        indices.to_numpy(), np.arange(len(manifest), dtype=np.int64)
    ):
        raise ValueError("audio_index doit correspondre aux lignes consécutives du tableau NPY.")

    array = np.load(array_path, mmap_mode="r", allow_pickle=False)
    if array.ndim != 2 or array.shape != (len(manifest), window_samples) or array.dtype != np.int16:
        raise ValueError(
            "Le tableau DADS doit avoir la forme "
            f"({len(manifest)}, {window_samples}) et le type int16 ; "
            f"forme/type reçus : {array.shape}/{array.dtype}."
        )
    return manifest


def build_dads_manifest(
    config: Mapping[str, Any],
    paths: ProjectPaths,
    dataset: Mapping[str, Iterable[Mapping[str, Any]]] | None = None,
) -> pd.DataFrame:
    """Prépare DADS en fenêtres PCM et écrit son manifeste train/validation.

    Les audio bruts restent dans le cache local Hugging Face. Les fenêtres sont
    écrites progressivement dans un fichier temporaire local, puis transférées
    dans un unique tableau NPY sur le Drive afin de limiter l'usage de la RAM.

    Paramètres
    ----------
    config : configuration complète du projet.
    paths : chemins du projet renvoyés par `resolve_paths`.
    dataset : DatasetDict déjà chargé, facultatif pour les tests et le notebook.

    Retour
    ------
    Manifeste avec les colonnes `DADS_MANIFEST_COLUMNS`, une ligne par fenêtre.
    """
    audio_config = config["audio"]
    dataset_config = config["datasets"]["dads"]
    sample_rate_hz = int(audio_config["sample_rate_hz"])
    window_samples = int(round(sample_rate_hz * float(audio_config["window_s"])))
    val_fraction = float(config["splits"]["val_fraction"])
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("splits.val_fraction doit être compris strictement entre 0 et 1.")

    manifest_path = paths.manifests / "dads_windows.csv"
    array_path = paths.prepared / "dads" / "dads.npy"
    manifest_exists = manifest_path.is_file()
    array_exists = array_path.is_file()
    if manifest_exists and array_exists:
        log.info("Artefacts DADS déjà présents : réutilisation depuis %s", paths.drive)
        return _validate_manifest_and_array(manifest_path, array_path, window_samples)
    if manifest_exists or array_exists:
        raise FileExistsError(
            "Artefacts DADS incomplets : le manifeste et le tableau doivent être "
            "présents ensemble. Vérifiez le Drive avant de relancer la préparation."
        )

    paths.raw.mkdir(parents=True, exist_ok=True)
    paths.manifests.mkdir(parents=True, exist_ok=True)
    array_path.parent.mkdir(parents=True, exist_ok=True)
    if dataset is None:
        dataset = load_dads_dataset(str(dataset_config["hf_repo"]), paths.raw / "huggingface")
    if set(dataset.keys()) != {"train"}:
        raise ValueError("La préparation DADS attend uniquement le split Hugging Face `train`.")

    train_split = dataset["train"]
    total_examples = len(train_split) if hasattr(train_split, "__len__") else None
    rng = np.random.default_rng(int(config["seed"]))
    audio_relative_path = (Path("dads") / "dads.npy").as_posix()
    rows: list[tuple[str, str, int, int, str | None, str]] = []
    window_index = 0
    dropped_clips = 0
    raw_temp = tempfile.NamedTemporaryFile(
        prefix="dads_windows_", suffix=".int16.tmp", dir=paths.raw, delete=False
    )
    raw_temp_path = Path(raw_temp.name)
    raw_temp.close()

    npy_temp_path: Path | None = None
    manifest_temp_path: Path | None = None
    try:
        with raw_temp_path.open("wb") as raw_file:
            for example_index, example in enumerate(train_split):
                waveform, input_rate_hz = decode_audio(example["audio"])
                recording_hash = hash_audio(waveform, input_rate_hz)
                label = int(example["label"])
                if label not in (0, 1):
                    raise ValueError(f"Label DADS invalide à la ligne {example_index} : {label}.")
                windows = make_dads_windows(waveform, input_rate_hz, config, rng)
                if windows.shape[0] == 0:
                    dropped_clips += 1
                else:
                    windows.tofile(raw_file)
                    for local_index in range(windows.shape[0]):
                        rows.append(
                            (
                                f"dads_{example_index:06d}_{local_index:03d}",
                                audio_relative_path,
                                window_index,
                                label,
                                None,
                                recording_hash,
                            )
                        )
                        window_index += 1
                if (example_index + 1) % 5000 == 0:
                    total_text = str(total_examples) if total_examples is not None else "?"
                    log.info(
                        "DADS : %d/%s exemples, %d fenêtres, %d clips écartés",
                        example_index + 1,
                        total_text,
                        window_index,
                        dropped_clips,
                    )

        if not rows:
            raise ValueError("Aucune fenêtre DADS n'a été produite.")
        manifest = pd.DataFrame.from_records(rows, columns=DADS_MANIFEST_COLUMNS)
        groups = manifest["hash_audio"].drop_duplicates().to_numpy(dtype=object)
        if groups.size < 2:
            raise ValueError("Au moins deux groupes audio sont nécessaires pour train/validation.")
        np.random.default_rng(int(config["seed"])).shuffle(groups)
        n_val_groups = min(max(1, int(round(groups.size * val_fraction))), groups.size - 1)
        val_groups = set(groups[:n_val_groups])
        manifest["split"] = np.where(manifest["hash_audio"].isin(val_groups), "val", "train")

        npy_temp = tempfile.NamedTemporaryFile(
            prefix="dads_", suffix=".npy.tmp", dir=array_path.parent, delete=False
        )
        npy_temp_path = Path(npy_temp.name)
        npy_temp.close()
        source = np.memmap(
            raw_temp_path, mode="r", dtype=np.int16, shape=(window_index, window_samples)
        )
        try:
            target = np.lib.format.open_memmap(
                npy_temp_path,
                mode="w+",
                dtype=np.int16,
                shape=(window_index, window_samples),
            )
            try:
                target[:] = source[:]
                target.flush()
            finally:
                del target
        finally:
            del source

        manifest_temp = tempfile.NamedTemporaryFile(
            prefix="dads_", suffix=".csv.tmp", dir=manifest_path.parent, delete=False
        )
        manifest_temp_path = Path(manifest_temp.name)
        manifest_temp.close()
        manifest.to_csv(manifest_temp_path, index=False)
        os.replace(npy_temp_path, array_path)
        npy_temp_path = None
        os.replace(manifest_temp_path, manifest_path)
        manifest_temp_path = None
    finally:
        raw_temp_path.unlink(missing_ok=True)
        if npy_temp_path is not None:
            npy_temp_path.unlink(missing_ok=True)
        if manifest_temp_path is not None:
            manifest_temp_path.unlink(missing_ok=True)

    log.info(
        "DADS prêt : %d fenêtres, %d clips écartés ; tableau=%s, manifeste=%s",
        window_index,
        dropped_clips,
        array_path,
        manifest_path,
    )
    return _validate_manifest_and_array(manifest_path, array_path, window_samples)
