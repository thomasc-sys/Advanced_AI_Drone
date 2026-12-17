"""Données DDL (Université de Surrey) : inventaire du zip, recollage des extraits, fenêtres.

Le zip contient des extraits de 100 ms (96 kHz, 8 voies). Pour obtenir les fenêtres de
0,5 s du projet, on recolle 5 extraits CONSÉCUTIFS d'une même session. Le numéro de
séquence (fin du nom de fichier) donne l'ordre.

Ce que l'inventaire du vrai zip a montré (9/12/2026), et que ce module gère :
- 62 103 fichiers .wav répartis en 36 sessions, tous avec drone (aucun XXXX) ;
- 58 137 extraits « normaux » (100 ms exactement) ;
- 3 945 fichiers vides (en-tête seul) et 21 fichiers de longueur anormale (14 longs,
  jusqu'à 5 min, et 7 courts),
  concentrés dans 10 sessions : un défaut d'enregistrement. On ne sait pas à quels
  numéros de séquence correspond l'audio des fichiers longs, donc on les écarte ;
- 11 noms illisibles (altitude « 0-0 ») : métadonnées gardées, altitude mise à vide.

On ne recolle que des extraits normaux dont les numéros se suivent : une fenêtre ne
chevauche jamais un trou, un fichier vide ou un fichier anormal.
"""

from __future__ import annotations

import io
import logging
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
from numpy.typing import NDArray

from src.data.preprocess import resample, rms_dbfs, select_channel, to_int16
from src.utils import get_logger

log: logging.Logger = get_logger(__name__)

# Statuts possibles d'un fichier du zip.
STATUS_NORMAL = "normal"  # exactement un extrait de snippet_s
STATUS_EMPTY = "vide"  # en-tête WAV sans audio
STATUS_LONG = "long"  # plus long qu'un extrait (défaut d'enregistrement)
STATUS_SHORT = "court"  # plus court qu'un extrait mais non vide
STATUS_BAD_NAME = "nom_invalide"  # nom qui ne suit pas le format documenté

# Champs numériques du nom de fichier (les autres restent du texte).
NUMERIC_FIELDS: tuple[str, ...] = (
    "azimuth_deg",
    "distance_m",
    "altitude_m",
    "temperature_dk",
    "sequence_id",
)
# Champs indispensables : sans eux, on ne peut ni ordonner ni étiqueter l'extrait.
REQUIRED_FIELDS: tuple[str, ...] = ("label", "distance_m", "session_id", "sequence_id")


# ---------------------------------------------------------------------------
# 1. Noms de fichiers
# ---------------------------------------------------------------------------
def parse_ddl_filename(name: str, fields: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    """Découpe un nom de fichier DDL en métadonnées.

    Paramètres
    ----------
    name : nom de fichier seul, par exemple
        `20210331180849PRO41931490312878R310321-T012-006211.wav`.
    fields : positions [début, fin) de chaque champ (section `datasets.ddl.filename_fields`).

    Retour
    ------
    Dictionnaire {champ: valeur}. Les champs numériques valent NaN s'ils sont illisibles
    (par exemple l'altitude « 0-0 » de 11 fichiers) ; la clé `name_ok` indique si tous
    les champs indispensables ont pu être lus.
    """
    stem = name.rsplit("/", 1)[-1].removesuffix(".wav")
    parsed: dict[str, Any] = {}
    for field, (start, end) in fields.items():
        text = stem[start:end]
        if field in NUMERIC_FIELDS:
            parsed[field] = float(text) if text.isdigit() else np.nan
        else:
            parsed[field] = text
    parsed["temperature_k"] = parsed.pop("temperature_dk", np.nan) / 10.0
    parsed["name_ok"] = len(stem) >= max(end for _, end in fields.values()) and all(
        parsed[field] == parsed[field] and parsed[field] != "" for field in REQUIRED_FIELDS
    )  # x == x est faux pour NaN
    return parsed


# ---------------------------------------------------------------------------
# 2. Inventaire du zip (sans lire l'audio)
# ---------------------------------------------------------------------------
def expected_snippet_bytes(ddl_cfg: Mapping[str, Any]) -> int:
    """Nombre d'octets audio d'un extrait normal (hors en-tête WAV).

    Exemple DDL : 96 000 Hz × 0,1 s × 8 voies × 4 octets = 307 200 octets.
    """
    samples = round(float(ddl_cfg["native_sample_rate_hz"]) * float(ddl_cfg["snippet_s"]))
    return samples * int(ddl_cfg["n_channels"]) * int(ddl_cfg["bytes_per_sample"])


def _classify_sizes(file_bytes: pd.Series, snippet_bytes: int) -> pd.Series:
    """Attribue un statut (normal, vide, long, court) à partir de la taille des fichiers.

    Pourquoi déduire l'en-tête de la taille la plus fréquente : la taille de l'en-tête WAV
    dépend du logiciel d'enregistrement ; la taille la plus fréquente correspond aux
    extraits normaux, donc en-tête = taille la plus fréquente - octets audio attendus.

    Paramètres
    ----------
    file_bytes : taille de chaque fichier (octets).
    snippet_bytes : octets audio d'un extrait normal.

    Retour
    ------
    Série de statuts, même index que `file_bytes`.
    """
    header_bytes = int(file_bytes.mode().iloc[0]) - snippet_bytes
    if header_bytes < 0:
        raise ValueError(
            "La taille la plus fréquente est plus petite qu'un extrait : vérifiez "
            "snippet_s, n_channels et bytes_per_sample dans la configuration."
        )
    audio_bytes = file_bytes - header_bytes
    status = pd.Series(STATUS_NORMAL, index=file_bytes.index)
    status[audio_bytes <= 0] = STATUS_EMPTY
    status[(audio_bytes > 0) & (audio_bytes < snippet_bytes)] = STATUS_SHORT
    status[audio_bytes > snippet_bytes] = STATUS_LONG
    return status


def list_ddl_snippets(zip_path: str | Path, ddl_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Dresse l'inventaire des fichiers .wav du zip DDL, sans décompresser l'audio.

    Paramètres
    ----------
    zip_path : chemin du zip `MLSP_2022_Real_Data.zip`.
    ddl_cfg : section `datasets.ddl` de la configuration.

    Retour
    ------
    Une ligne par fichier .wav, triée par session puis numéro de séquence, avec :
    `member` (chemin dans le zip), `session` (dossier, ex. `310321-T012`), `file_bytes`,
    `status`, `drone_model`, `label` (1 drone / 0 pas de drone), les champs du nom
    (distance_m, azimuth_deg, altitude_m, temperature_k, sequence_id...).
    """
    with zipfile.ZipFile(zip_path) as archive:
        infos = [info for info in archive.infolist() if info.filename.endswith(".wav")]
    if not infos:
        raise ValueError(f"Aucun fichier .wav dans {zip_path}.")
    rows = []
    for info in infos:
        parsed = parse_ddl_filename(info.filename, ddl_cfg["filename_fields"])
        parts = info.filename.split("/")
        parsed["member"] = info.filename
        parsed["session"] = parts[-2] if len(parts) >= 2 else ""
        parsed["file_bytes"] = info.file_size
        rows.append(parsed)
    table = pd.DataFrame(rows)
    table["status"] = _classify_sizes(table["file_bytes"], expected_snippet_bytes(ddl_cfg))
    table.loc[~table["name_ok"], "status"] = STATUS_BAD_NAME
    known = set(ddl_cfg["drone_labels"]) | {ddl_cfg["no_drone_label"]}
    unknown = set(table.loc[table["name_ok"], "label"]) - known
    if unknown:
        raise ValueError(f"Classes inconnues dans les noms DDL : {sorted(unknown)}")
    table = table.rename(columns={"label": "drone_model"})
    table["label"] = (table["drone_model"] != ddl_cfg["no_drone_label"]).astype(int)
    table = table.sort_values(["session", "sequence_id"], kind="stable").reset_index(drop=True)
    log.info(
        "Inventaire DDL : %d fichiers .wav, %d sessions ; statuts %s",
        len(table),
        table["session"].nunique(),
        table["status"].value_counts().to_dict(),
    )
    return table


# ---------------------------------------------------------------------------
# 3. Plan des fenêtres : quels extraits recoller ensemble
# ---------------------------------------------------------------------------
def snippets_per_window(audio_cfg: Mapping[str, Any], ddl_cfg: Mapping[str, Any]) -> int:
    """Nombre d'extraits recollés par fenêtre (0,5 s / 0,1 s = 5).

    Lève ValueError si la fenêtre n'est pas un multiple entier de la durée d'un extrait,
    ou si le pas entre fenêtres diffère de la fenêtre (le recollage suppose des fenêtres
    sans recouvrement).
    """
    ratio = float(audio_cfg["window_s"]) / float(ddl_cfg["snippet_s"])
    if abs(ratio - round(ratio)) > 1e-9 or round(ratio) < 1:
        raise ValueError("window_s doit être un multiple entier de snippet_s.")
    if float(audio_cfg["hop_s"]) != float(audio_cfg["window_s"]):
        raise ValueError("Le recollage DDL suppose hop_s == window_s (pas de recouvrement).")
    return round(ratio)


def _consecutive_runs(sequence_ids: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    """Découpe une liste triée de numéros en blocs de numéros qui se suivent.

    Exemple : [3, 4, 5, 9, 10] -> [[3, 4, 5], [9, 10]] (positions dans le tableau).
    """
    breaks = np.flatnonzero(np.diff(sequence_ids) != 1) + 1
    return np.split(np.arange(len(sequence_ids)), breaks)


def plan_windows(snippets: pd.DataFrame, n_per_window: int) -> pd.DataFrame:
    """Groupe les extraits normaux consécutifs en fenêtres de `n_per_window` extraits.

    Règle : dans chaque session, on prend les extraits de statut « normal », triés par
    numéro de séquence ; on coupe en blocs de numéros qui se suivent ; chaque bloc est
    découpé en fenêtres de `n_per_window` extraits ; le reste (< n_per_window) est écarté.

    Paramètres
    ----------
    snippets : inventaire renvoyé par `list_ddl_snippets`.
    n_per_window : nombre d'extraits par fenêtre (5 pour 0,5 s).

    Retour
    ------
    Une ligne par fenêtre : `session`, `members` (chemins dans le zip séparés par « | »),
    `seq_start`, `seq_end`, `distance_m` (moyenne des extraits), `distance_min_m`,
    `distance_max_m`, `azimuth_deg` et `altitude_m` (extrait central), `drone_model`,
    `label`, `flight_id`, `session_id`, `timestamp` (premier extrait), `temperature_k`.
    """
    normal = snippets[snippets["status"] == STATUS_NORMAL]
    windows = []
    for session, group in normal.groupby("session", sort=True):
        group = group.sort_values("sequence_id")
        sequence_ids = group["sequence_id"].to_numpy(dtype=np.int64)
        for run in _consecutive_runs(sequence_ids):
            for start in range(0, len(run) - n_per_window + 1, n_per_window):
                block = group.iloc[run[start : start + n_per_window]]
                center = block.iloc[n_per_window // 2]
                windows.append(
                    {
                        "session": session,
                        "members": "|".join(block["member"]),
                        "seq_start": int(block["sequence_id"].iloc[0]),
                        "seq_end": int(block["sequence_id"].iloc[-1]),
                        "distance_m": float(block["distance_m"].mean()),
                        "distance_min_m": float(block["distance_m"].min()),
                        "distance_max_m": float(block["distance_m"].max()),
                        "azimuth_deg": center["azimuth_deg"],
                        "altitude_m": center["altitude_m"],
                        "drone_model": center["drone_model"],
                        "label": int(center["label"]),
                        "flight_id": center["flight_id"],
                        "session_id": center["session_id"],
                        "timestamp": block["timestamp"].iloc[0],
                        "temperature_k": center["temperature_k"],
                    }
                )
    plan = pd.DataFrame(windows)
    log.info("Plan DDL : %d fenêtres de %d extraits", len(plan), n_per_window)
    return plan


def continuity_report(snippets: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    """Résume, session par session, ce qui est gardé et pourquoi le reste est écarté.

    Paramètres
    ----------
    snippets : inventaire renvoyé par `list_ddl_snippets`.
    plan : fenêtres renvoyées par `plan_windows`.

    Retour
    ------
    Une ligne par session : modèle de drone, nombre de fichiers par statut, nombre de
    trous dans les numéros de séquence, distances min/max, nombre de fenêtres gardées et
    part de l'audio normal conservée dans des fenêtres (`kept_fraction`).
    """
    counts = snippets.pivot_table(
        index="session", columns="status", values="member", aggfunc="count", fill_value=0
    )
    for status in (STATUS_NORMAL, STATUS_EMPTY, STATUS_LONG, STATUS_SHORT, STATUS_BAD_NAME):
        if status not in counts:
            counts[status] = 0
    grouped = snippets.groupby("session")
    report = pd.DataFrame(
        {
            "drone_model": grouped["drone_model"].agg(lambda x: "/".join(sorted(set(x)))),
            "n_files": grouped.size(),
            "sequence_gaps": grouped["sequence_id"].agg(
                lambda x: int((np.diff(np.sort(x.dropna().to_numpy())) > 1).sum())
            ),
            "distance_min_m": grouped["distance_m"].min(),
            "distance_max_m": grouped["distance_m"].max(),
        }
    ).join(counts[[STATUS_NORMAL, STATUS_EMPTY, STATUS_LONG, STATUS_SHORT, STATUS_BAD_NAME]])
    windows = plan.groupby("session").size() if len(plan) else pd.Series(dtype=int)
    report["windows"] = windows.reindex(report.index, fill_value=0)
    n_per_window = (
        len(plan["members"].iloc[0].split("|")) if len(plan) else 1
    )  # extraits par fenêtre
    report["kept_fraction"] = (
        report["windows"] * n_per_window / report[STATUS_NORMAL].replace(0, np.nan)
    ).round(3)
    return report.reset_index()


# ---------------------------------------------------------------------------
# 4. Lecture de l'audio et construction des fenêtres
# ---------------------------------------------------------------------------
def read_snippet(archive: zipfile.ZipFile, member: str, ddl_cfg: Mapping[str, Any]) -> NDArray:
    """Lit un extrait du zip et vérifie son format.

    Paramètres
    ----------
    archive : zip DDL ouvert.
    member : chemin du fichier dans le zip.
    ddl_cfg : section `datasets.ddl` (fréquence, nombre de voies, durée attendus).

    Retour
    ------
    Tableau float32 de forme `(n_echantillons, n_voies)`, amplitude dans [-1, 1]
    (9 600 × 8 pour un extrait DDL).

    Lève
    ----
    ValueError si la fréquence, le nombre de voies ou la durée diffèrent de la config :
    on préfère s'arrêter que préparer des fenêtres fausses en silence.
    """
    audio, rate = sf.read(io.BytesIO(archive.read(member)), dtype="float32", always_2d=True)
    expected_rate = int(ddl_cfg["native_sample_rate_hz"])
    expected_samples = round(expected_rate * float(ddl_cfg["snippet_s"]))
    if rate != expected_rate or audio.shape != (expected_samples, int(ddl_cfg["n_channels"])):
        raise ValueError(
            f"{member} : {rate} Hz, forme {audio.shape} ; attendu {expected_rate} Hz, "
            f"forme ({expected_samples}, {ddl_cfg['n_channels']})."
        )
    return audio


def boundary_jump_ratio(pieces: Sequence[NDArray[np.float32]]) -> float:
    """Mesure si les raccords entre extraits recollés créent une discontinuité.

    Idée : si deux extraits se suivent vraiment dans le temps, le passage du dernier
    échantillon de l'un au premier de l'autre ressemble à n'importe quel autre pas entre
    deux échantillons. On compare donc le plus grand saut aux raccords au plus grand saut
    à l'intérieur des extraits. Un rapport ≤ 1 est normal ; un rapport élevé signale un
    « clic » audible, donc des extraits qui ne se suivent pas.

    Paramètres
    ----------
    pieces : extraits mono (avant rééchantillonnage), dans l'ordre du recollage.

    Retour
    ------
    Rapport sans unité (0 si un seul extrait).
    """
    if len(pieces) < 2:
        return 0.0
    inner = max(float(np.abs(np.diff(piece)).max()) for piece in pieces)
    joins = max(float(abs(b[0] - a[-1])) for a, b in zip(pieces[:-1], pieces[1:], strict=True))
    return joins / inner if inner > 0 else float("inf")


def build_session_windows(
    archive: zipfile.ZipFile,
    session_plan: pd.DataFrame,
    ddl_cfg: Mapping[str, Any],
    sample_rate_hz: int,
) -> tuple[NDArray[np.int16], pd.DataFrame]:
    """Construit les fenêtres 16 kHz mono int16 d'une session.

    Étapes pour chaque fenêtre : lire les 5 extraits, garder une voie, recoller,
    mesurer les raccords, rééchantillonner 96 kHz → 16 kHz, convertir en int16.

    Paramètres
    ----------
    archive : zip DDL ouvert.
    session_plan : lignes de `plan_windows` pour une seule session.
    ddl_cfg : section `datasets.ddl`.
    sample_rate_hz : fréquence cible (16 000 Hz).

    Retour
    ------
    - tableau int16 de forme `(n_fenetres, window_samples)`, soit `(n, 8000)` ;
    - copie de `session_plan` avec `audio_index`, `rms_dbfs` et `boundary_jump_ratio`.
    """
    native_rate = int(ddl_cfg["native_sample_rate_hz"])
    windows: list[NDArray[np.int16]] = []
    levels: list[float] = []
    jumps: list[float] = []
    for members in session_plan["members"]:
        pieces = [
            select_channel(read_snippet(archive, member, ddl_cfg), ddl_cfg["channel"])
            for member in members.split("|")
        ]
        jumps.append(boundary_jump_ratio(pieces))
        window = resample(np.concatenate(pieces), native_rate, sample_rate_hz)
        levels.append(rms_dbfs(window))
        windows.append(to_int16(window))
    table = session_plan.copy()
    table["audio_index"] = np.arange(len(table))
    table["rms_dbfs"] = levels
    table["boundary_jump_ratio"] = jumps
    return np.stack(windows), table


# ---------------------------------------------------------------------------
# 5. Préparation complète (reprenable session par session) et manifeste
# ---------------------------------------------------------------------------
def _session_is_done(npy_path: Path, csv_path: Path, n_windows: int) -> bool:
    """Indique si une session a déjà été préparée entièrement (reprise après coupure)."""
    if not (npy_path.is_file() and csv_path.is_file()):
        return False
    return np.load(npy_path, mmap_mode="r").shape[0] == n_windows


def prepare_ddl_windows(
    zip_path: str | Path,
    plan: pd.DataFrame,
    prepared_root: str | Path,
    config: Mapping[str, Any],
) -> pd.DataFrame:
    """Écrit un tableau `.npy` par session dans `prepared/ddl/` et renvoie le manifeste.

    Pourquoi un fichier par session : si Colab se déconnecte, les sessions déjà écrites
    sur le Drive sont gardées et la cellule reprend à la suivante.

    Paramètres
    ----------
    zip_path : zip DDL sur le disque Colab.
    plan : fenêtres renvoyées par `plan_windows`.
    prepared_root : dossier `prepared` du Drive partagé.
    config : configuration complète du projet.

    Retour
    ------
    Manifeste (voir `make_manifest`), une ligne par fenêtre.
    """
    ddl_cfg = config["datasets"]["ddl"]
    sample_rate_hz = int(config["audio"]["sample_rate_hz"])
    out_dir = Path(prepared_root) / ddl_cfg["prepared_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    with zipfile.ZipFile(zip_path) as archive:
        sessions = sorted(plan["session"].unique())
        for number, session in enumerate(sessions, start=1):
            session_plan = plan[plan["session"] == session].reset_index(drop=True)
            npy_path, csv_path = out_dir / f"{session}.npy", out_dir / f"{session}.csv"
            if _session_is_done(npy_path, csv_path, len(session_plan)):
                log.info("[%d/%d] %s déjà prête, ignorée", number, len(sessions), session)
                parts.append(pd.read_csv(csv_path, dtype={"flight_id": str, "timestamp": str}))
                continue
            audio, table = build_session_windows(archive, session_plan, ddl_cfg, sample_rate_hz)
            # Écriture via un fichier temporaire : une coupure ne laisse pas de .npy tronqué.
            tmp_path = out_dir / f"{session}.tmp.npy"
            np.save(tmp_path, audio)
            tmp_path.replace(npy_path)
            table["audio_path"] = f"{ddl_cfg['prepared_subdir']}/{session}.npy"
            table.to_csv(csv_path, index=False)
            parts.append(table)
            log.info("[%d/%d] %s : %d fenêtres", number, len(sessions), session, len(table))
    return make_manifest(pd.concat(parts, ignore_index=True))


def make_manifest(windows: pd.DataFrame) -> pd.DataFrame:
    """Met les fenêtres au format de manifeste commun (celui du CNN de Louis).

    Colonnes obligatoires du contrat : `window_id`, `audio_path`, `audio_index`, `label`,
    `split`, `hash_audio` ; plus `source` et `distance` utilisées par l'évaluation.

    Choix importants :
    - `split` = « test » : DDL ne sert jamais à l'entraînement ni au réglage des seuils ;
    - `hash_audio` = identifiant de SESSION (`ddl_310321-T012`) : toutes les fenêtres d'un
      même vol partagent ce groupe. Si on réentraîne un jour sur une partie de DDL
      (option B), le découpage par groupe garantit qu'une session n'est jamais à la fois
      en entraînement et en test.

    Paramètres
    ----------
    windows : sortie concaténée de `build_session_windows` (avec `audio_path`).

    Retour
    ------
    Manifeste, une ligne par fenêtre, colonnes de métadonnées en plus à droite.
    """
    manifest = pd.DataFrame(
        {
            "window_id": "ddl_"
            + windows["session"].astype(str)
            + "_"
            + windows["seq_start"].astype(int).map("{:06d}".format),
            "audio_path": windows["audio_path"],
            "audio_index": windows["audio_index"].astype(int),
            "label": windows["label"].astype(int),
            "split": "test",
            "hash_audio": "ddl_" + windows["session"].astype(str),
            "source": "DDL",
            "distance": windows["distance_m"],
        }
    )
    extra = [
        "drone_model",
        "session",
        "flight_id",
        "session_id",
        "seq_start",
        "seq_end",
        "timestamp",
        "distance_min_m",
        "distance_max_m",
        "azimuth_deg",
        "altitude_m",
        "temperature_k",
        "rms_dbfs",
        "boundary_jump_ratio",
    ]
    return pd.concat([manifest, windows[extra].reset_index(drop=True)], axis=1)
