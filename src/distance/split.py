"""Découpage de DDL en train / validation / test PAR SESSION, pour l'estimation de distance.

Pourquoi par session : dans un même vol, le bruit de fond (vent, site, micro) est le même
d'une fenêtre à l'autre. Si un vol avait des fenêtres en train et en test, le CNN pourrait
reconnaître le vol (et sa plage de distances) au lieu d'apprendre la distance elle-même.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS: tuple[str, ...] = ("train", "val", "test")


def summarize_sessions(manifest: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par session : modèle de drone, nombre de fenêtres, distances.

    Paramètres
    ----------
    manifest : manifeste DDL (colonnes `session`, `drone_model`, `distance`).

    Retour
    ------
    Tableau trié par distance médiane croissante.
    """
    summary = manifest.groupby("session").agg(
        drone_model=("drone_model", "first"),
        n_windows=("distance", "size"),
        distance_min_m=("distance", "min"),
        distance_median_m=("distance", "median"),
        distance_max_m=("distance", "max"),
    )
    return summary.sort_values("distance_median_m").reset_index()


def split_sessions(
    manifest: pd.DataFrame, sessions_per_block: int, seed: int, keep_extremes: bool = False
) -> pd.DataFrame:
    """Attribue chaque session à train, val ou test, en couvrant toute la plage de distances.

    Méthode (stratification par distance) : sessions triées par distance médiane, puis
    découpées en paquets de `sessions_per_block` sessions voisines ; dans chaque paquet,
    une session tirée au hasard va en validation, une autre en test, le reste en train.
    Ainsi, val et test contiennent chacun des vols proches ET lointains.

    Itération 2 (`keep_extremes=True`) : la session qui va le plus près du micro et celle
    qui va le plus loin restent TOUJOURS en train. Pourquoi : un réseau de régression
    prédit mal hors de la plage vue à l'entraînement. En v1, le vol à 248 m était tombé en
    validation alors que le train s'arrêtait à 199 m (79 m d'erreur sur ce vol).

    Paramètres
    ----------
    manifest : manifeste DDL.
    sessions_per_block : taille des paquets (6 : 4 train, 1 val, 1 test).
    seed : graine du projet (tirage reproductible).
    keep_extremes : garder en train les deux sessions extrêmes (False = découpage v1).

    Retour
    ------
    Résumé des sessions (voir `summarize_sessions`) avec une colonne `split`.
    """
    if sessions_per_block < 3:
        raise ValueError("Il faut au moins 3 sessions par paquet (train, val, test).")
    sessions = summarize_sessions(manifest)
    rng = np.random.default_rng(seed)
    split = np.full(len(sessions), "train", dtype=object)
    candidates = np.arange(len(sessions))
    if keep_extremes:
        extremes = {
            int(sessions["distance_min_m"].idxmin()),
            int(sessions["distance_max_m"].idxmax()),
        }
        candidates = np.array([i for i in candidates if i not in extremes])
    for start in range(0, len(candidates), sessions_per_block):
        block = candidates[start : start + sessions_per_block]
        if len(block) < 3:
            continue  # dernier paquet incomplet : tout en train
        val_index, test_index = rng.choice(block, size=2, replace=False)
        split[val_index], split[test_index] = "val", "test"
    return sessions.assign(split=split)


def apply_split(manifest: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """Recopie le split de chaque session sur toutes ses fenêtres.

    Le champ `hash_audio` (= session) garantit, avec `validate_cnn_manifest`, qu'aucune
    session n'est à la fois en train et en validation.

    Paramètres
    ----------
    manifest : manifeste DDL (split d'origine « test »).
    sessions : sortie de `split_sessions`.

    Retour
    ------
    Copie du manifeste avec la colonne `split` remplacée.
    """
    mapping = sessions.set_index("session")["split"]
    out = manifest.copy()
    out["split"] = out["session"].map(mapping)
    if out["split"].isna().any():
        raise ValueError("Des fenêtres appartiennent à une session sans split.")
    return out
