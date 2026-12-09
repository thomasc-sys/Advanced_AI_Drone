"""Lecture des fenêtres préparées selon l'interface provisoire du projet."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


class NpyWindowStore:
    """Accès mémoire-mappé aux tableaux de fenêtres PCM int16."""

    def __init__(self, prepared_root: str | Path, window_samples: int) -> None:
        """Initialise le lecteur des tableaux `.npy`.

        Paramètres
        ----------
        prepared_root : dossier Drive contenant les tableaux audio préparés.
        window_samples : nombre d'échantillons par fenêtre ; 8 000 pour 0,5 s à 16 kHz.
        """
        self.prepared_root = Path(prepared_root)
        self.window_samples = window_samples
        self._arrays: dict[Path, NDArray[np.int16]] = {}

    def read(self, audio_path: str | Path, audio_index: int) -> NDArray[np.float32]:
        """Lit une ligne d'un tableau de fenêtres et la convertit en amplitude [-1, 1].

        Paramètres
        ----------
        audio_path : chemin absolu ou relatif à `prepared_root` du fichier `.npy`.
        audio_index : indice de la fenêtre dans l'axe 0 du tableau.

        Retour
        ------
        Onde mono float32 de forme `(window_samples,)`.

        Lève
        ----
        ValueError si le tableau n'a pas la forme/dtype du contrat ou si l'indice est invalide.
        FileNotFoundError si le tableau audio est absent.
        """
        path = Path(audio_path)
        if not path.is_absolute():
            path = self.prepared_root / path
        path = path.resolve()
        if path not in self._arrays:
            if not path.is_file():
                raise FileNotFoundError(f"Tableau de fenêtres introuvable : {path}")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.ndim != 2 or array.shape[1] != self.window_samples:
                raise ValueError(
                    f"{path} doit avoir la forme (n_fenetres, {self.window_samples}), "
                    f"forme obtenue : {array.shape}."
                )
            if array.dtype != np.int16:
                raise ValueError(
                    f"{path} doit stocker des échantillons int16, dtype obtenu : {array.dtype}."
                )
            self._arrays[path] = array
        array = self._arrays[path]
        if not 0 <= audio_index < array.shape[0]:
            raise ValueError(
                f"Indice audio_index={audio_index} hors limites pour {path} "
                f"(0..{array.shape[0] - 1})."
            )
        return array[audio_index].astype(np.float32) / np.float32(32768.0)

    def read_manifest_row(self, row: Mapping[str, object]) -> NDArray[np.float32]:
        """Lit la fenêtre désignée par une ligne de manifeste.

        Paramètres
        ----------
        row : ligne possédant les champs `audio_path` et `audio_index`.

        Retour
        ------
        Onde mono float32 de forme `(window_samples,)`, prête pour les log-mel.
        """
        if "audio_path" not in row or "audio_index" not in row:
            raise ValueError("La ligne du manifeste doit contenir audio_path et audio_index.")
        return self.read(str(row["audio_path"]), int(row["audio_index"]))
