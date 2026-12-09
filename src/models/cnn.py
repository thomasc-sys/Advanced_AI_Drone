"""Petit CNN binaire pour classer les spectrogrammes log-mel."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from torch import Tensor, nn


class DroneCNN(nn.Module):
    """Réseau convolutionnel compact sans poids pré-entraînés."""

    def __init__(self, config: Mapping[str, object]) -> None:
        """Construit les blocs convolutionnels à partir de la configuration.

        Paramètres
        ----------
        config : section `cnn` de `configs/default.yaml`, incluant canaux,
            taille du noyau, taille du pooling et dropout.
        """
        super().__init__()
        channels_config = config["block_channels"]
        if not isinstance(channels_config, Sequence) or isinstance(channels_config, str):
            raise ValueError("cnn.block_channels doit être une séquence d'entiers.")
        channels = [int(value) for value in channels_config]
        kernel_size = int(config["kernel_size"])
        pool_size = int(config["pool_size"])
        dropout = float(config["dropout"])
        if (
            not channels
            or any(value <= 0 for value in channels)
            or kernel_size <= 0
            or pool_size <= 0
            or not 0.0 <= dropout < 1.0
        ):
            raise ValueError("La configuration CNN doit définir des blocs valides.")
        if kernel_size % 2 == 0:
            raise ValueError("La taille du noyau doit être impaire pour préserver les bords.")

        blocks: list[nn.Module] = []
        input_channels = 1
        for output_channels in channels:
            blocks.extend(
                [
                    nn.Conv2d(
                        input_channels,
                        output_channels,
                        kernel_size=kernel_size,
                        padding=kernel_size // 2,
                        bias=False,
                    ),
                    nn.BatchNorm2d(output_channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=pool_size),
                ]
            )
            input_channels = output_channels
        self.features = nn.Sequential(*blocks)
        self.min_input_size = pool_size ** len(channels)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(input_channels, 2),
        )

    def forward(self, log_mel: Tensor) -> Tensor:
        """Produit les logits des classes pas-drone et drone.

        Paramètres
        ----------
        log_mel : tenseur de forme `(lot, 64, trames)` ou `(lot, 1, 64, trames)`.

        Retour
        ------
        Logits float32 de forme `(lot, 2)`, sans softmax (CrossEntropyLoss l'intègre).
        """
        if log_mel.ndim == 3:
            log_mel = log_mel.unsqueeze(1)
        if log_mel.ndim != 4 or log_mel.shape[1] != 1:
            raise ValueError("Le CNN attend des log-mel de forme (lot, 1, bandes, trames).")
        if min(log_mel.shape[-2:]) < self.min_input_size:
            raise ValueError("Les dimensions log-mel sont trop petites pour les blocs de pooling.")
        return self.classifier(self.pool(self.features(log_mel)))
