# Étape 1 (partie DDL) — Préparer le jeu de test avec les distances

Notebook : `notebooks/01_donnees_ddl.ipynb`. Code : `src/data/ddl.py`, `src/data/preprocess.py`,
`src/data/download.py`. Tests : `tests/test_ddl.py`.

## Le jeu de données en une phrase

DDL (Université de Surrey, Zenodo 6459183, licence CC BY 4.0) contient des enregistrements
réels de deux drones, un DJI Mini 2 et un DJI Phantom 4 Pro, captés par un réseau de 8 micros
en cube. Chaque extrait dure 100 ms, et son nom de fichier indique la distance du drone au
micro, mesurée par GPS. C'est ce qui permet de tracer le **rappel en fonction de la distance**.

## Intuition

Le zip est un grand classeur de bouts de son de 100 ms, rangés par vol. Chaque bout a une
étiquette : modèle de drone, distance, numéro d'ordre dans le vol. Nos méthodes travaillent
sur 0,5 s : on reprend donc les bouts dans l'ordre et on les recolle **par 5**, comme des
images successives d'un film. On ne recolle que des bouts qui se suivent vraiment. S'il
manque une image, on ne fabrique pas une scène avec un saut au milieu.

## Flux des données

```text
MLSP_2022_Real_Data.zip (12,6 Go, disque Colab /content/raw, jamais sur le Drive)
  -> inventaire : nom + taille de chaque fichier, sans décompresser
       -> statut : normal / vide / long / court / nom_invalide
  -> plan : dans chaque session, extraits « normal » triés par numéro de séquence,
            blocs de numéros consécutifs, découpés par 5 (le reste est écarté)
  -> pour chaque fenêtre : lire 5 × (9 600 échantillons × 8 voies, 96 kHz)
       -> garder la voie 0 -> recoller (48 000 échantillons)
       -> contrôle des raccords
       -> rééchantillonnage 96 kHz -> 16 kHz (8 000 échantillons) -> int16
  -> Drive partagé :
       prepared/ddl/<session>.npy   forme (n_fenetres, 8000), int16
       manifests/ddl_test_windows.csv    une ligne par fenêtre (format du CNN de Louis)
       manifests/ddl_rapport_continuite.csv   bilan par session
       manifests/ddl_inventaire_extraits.csv  tous les fichiers du zip et leur statut
```

## Ce que l'on a vérifié sur le vrai zip (et qui contredisait le cahier des charges)

L'inventaire a été fait sur la liste du zip (lue à distance, sans le télécharger) le
9/12/2026. Le notebook le refait sur le zip téléchargé.

| Hypothèse du cahier des charges | Réalité constatée | Conséquence |
|---|---|---|
| Horodatage sur 13 caractères (0-12) | 14 caractères (AAAAMMJJhhmmss) : tous les champs sont décalés d'un cran | positions corrigées dans `configs/default.yaml` |
| 12 sessions, dont 2 de bruit seul | 36 sessions, **toutes avec drone** (aucun `XXXX`) | DDL ne mesure pas les fausses alarmes (voir Limites) |
| 58 158 extraits | 62 103 fichiers : 58 137 normaux, 3 945 vides, 14 trop longs, 7 trop courts | vides et anormaux écartés |
| Mini 2 jusqu'à 175 m | Mini 2 jusqu'à 150 m, Phantom 4 Pro jusqu'à 249 m | tranches de distance inégales selon le modèle |
| Séquences continues | 1 seul trou de numérotation (session 290321-T004) ; aucun saut d'horodatage de plus d'une seconde entre extraits consécutifs | recollage fiable sur les extraits normaux |

Les fichiers vides et les fichiers anormaux viennent d'un défaut d'enregistrement dans 10
sessions. On y voit un fichier de plusieurs minutes, puis, plus loin, des centaines de
fichiers vides. La durée totale de la session reste correcte, mais on ne sait pas à quels
numéros de séquence correspond l'audio du long fichier. Un mauvais recalage attribuerait
une fausse distance aux fenêtres, donc on écarte ces fichiers. Les sessions concernées
perdent leurs distances extrêmes : par exemple, la session 310321-T012 passe de 148–212 m
à 148–149 m.

Résultat attendu : **environ 11 610 fenêtres** (Mini 2 : 6 887 ; Phantom 4 Pro : 4 723).

## Choix faits et alternatives écartées

- **Voie 0 plutôt que la moyenne des 8 voies.** Les micros sont espacés : un même son leur
  arrive avec de petits décalages. Faire la moyenne revient à combiner des signaux décalés,
  ce qui atténue certaines fréquences selon la direction du drone. Une seule voie
  correspond aussi mieux au capteur bas coût visé, un seul micro. Alternative : la moyenne
  (`channel: mean`), qui améliorerait un peu le rapport signal/bruit.
- **Recoller seulement des extraits « normaux » consécutifs.** C'est plus strict que
  « tout recoller », mais aucune fenêtre ne contient de trou ou d'audio mal daté. On perd
  très peu : plus de 96 % des extraits normaux sont utilisés dans chaque session.
- **Distance d'une fenêtre = moyenne des 5 extraits.** En 0,5 s, le drone bouge peu : au
  plus 3 m d'écart dans une fenêtre.
- **Contrôle des raccords.** Pour chaque fenêtre, on compare le plus grand saut d'amplitude
  entre deux extraits au plus grand saut à l'intérieur des extraits. Un rapport proche de 1
  signifie des raccords invisibles. Au-dessus de 3, la fenêtre est signalée, mais pas
  supprimée, pour ne pas toucher au test après coup.
- **Rééchantillonnage polyphase (96 → 16 kHz).** Le rapport est entier (6). Le filtre
  anti-repliement supprime tout ce qui dépasse 8 kHz avant de garder un échantillon sur 6.
  Sans ce filtre, les hautes fréquences se replieraient dans la bande utile.
- **int16.** Ce format prend deux fois moins de place que le float32, et c'est celui
  qu'attend le lecteur du CNN. Le notebook vérifie que le niveau des drones lointains reste
  loin du pas de quantification, environ -96 dBFS.
- **Un fichier `.npy` par session.** Si Colab coupe, les sessions déjà écrites sont gardées
  et la préparation reprend à la suivante.
- **Pas de téléchargement partiel avec `remotezip`.** Les extraits normaux font l'essentiel
  du zip, et lire 58 000 fichiers par requêtes HTTP séparées serait bien plus lent. On
  télécharge tout sur le disque Colab, qui est éphémère et gratuit, et rien n'est mis sur le
  Drive.

## Format du manifeste (contrat du CNN de Louis)

| Colonne | Valeur pour DDL |
|---|---|
| `window_id` | `ddl_<session>_<numéro du 1er extrait>`, ex. `ddl_310321-T012_006212` |
| `audio_path`, `audio_index` | `ddl/<session>.npy` et la ligne dans ce tableau |
| `label` | 1 (drone) partout |
| `split` | `test` partout |
| `hash_audio` | `ddl_<session>` : **une session entière = un groupe** |
| `source` | `DDL` |
| `distance` | distance moyenne en mètres |
| en plus | `drone_model`, `session`, `azimuth_deg`, `altitude_m`, `temperature_k`, `rms_dbfs`, `boundary_jump_ratio`... |

Pourquoi le groupe est la session : si on réentraîne un jour un CNN sur une partie de DDL
(option B), le découpage par groupe garantit qu'un même vol n'est jamais à la fois en
entraînement et en test. Des fenêtres voisines d'un même vol se ressemblent presque comme
des copies, et les séparer créerait une fuite de données.

## Pièges évités

- Faire confiance à la documentation des noms de fichiers : avec les positions documentées,
  on aurait lu la distance dans l'azimut.
- Découper des fenêtres au hasard dans un vol puis les répartir entre entraînement et test,
  ce qui crée une fuite (voir plus haut).
- Laisser des fichiers vides ou anormaux entrer dans une fenêtre, ce qui donne du silence ou
  un saut dans l'audio, et une distance fausse.
- Remplir le Drive : le zip reste sur `/content`. Seules les fenêtres préparées vont sur le
  Drive, environ 190 Mo.

## Limites à écrire dans le rapport

- **Aucun enregistrement sans drone dans ce zip.** Sur DDL, on mesure le rappel, c'est-à-dire
  la part des drones détectés, en fonction de la distance. On ne mesure ni la précision ni les
  fausses alarmes. Pour la F1 et le taux de fausses alarmes sur le test, il faut des négatifs
  d'une autre source, par exemple IDMT-TRAFFIC.
- Deux modèles de drones seulement, deux journées (29 et 31 mars 2021), un seul réseau de
  micros.
- Les distances extrêmes du Phantom 4 Pro (au-delà de 200 m) reposent sur peu de sessions.

## Questions probables du jury

- **Pourquoi ne pas entraîner sur DDL ?** C'est notre seul jeu avec des distances mesurées.
  S'il servait à l'entraînement, la courbe rappel/distance mesurerait la mémorisation de ces
  vols, pas la généralisation à un nouveau site.
- **Comment savez-vous que le recollage ne crée pas d'artefact ?** On ne recolle que des
  numéros consécutifs, dont les horodatages se suivent, et on mesure chaque raccord
  (`boundary_jump_ratio`). Le notebook affiche la part des fenêtres suspectes.
- **Pourquoi 0,5 s ?** C'est la fenêtre commune aux deux méthodes. Beaucoup de clips DADS,
  qui servent à l'entraînement, durent moins d'une seconde.
- **Pourquoi écarter les fichiers longs au lieu de les découper ?** On ne peut pas dater leur
  contenu de façon fiable. Une fenêtre avec une fausse distance fausserait justement la
  courbe que l'on veut mesurer.
- **Un drone à 0 m ?** Il s'agit des décollages et atterrissages près du réseau de micros
  (session 310321-T035 : 0 à 5 m).
