# Projet : détection acoustique passive de drones — baseline signal vs CNN

## Contexte
Projet de groupe (3 étudiants) pour le cours Advanced AI du master X-HEC. Durée : 2 semaines,
peu de temps disponible. Rendu : un rapport écrit. L'usage d'outils d'IA est autorisé.
Problème : les détecteurs RF ne voient pas les drones filaires (fibre optique) ni les drones
autonomes guidés par IA. On étudie un capteur acoustique passif (qui n'émet rien, peu coûteux,
facile à déployer). Question de recherche : qu'apporte un réseau de neurones par rapport à un
traitement du signal explicable ?

## Ce que je veux
Un pipeline Python reproductible qui compare deux détecteurs binaires (drone / pas drone)
sur des fenêtres audio courtes, évalués sur exactement les mêmes données de test :
1. Baseline explicable : détection des raies harmoniques des hélices avec seuil adaptatif au bruit.
2. CNN entraîné sur spectrogrammes log-mel.
3. (Si le temps le permet) Une configuration hybride : score harmonique en entrée du CNN, ou fusion des scores.

## Environnement
- J'exécute sur Google Colab depuis VS Code (extension Colab) : le noyau tourne sur un serveur
  Colab distant, pas sur ma machine. Tu ne peux donc pas lancer toi-même le code sur Colab.
  - Écris la logique dans src/*.py (importés par les notebooks) et l'exécution dans des notebooks
    numérotés : notebooks/01_donnees.ipynb, 02_baseline.ipynb, 03_cnn.ipynb, 04_evaluation.ipynb.
  - Avant de me donner un notebook, teste localement ce que tu peux (imports, fonctions sur
    signaux synthétiques : sinusoïdes harmoniques + bruit) pour que je n'aie qu'à exécuter.
  - Chaque notebook commence par une cellule d'installation (pip) et de montage de Google Drive.
- Les fichiers du serveur Colab sont effacés à chaque déconnexion, et mon Drive a peu d'espace libre :
  - télécharger les données brutes sur le disque du serveur Colab (/content) à chaque session ;
  - ne sauvegarder sur Drive que les données préparées (fenêtres 16 kHz mono en .npy/.parquet,
    quelques centaines de Mo), les manifestes CSV, les modèles et les résultats ;
  - chaque étape doit pouvoir reprendre depuis Drive sans tout refaire.
- Travail à 3 : un dossier Drive partagé (chemin configurable en haut de chaque notebook)
  contient les données préparées et les fichiers de scores ; chacun exécute son notebook
  dans sa propre session Colab.
- GPU Colab disponible (T4 en général) : l'entraînement du CNN doit rester < 20 min.
- Python, librairies : numpy, scipy, librosa, soundfile, torch, torchaudio, scikit-learn, pandas,
  matplotlib, datasets (Hugging Face), remotezip.
- Code commenté en français. Graine aléatoire fixée, toutes les configurations dans configs/.

## Données (toutes publiques, à télécharger par script)

### A. DADS — entraînement/validation
- Hugging Face : geronimobasso/drone-audio-detection-samples (licence MIT, ~6,8 Go, Parquet).
- 16 kHz, mono, 16 bits. Labels : 0 = pas de drone (16 729 fichiers, ~34 h),
  1 = drone (163 591 fichiers, ~27 h, durée moyenne 0,6 s).
- Agrège notamment DroneAudioDataset (Al-Emadi), DREGON, SPCup19, AUDROK, UrbanSound8K,
  ESC-50, TUT 2017, DNC.
- ATTENTION : les sources sont mélangées et ne sont pas identifiées par fichier. Vérifie s'il existe
  un champ source ; sinon, découpe train/val en dédupliquant au mieux (hash audio) et signale la limite.

### B. ESC-50 — négatifs difficiles pour l'entraînement
- github.com/karolpiczak/ESC-50, 2 000 clips de 5 s, 44,1 kHz, ~600 Mo, CC BY-NC.
- Classes utiles : helicopter, chainsaw, engine, train, airplane, hand_saw, vacuum_cleaner, washing_machine.
- ESC-50 est déjà en partie dans DADS : évite les doublons (hash).

### C. DDL (Université de Surrey) — TEST uniquement, distances annotées
- Zenodo record 6459183, CC BY 4.0. Télécharger uniquement MLSP_2022_Real_Data.zip (12,6 Go).
  URL : https://zenodo.org/records/6459183/files/MLSP_2022_Real_Data.zip?download=1
  (Option : extraire un sous-ensemble via requêtes HTTP Range, par exemple avec remotezip, si l'espace manque.)
- 96 kHz, 8 voies (réseau de micros en cube), extraits de 100 ms sans recouvrement, 58 158 extraits.
- Drones : DJI Mini 2 (MINI) et DJI Phantom 4 Pro (PRO4) ; pas de drone = XXXX.
- Distances de 20 à 275 m (Mini 2 jusqu'à 175 m). 12 sessions, dont 2 de bruit ambiant seul (10 min chacune).
  Deux sites : rural calme (Port Talbot) et périurbain bruité (Guildford).
- Format documenté des noms de fichiers (positions de caractères, À VÉRIFIER sur les vrais fichiers avant usage) :
  0-12 horodatage UTC | 13-16 classe (MINI/PRO4/XXXX) | 17-19 azimut (°) | 20-22 distance (m) |
  23-25 altitude (m) | 26-29 température (0,1 K) | 30 type R/S | 31-36 id vol | 37-42 id session | 43-48 id séquence.
- Garder une seule voie (la voie 0, ou la moyenne des voies, à justifier), rééchantillonner à 16 kHz.
- Recoller les extraits consécutifs d'une même séquence pour former des fenêtres. VÉRIFIER que les
  séquences sont continues (pas de trous dans les ids, pas de discontinuités audibles) et faire un rapport.

### D. IDMT-TRAFFIC — négatifs de TEST uniquement (optionnel)
- Zenodo record 7551553, 9,7 Go, 17 506 extraits stéréo de 2 s (véhicules + bruits de rue).
- Licence CC BY-NC-ND 4.0, fournie « pour évaluation » : NE PAS utiliser à l'entraînement.
- À n'ajouter qu'en fin de projet si le temps le permet.

## Règles méthodologiques (non négociables)
- Fenêtre d'analyse commune aux deux méthodes : 0,5 s par défaut (beaucoup de clips DADS font < 1 s).
  Clips trop courts : compléter par du zéro + bruit faible, ou les écarter, en le documentant.
- Test = DDL réel (+ IDMT-TRAFFIC), jamais vus à l'entraînement ni pour régler les hyperparamètres.
- Tous les seuils (baseline et CNN) et hyperparamètres se règlent sur la validation uniquement.
- Ne jamais découper fenêtre par fenêtre au hasard à partir d'un même enregistrement (fuite de données).
- L'évaluation sur le test ne se fait qu'une seule fois, à la fin.

## Baseline harmonique (src/models/baseline.py)
1. STFT (par exemple n_fft=4096 à 16 kHz pour une résolution d'environ 4 Hz, hop à choisir).
2. Plancher de bruit par bande : médiane glissante dans le temps, d'où un seuil adaptatif de type CFAR.
3. Peigne harmonique : pour f0 dans [80, 400] Hz, score = somme de l'énergie au-dessus du plancher
   aux k·f0 (k=1..K).
4. Score de fenêtre = max sur f0 ; décision par seuil + lissage temporel (médiane sur N fenêtres).
5. Sortir le f0 estimé pour l'explicabilité, avec une figure : spectrogramme + f0 superposé.

## CNN (src/models/cnn.py)
- Log-mel : 64 bandes, fenêtre 25 ms, pas 10 ms, normalisation par moyenne/écart-type du train.
- Petit CNN : 3–4 blocs conv-BN-ReLU-pool + pooling global + couche dense. Pas de gros modèle pré-entraîné.
- Augmentation : mixage drone + bruit à SNR aléatoire (-10 à +20 dB), gain, décalage temporel, SpecAugment.
- Classes équilibrées (échantillonnage pondéré), arrêt anticipé sur la F1 de validation.

## Évaluation (src/evaluation/evaluate.py) — UN script commun
- Entrée : fichier CSV de scores par fenêtre (id, score, label, distance, source) produit par chaque méthode.
- Métriques : précision, rappel, F1, ROC-AUC, taux de fausses alarmes par heure de bruit.
- Figures (PNG haute résolution, dans results/) :
  1. rappel en fonction de la distance DDL par tranches de 25 m, pour les deux méthodes sur le même graphique ;
  2. courbes ROC ;
  3. robustesse : rappel en fonction du SNR, en mixant le test drone avec du bruit DDL/IDMT à des SNR décroissants ;
  4. matrice de confusion par source de bruit (analyse d'erreurs).
- Bonus : Grad-CAM sur le CNN, pour vérifier qu'il regarde les harmoniques.
- Mesurer le temps d'inférence par fenêtre pour chaque méthode (argument du capteur bas coût).

## Architecture du dépôt
```
Advanced_AI_Drone/
├── CLAUDE.md                 # ce fichier (cahier des charges)
├── README.md                 # installation, reproduction pas à pas, résultats clés
├── pyproject.toml            # configuration de black, ruff, pytest
├── requirements.txt          # versions figées (environnement local de référence)
├── requirements-colab.txt    # librairies manquantes sur Colab (bornes inférieures, pas de torch)
├── requirements-dev.txt      # pytest, black, ruff, nbformat (local uniquement)
├── .gitignore                # exclut données, modèles, caches
├── configs/
│   └── default.yaml          # TOUS les paramètres (chemins, fenêtres, STFT, mel, CNN, seuils, graine)
├── src/
│   ├── __init__.py
│   ├── config.py             # chargement de la config + chemins Drive/Colab
│   ├── data/
│   │   ├── download.py       # téléchargement DADS, ESC-50, DDL, IDMT
│   │   ├── ddl.py            # parsing des noms de fichiers DDL, recollage des séquences
│   │   ├── preprocess.py     # rééchantillonnage, mono, découpage en fenêtres, dédoublonnage
│   │   └── splits.py         # découpages train/val/test sans fuite + manifestes CSV
│   ├── features/
│   │   ├── stft.py           # spectrogramme pour la baseline
│   │   └── logmel.py         # log-mel pour le CNN
│   ├── models/
│   │   ├── baseline.py       # plancher de bruit, peigne harmonique, décision
│   │   ├── cnn.py            # architecture du CNN
│   │   └── hybrid.py         # (optionnel) fusion baseline + CNN
│   ├── training/
│   │   ├── augment.py        # mixage SNR, gain, décalage, SpecAugment
│   │   └── train_cnn.py      # boucle d'entraînement, arrêt anticipé, sauvegarde
│   ├── evaluation/
│   │   ├── evaluate.py       # point d'entrée unique de l'évaluation
│   │   ├── metrics.py        # précision, rappel, F1, AUC, fausses alarmes/heure
│   │   └── plots.py          # toutes les figures du rapport
│   └── utils.py              # graine, logging, horodatage
├── notebooks/                # orchestration uniquement : appellent src/, pas de logique métier
│   ├── 00_verification_colab.ipynb  # vérifie Drive, dépôt, versions
│   ├── 01_donnees.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_cnn.ipynb
│   └── 04_evaluation.ipynb
├── tests/                    # pytest sur signaux synthétiques
├── docs/
│   ├── 00_squelette.md       # organisation du dépôt et de l'environnement
│   ├── 01_donnees.md         # explication pédagogique de chaque étape (voir plus bas)
│   ├── 02_baseline.md
│   ├── 03_cnn.md
│   ├── 04_evaluation.md
│   └── glossaire.md          # STFT, log-mel, CFAR, harmonique, SNR, F1, AUC, Grad-CAM…
├── results/                  # CSV de scores, métriques JSON, figures PNG
└── rapport.md
```
Les données vivent sur /content et sur le Drive partagé, jamais dans le dépôt.
Si une meilleure organisation se justifie, propose-la AVANT de créer les fichiers.

## Qualité du code
- Fonctions courtes, une responsabilité chacune, noms explicites en anglais (convention Python),
  commentaires et docstrings en français.
- Docstring pour chaque fonction : ce qu'elle fait, pourquoi, paramètres (avec unités : Hz, s, dB),
  valeur de retour, forme des tableaux (ex. `(n_fenetres, n_mels, n_trames)`).
- Annotations de type partout. Pas de nombre magique : tout paramètre vient de configs/default.yaml.
- Commentaires sur le POURQUOI des choix non évidents (ex. pourquoi n_fft=4096, pourquoi une médiane).
- Pas de code dupliqué entre notebooks : toute logique va dans src/.
- Logging clair (étapes, tailles des données, durées) plutôt que des print épars.
- Tests pytest sur signaux synthétiques : la baseline détecte un peigne harmonique artificiel et
  ignore un bruit blanc ; les fenêtres ont la bonne taille ; aucun identifiant de session n'est à la
  fois dans le train et le test.
- Formatage avec black/ruff.

## Explication du code (indispensable : nous devons pouvoir le défendre à l'oral)
- Chaque notebook alterne cellules Markdown et code : avant chaque bloc, une cellule explique en
  français simple ce qu'on fait, pourquoi, et ce qu'on doit observer dans la sortie.
- Chaque notebook se termine par une cellule « Ce qu'il faut retenir » (3–5 points).
- Pour chaque étape, écris docs/0X_*.md destiné à un étudiant non spécialiste du traitement du
  signal : intuition (avec analogie si utile), schéma du flux de données, choix faits et
  alternatives écartées, pièges évités, questions probables du jury avec réponses.
- Tiens docs/glossaire.md à jour au fil des étapes.
- À la fin de chaque étape, résume-moi en 5 lignes ce que fait le code et les choix que j'aurai à justifier.

## Façon de travailler
Avance par étapes et ARRÊTE-TOI après chacune pour que j'exécute le notebook sur Colab et te
renvoie les sorties avant de continuer (je peux aussi te demander de lire les sorties sauvegardées
dans le .ipynb). Chaque étape inclut son code, ses tests, son notebook commenté et son docs/*.md :
0. Squelette du dépôt (arborescence, config, requirements, .gitignore, README minimal), sans logique.
1. 01_donnees : téléchargement + vérification (comptes, durées, distribution des distances,
   continuité des séquences DDL, doublons DADS/ESC-50), puis préparation des fenêtres et des
   découpages train/val/test, et manifestes CSV sur Drive.
2. 02_baseline : scores de validation.
3. 03_cnn : scores de validation.
4. 04_evaluation : évaluation finale sur le test (une seule fois) + figures.
5. Rapport : brouillon en Markdown (rapport.md) avec le plan ci-dessous, figures et tableaux
   intégrés, chiffres tirés uniquement de results/. Plan :
   1. Problématique et état de l'art court
   2. Données et protocole (insister sur le découpage et l'absence de fuite)
   3. Méthodes (baseline, CNN, hybride)
   4. Résultats (tableau des métriques, rappel en fonction de la distance, robustesse au SNR)
   5. Analyse d'erreurs et explicabilité
   6. Limites (micros et sites non maîtrisés, 2 modèles de drones, données publiques) et perspectives
   7. Références des jeux de données
6. README qui explique comment tout reproduire.

Si une hypothèse ci-dessus est fausse (format de fichier, durée des extraits…), dis-le-moi au lieu
de contourner en silence.
