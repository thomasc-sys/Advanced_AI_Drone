# Détection acoustique passive de drones : baseline harmonique vs CNN

Projet de groupe, cours Advanced AI (master X-HEC). On compare deux détecteurs binaires
(drone / pas de drone) sur des fenêtres audio de 0,5 s, testés sur les mêmes données :

1. une **baseline explicable** qui détecte les raies harmoniques des hélices, avec un seuil
   adaptatif au bruit ;
2. un **petit CNN** entraîné sur des spectrogrammes log-mel.

En complément, un second CNN estime la **distance du drone en mètres** sur les vols DDL.

Le cahier des charges complet est dans [CLAUDE.md](CLAUDE.md).

> État : toutes les étapes sont réalisées (données, baseline, CNN, évaluation finale sur le
> test DDL, estimation de distance).

## Résultats

**Validation DADS** (88 207 fenêtres, seuil choisi par F1 maximale sur la validation) :

| Méthode | F1 | Rappel | Précision | Fausses alarmes | AUC |
|---|---|---|---|---|---|
| Baseline harmonique (τ = 7 dB) | 0,858 | 88,2 % | 83,5 % | 13,7 % | 0,931 |
| CNN | 0,973 | 96,4 % | 98,2 % | 1,4 % | 0,997 |

Le découpage DADS ne regroupe que les doublons exacts (DADS ne donne pas la source des
extraits) : la validation du CNN est probablement optimiste.

**Test DDL** (11 610 fenêtres, seuils figés, évalué une seule fois). DDL ne contient que des
sons de drone : seul le rappel a un sens.

| Méthode | Rappel global | PRO4 | MINI |
|---|---|---|---|
| Baseline harmonique | 39,9 % | 73,3 % | 16,9 % |
| CNN | 17,3 % | 2,2 % | 27,7 % |

Au-delà de 125 m, les deux méthodes ne détectent presque plus rien. Le CNN chute fortement
hors de DADS (changement de domaine). Détails : [docs/04_evaluation.md](docs/04_evaluation.md).

**Distance** (6 vols de test jamais vus) : erreur moyenne de 18,4 m (médiane 13,7 m), contre
environ 39 m pour des références simples ; 15,8 m avec un lissage sur 3 s. Détails :
[docs/rapport_distance.md](docs/rapport_distance.md).

## Organisation

| Où | Quoi |
|---|---|
| Dépôt GitHub (privé) | le code (`src/`), la configuration (`configs/default.yaml`), les notebooks, les docs |
| `/content/raw` sur le serveur Colab | les données brutes, retéléchargées à chaque session (effacées à la déconnexion) |
| Dossier Drive partagé `detection-drone-data` | les données préparées, les manifestes CSV, les modèles et les résultats |

Les notebooks (`notebooks/`) ne contiennent pas de logique : ils appellent `src/`.
Tous les paramètres sont dans `configs/default.yaml`.

## Mise en route sur Colab (une fois par membre du groupe)

1. **Accès au Drive partagé.** Thomas partage `detection-drone-data` avec le droit « Éditeur ».
   Chaque membre ajoute ensuite un **raccourci** vers ce dossier dans « Mon Drive » : dans Drive,
   « Partagés avec moi », clic droit sur le dossier, puis « Organiser » et « Ajouter un raccourci »,
   puis choisir « Mon Drive ». Sans ce raccourci, le dossier n'apparaît pas sous
   `/content/drive/MyDrive`. Les fichiers sont stockés sur le Drive de Thomas : gardez-les légers.
2. **Accès au dépôt privé.**
   - Être ajouté comme collaborateur du dépôt GitHub.
   - Créer un jeton à grain fin : GitHub, puis Settings, Developer settings,
     Personal access tokens, Fine-grained tokens. Le limiter à ce dépôt, avec
     la permission *Contents : Read-only*.
   - Dans Colab, ouvrir l'onglet 🔑 « Secrets », ajouter `GITHUB_TOKEN` et activer l'accès
     pour le notebook. Si les secrets ne sont pas disponibles (par exemple depuis VS Code), le
     notebook demande le jeton dans une invite masquée.
3. **Vérification.** Ouvrir `notebooks/00_verification_colab.ipynb` et l'exécuter. Les trois
   cellules doivent passer sans erreur et la dernière doit afficher
   `Écriture sur le Drive partagé : OK`.

## Reproduction pas à pas

| Étape | Notebook | Produit |
|---|---|---|
| 0 | `00_verification_colab.ipynb` | vérifie l'environnement |
| 1 | `01_donnees.ipynb` | fenêtres DADS préparées et manifeste train/validation (Drive) |
| 1 (DDL) | `01_donnees_ddl.ipynb` | fenêtres de test DDL avec distances, manifeste `ddl_test_windows.csv` (Drive) |
| 2 | `02_baseline.ipynb` | scores de validation de la baseline |
| 3 | `03_cnn.ipynb` | CNN entraîné et ses scores de validation |
| 4 | `04_evaluation.ipynb` | évaluation finale sur le test (une seule fois) et figures |
| 5 (distance) | `05_distance_ddl.ipynb` | CNN qui estime la distance du drone en mètres sur DDL (découpage par vol) |
| 5b (distance) | `05b_distance_ddl_v2.ipynb` | itération 2 : vols extrêmes gardés en entraînement, comparaison avec la v1 |
| 5c (distance) | `05c_distance_ddl_v3.ipynb` | itération 3 : cible logarithmique + lissage temporel, comparaison avec la v2 sur les mêmes vols |

Les notebooks récupèrent le code de la branche `main` ; `01_donnees` et `03_cnn` supposent le
dépôt déjà présent dans `/content/Advanced_AI_Drone`. Tous sont enregistrés avec leurs sorties
Colab, sauf `00_verification_colab`, `01_donnees` et `03_cnn`.

## Développement local (tests sur signaux synthétiques)

Le projet a sa propre `.venv`, en Python 3.11. N'utilisez pas l'environnement d'un autre projet.

```bash
/opt/homebrew/bin/python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest          # tests
.venv/bin/ruff check . && .venv/bin/black --check .   # lint et formatage
```

Hors Colab, les chemins pointent vers `data/` à la racine du dépôt, un dossier ignoré par git.

## Fichiers de dépendances

- `requirements.txt` : les versions figées de l'environnement de référence (local).
- `requirements-colab.txt` : ce que les notebooks installent sur Colab. Ce fichier ne contient
  que des bornes inférieures, pour ne pas réinstaller torch.
- `requirements-dev.txt` : pytest, black, ruff et nbformat, utilisés seulement en local.

## Données et licences

| Jeu | Rôle | Licence |
|---|---|---|
| DADS (Hugging Face `geronimobasso/drone-audio-detection-samples`) | entraînement / validation | MIT |
| ESC-50 | prévu comme négatifs difficiles, non utilisé | CC BY-NC |
| DDL, Université de Surrey (Zenodo 6459183) | détection : test uniquement ; distance : entraînement, validation et test, par vols séparés | CC BY 4.0 |
| IDMT-TRAFFIC (Zenodo 7551553) | prévu pour tester le bruit routier, non utilisé | CC BY-NC-ND 4.0 |
