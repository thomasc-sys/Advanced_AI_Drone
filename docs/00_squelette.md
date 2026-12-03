# Étape 0 : organisation du dépôt et de l'environnement

Cette page explique comment le projet est rangé et pourquoi. Elle ne parle pas encore
de traitement du signal.

## L'intuition

On peut comparer le projet à une cuisine partagée par trois personnes :
- **la recette** (le code et les paramètres) est rangée dans un classeur commun : le dépôt GitHub ;
- **les ingrédients bruts** (les données téléchargées, plusieurs Go) sont livrés chaque jour
  sur le plan de travail, puis jetés le soir : c'est le disque `/content` du serveur Colab ;
- **les plats préparés** (les fenêtres audio prêtes à l'emploi, les modèles, les résultats) vont
  au réfrigérateur commun : le dossier Drive partagé.

Chacun cuisine dans sa propre session Colab, mais suit la même recette avec les mêmes ingrédients.

## Le flux

```
GitHub (code + configs/default.yaml)
        │  git clone / git pull (1re cellule de chaque notebook)
        ▼
Session Colab ──► /content/raw   (données brutes, effacées à la déconnexion)
        │
        ▼
Drive partagé detection-drone-data/
   ├── prepared/    fenêtres 16 kHz mono (.npy / .parquet)
   ├── manifests/   listes CSV train / val / test
   ├── models/      poids du CNN, normalisation, seuils réglés
   └── results/     scores CSV, métriques JSON, figures PNG
```

## Les choix faits

| Choix | Pourquoi | Alternative écartée |
|---|---|---|
| Toute la logique dans `src/`, les notebooks ne font qu'appeler | pas de code dupliqué entre notebooks ; ce code est testable en local | la logique dans les notebooks : impossible à tester, et des copies qui divergent |
| Un seul fichier de paramètres, `configs/default.yaml` | les trois membres utilisent les mêmes valeurs, et on voit d'un coup d'œil ce qui a été réglé | des constantes dispersées dans le code (« nombres magiques ») |
| Données brutes sur `/content` et non sur Drive | le Drive a peu de place, et DADS (6,8 Go) et DDL (12,6 Go) ne tiennent pas dedans | tout stocker sur Drive |
| Code récupéré par `git clone` d'un dépôt privé | une seule version du code, avec un historique | copier `src/` sur Drive à la main |
| Graine aléatoire fixée au début de chaque notebook | les découpages et l'entraînement sont reproductibles | pas de graine : des résultats différents à chaque exécution |
| Versions des librairies imprimées dans chaque notebook | Colab met ses librairies à jour sans prévenir | faire confiance à `requirements.txt`, qui n'est pas installé sur Colab |
| `.venv` locale en Python 3.11 | elle sert à tester `src/` sur des signaux synthétiques avant de passer sur Colab | utiliser l'environnement d'un autre projet : risque de conflit de versions |

## Les pièges évités

- **Dossier Drive fantôme.** Si un membre n'a pas ajouté le raccourci du dossier partagé,
  `/content/drive/MyDrive/detection-drone-data` n'existe pas chez lui. Un code naïf créerait
  alors un dossier vide du même nom dans *son* Drive, et il travaillerait seul sans le savoir.
  `check_drive_root` lève une erreur explicite à la place.
- **Jeton GitHub qui fuit.** Le jeton n'est pas affiché dans les erreurs. Il est aussi retiré de
  `.git/config` après le clonage.
- **Réinstaller torch sur Colab.** Figer `torch==…` dans les dépendances Colab forcerait une
  réinstallation de plusieurs minutes à chaque session. On n'installe donc que les librairies
  qui manquent, avec seulement des versions minimales.
- **Données dans git.** Le `.gitignore` exclut les formats audio, `.npy`, `.parquet`, les modèles
  et le dossier `data/`.

## Questions probables du jury

**Comment garantissez-vous que vos résultats sont reproductibles ?**
Il y a une graine fixée, un fichier de configuration unique versionné dans git, les versions
des librairies imprimées dans chaque notebook, et des données téléchargées par script depuis
des sources publiques.

**Pourquoi des notebooks ET des modules Python ?**
Les notebooks montrent les étapes et leurs sorties, ce qui est pratique pour expliquer.
Les modules contiennent la logique, qu'on peut tester avec pytest et réutiliser d'un notebook
à l'autre sans la copier.

**Comment travaillez-vous à trois sur Colab ?**
Le code est partagé par GitHub et les produits intermédiaires par un dossier Drive commun.
Chaque étape écrit ses résultats sur le Drive, ce qui permet à l'étape suivante de reprendre
sans tout recalculer, même dans la session d'un autre membre.
