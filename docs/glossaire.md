# Glossaire

Ce glossaire est complété au fil des étapes. Les termes sont classés par ordre alphabétique.

**Colab (Google Colaboratory)** : un service qui exécute des notebooks Python sur un serveur
distant de Google, avec un GPU en option. Les fichiers du serveur sont effacés à chaque
déconnexion.

**Fuite de données (data leakage)** : une information du jeu de test ou de validation qui se
retrouve dans l'entraînement. Les scores deviennent alors trop optimistes. Exemple : des
fenêtres d'un même enregistrement placées à la fois dans le train et la validation.

**Graine aléatoire (seed)** : le nombre qui initialise les générateurs pseudo-aléatoires.
Avec la même graine, on obtient les mêmes tirages, donc des résultats reproductibles.

**Manifeste** : un fichier CSV qui liste les fenêtres d'un découpage (train, validation ou test),
avec leurs métadonnées : identifiant, label, source, distance, etc. C'est la référence commune
aux deux méthodes.

**Test / validation / entraînement** : l'*entraînement* sert à apprendre les poids du modèle,
la *validation* à régler les seuils et les hyperparamètres, et le *test* à mesurer la
performance finale. On n'utilise le test qu'une seule fois, à la fin.
