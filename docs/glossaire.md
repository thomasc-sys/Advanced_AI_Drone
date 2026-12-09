# Glossaire

Ce glossaire est complété au fil des étapes. Les termes sont classés par ordre alphabétique.

**CNN (réseau de neurones convolutionnel)** : réseau qui apprend des motifs locaux dans
des images ou des tableaux. Ici, il apprend à distinguer les motifs temps-fréquence des
spectrogrammes log-mel.

**Colab (Google Colaboratory)** : un service qui exécute des notebooks Python sur un serveur
distant de Google, avec un GPU en option. Les fichiers du serveur sont effacés à chaque
déconnexion.

**Époque** : passage complet (ou, si la limite de temps est atteinte, partiel) sur les lots
d'entraînement une fois.

**Fuite de données (data leakage)** : une information du jeu de test ou de validation qui se
retrouve dans l'entraînement. Les scores deviennent alors trop optimistes. Exemple : des
fenêtres d'un même enregistrement placées à la fois dans le train et la validation.

**Graine aléatoire (seed)** : le nombre qui initialise les générateurs pseudo-aléatoires.
Avec la même graine, on obtient les mêmes tirages, donc des résultats reproductibles.

**Log-mel** : représentation temps-fréquence dont l'énergie est regroupée en bandes selon
l'échelle Mel, puis exprimée en logarithme. Elle forme une image compacte du son.

**Manifeste** : un fichier CSV qui liste les fenêtres d'un découpage (train, validation, test),
avec leurs métadonnées : identifiant, label, source, distance, etc. C'est la référence commune
aux deux méthodes.

**SNR (rapport signal/bruit)** : différence, en décibels, entre le niveau du signal utile et
celui du bruit. Un SNR positif signifie que le signal est plus fort que le bruit ; un SNR
négatif signifie l'inverse.

**SpecAugment** : augmentation qui masque des bandes de fréquences ou des trames dans un
spectrogramme afin de rendre le modèle moins dépendant d'un détail isolé.

**Test / validation / entraînement** : l'*entraînement* sert à apprendre les poids du modèle,
la *validation* à régler les seuils et les hyperparamètres, et le *test* à mesurer la
performance finale. On n'utilise le test qu'une seule fois, à la fin.
