# Glossaire

Ce glossaire est complété au fil des étapes. Les termes sont classés par ordre alphabétique.

**Anti-repliement (filtre)** : filtre passe-bas appliqué avant de réduire la fréquence
d'échantillonnage. Sans lui, les sons plus aigus que la moitié de la nouvelle fréquence
(8 kHz à 16 kHz) se « replieraient » et apparaîtraient à de fausses fréquences.

**CNN (réseau de neurones convolutionnel)** : réseau qui apprend des motifs locaux dans
des images ou des tableaux. Ici, il apprend à distinguer les motifs temps-fréquence des
spectrogrammes log-mel.

**Colab (Google Colaboratory)** : un service qui exécute des notebooks Python sur un serveur
distant de Google, avec un GPU en option. Les fichiers du serveur sont effacés à chaque
déconnexion.

**dBFS (décibels pleine échelle)** : niveau d'un signal numérique par rapport au maximum
représentable. 0 dBFS correspond au maximum, et les valeurs sont négatives en dessous. En 16 bits,
le plus petit pas vaut environ -96 dBFS.

**DDL (Drone Detection and Localization)** : jeu de données de l'Université de Surrey.
Il contient des extraits de 100 ms enregistrés par 8 micros en cube, avec la distance du
drone mesurée par GPS. Il sert uniquement de test.

**Époque** : passage complet (ou, si la limite de temps est atteinte, partiel) sur les lots
d'entraînement une fois.

**Extrait / fenêtre** : un *extrait* est un fichier DDL de 100 ms ; une *fenêtre* est l'unité
analysée par les deux méthodes : 0,5 s, soit 5 extraits consécutifs recollés.

**Fuite de données (data leakage)** : une information du jeu de test ou de validation qui se
retrouve dans l'entraînement. Les scores deviennent alors trop optimistes. Exemple : des
fenêtres d'un même enregistrement placées à la fois dans le train et la validation.

**Graine aléatoire (seed)** : le nombre qui initialise les générateurs pseudo-aléatoires.
Avec la même graine, on obtient les mêmes tirages, donc des résultats reproductibles.

**Hash audio** : empreinte SHA-256 de l'onde décodée, utilisée pour regrouper les doublons
audio exacts dans le même split. Elle ne remplace pas un identifiant de session ou de source.

**Log-mel** : représentation temps-fréquence dont l'énergie est regroupée en bandes selon
l'échelle Mel, puis exprimée en logarithme. Elle forme une image compacte du son.

**Manifeste** : un fichier CSV qui liste les fenêtres d'un découpage (train, validation, test),
avec leurs métadonnées : identifiant, label, source, distance, etc. C'est la référence commune
aux deux méthodes.

**PCM int16** : stockage de l'audio en entiers signés sur 16 bits (de -32 768 à 32 767). Il prend
deux fois moins de place que des nombres décimaux sur 32 bits.

**Rappel (recall)** : part des vrais drones que le détecteur trouve. Sur DDL, qui ne contient
que des drones, c'est la principale mesure, calculée par tranche de distance.

**Rééchantillonnage** : changement de la fréquence d'échantillonnage, c'est-à-dire du nombre de
mesures du son par seconde. Ici, on passe de 96 000 à 16 000 mesures par seconde.

**Session (DDL)** : un enregistrement continu d'un vol, par exemple `310321-T012`. Toutes les
fenêtres d'une session forment un seul groupe, pour qu'aucun vol ne soit partagé entre
entraînement et test.

**SNR (rapport signal/bruit)** : différence, en décibels, entre le niveau du signal utile et
celui du bruit. Un SNR positif signifie que le signal est plus fort que le bruit ; un SNR
négatif signifie l'inverse.

**SpecAugment** : augmentation qui masque des bandes de fréquences ou des trames dans un
spectrogramme afin de rendre le modèle moins dépendant d'un détail isolé.

**Test / validation / entraînement** : l'*entraînement* sert à apprendre les poids du modèle,
la *validation* à régler les seuils et les hyperparamètres, et le *test* à mesurer la
performance finale. On n'utilise le test qu'une seule fois, à la fin.
