# Étape 3 — CNN sur spectrogrammes log-mel

## Interface des données

Le jeu Hugging Face DADS expose les colonnes `audio` et `label` dans un unique split
`train`. Il ne fournit ni source par fichier ni identifiant de session. L'étape 1 décode
l'audio, calcule un hash SHA-256 de l'onde mono décodée, prépare les fenêtres, puis forme
les splits par groupe avant d'écrire les artefacts.

Le contrat des fenêtres préparées est :

- un tableau unique `prepared/dads/dads.npy`, partagé par les splits ;
- le tableau est une matrice PCM `int16` de forme `(n_fenetres, 8000)` : audio mono,
  16 kHz, 0,5 s ; les clips courts ont déjà été complétés ou écartés selon la règle commune ;
- un CSV de manifeste contient au minimum `window_id`, `audio_path`, `audio_index`,
  `label`, `split` et `hash_audio` ; `source` et `distance` sont facultatifs ;
- les chemins relatifs de `audio_path` sont résolus depuis le dossier `prepared` ;
- une ligne se lit avec `NpyWindowStore(prepared_root, 8000).read_manifest_row(row)`.

Exemple de ligne : `dads_000042_000,dads/dads.npy,42,1,train,sha256-du-clip`. Les fenêtres
du même clip portent le même `hash_audio` et restent dans un seul split. Le SHA-256 protège
contre les doublons exacts ; il ne remplace pas un identifiant de source/session, absent de
DADS. Le tableau est lu en mémoire mappée (`mmap`) : il n'est pas chargé entièrement dans la
RAM. L'int16 réduit l'espace par rapport au float32, mais la taille totale dépend du nombre
de fenêtres et peut atteindre plusieurs gigaoctets.

La validation bloque les hashes non renseignés et tout hash partagé entre train et val.
Le test DDL ne sert ni à l'entraînement, ni au choix du seuil.

## Intuition

Une onde sonore brute est une longue suite de nombres. Le spectrogramme la transforme en
une image : l'axe horizontal représente le temps, l'axe vertical les bandes de fréquence,
et la couleur l'énergie présente. L'échelle Mel regroupe davantage les fréquences graves,
où se trouvent souvent les harmoniques des hélices. Le logarithme rend visibles à la fois
les composantes fortes et faibles.

On peut voir cette image comme une partition : chaque colonne est un instant, chaque ligne
une bande de hauteur sonore, et les zones lumineuses indiquent les notes ou vibrations
présentes à cet instant.

Le CNN apprend des motifs locaux dans cette image. Contrairement au détecteur harmonique,
il n'impose pas qu'un peigne de raies soit présent : il apprend à partir des exemples DADS.
Son résultat est un score probabiliste `P(drone)`, pas une décision fixe ; le seuil est
choisi sur la validation.

## Schéma du flux

```text
manifestes train/val + fenêtres NPY PCM int16
    -> lecture mémoire-mappée et conversion float32 [-1, 1]
    -> log-mel (64 bandes, fenêtre 25 ms, pas 10 ms)
    -> moyenne/écart-type calculés sur un sous-échantillon train déterministe
    -> augmentation audio train (mélange bruit/SNR, gain, décalage)
    -> CNN 4 blocs convolutionnels -> pooling global -> deux logits
    -> F1 validation, arrêt anticipé et seuil de F1 validation
    -> checkpoint + CSV validation (id, score, label, distance, source)
```

Le CSV de scores de validation suit l'interface de l'évaluation partagée. `score` vaut
`P(drone)` ; `distance` est vide pour DADS, qui n'en fournit pas. `source` vaut `DADS`
quand le manifeste ne contient pas de source par ligne : cela désigne le dataset global,
pas une source constituante connue.

`predict_manifest(...)` permet ensuite de produire le même CSV sur un split explicitement
demandé. Le notebook CNN n'appelle cette fonction que pour la validation ; le test est
réservé à la dernière étape d'évaluation.

## Choix et alternatives

- **64 bandes Mel** : compromis compact qui conserve les détails des fréquences graves
  tout en limitant le coût de calcul. Une STFT linéaire garderait plus de résolution
  uniforme, mais serait une entrée moins compacte.
- **Fenêtre 25 ms / pas 10 ms** : décrit l'évolution du son à une échelle suffisante
  pour reconnaître les composantes répétitives, sans traiter tout le clip d'un bloc.
- **Quatre blocs Conv-BN-ReLU-pooling** : le réseau reste petit, est entraîné de zéro et
  convient aux spectrogrammes courts ; aucun modèle pré-entraîné n'est utilisé.
- **Normalisation** : moyenne et écart-type sont calculés sur au plus
  `training.normalization_max_examples` tirés de train avec la graine du projet. C'est
  une approximation reproductible pour limiter le temps ; la validation et le test ne
  contribuent jamais à ces statistiques.
- **Équilibrage** : `WeightedRandomSampler` tire les classes avec des poids inversement
  proportionnels à leurs effectifs, utile car DADS est déséquilibré.
- **Augmentation** : pour les positifs, le bruit négatif du train est mélangé à un SNR
  aléatoire entre -10 et +20 dB ; gain et décalage augmentent la variabilité. SpecAugment
  masque quelques bandes ou trames pour éviter de s'appuyer sur un détail isolé.
- **Arrêt anticipé et seuil** : F1 et seuil sont calculés sur la validation. Le test ne
  participe à aucune décision. La limite de temps arrête les mises à jour entre lots ;
  le temps effectif dépend aussi des accès Drive et de la taille de validation.

## Résultats sur la validation DADS

Le notebook est enregistré sans sorties : l'entraînement a tourné sur le Colab de Louis, qui
a déposé ses résultats sur le Drive (`results/cnn_validation_scores.csv`, 88 207 fenêtres
dont 38 797 drones, et `models/cnn_best.pt` avec le seuil choisi sur la validation).
Les métriques officielles ont été calculées sur ces fichiers le 17/12 après-midi.

| Métrique | Valeur |
|---|---|
| F1 | 0,973 |
| Rappel | 96,4 % |
| Précision | 98,2 % |
| Fausses alarmes | 1,4 % |
| AUC | 0,997 |

Ce sont les chiffres du modèle évalué à l'étape 4 et présentés à l'oral. Le 17/12 vers 18 h,
`cnn_best.pt` et `cnn_validation_scores.csv` ont été remplacés sur le Drive par un nouvel
entraînement, non évalué sur le test. Recalculées sur ces nouveaux fichiers (seuil 0,491),
les valeurs bougent à peine : F1 0,974, rappel 96,7 %, précision 98,1 %, fausses alarmes
1,5 %, AUC 0,996. Le test n'a pas été relancé pour ne pas le regarder une deuxième fois.

## Pièges évités

- **Durées audio variables** : l'entraînement ne suppose pas que les lignes brutes Hugging
  Face ont toutes la même durée. Le prétraitement doit produire les fenêtres fixes de
  8 000 échantillons avant de créer le manifeste.
- **Fuite entre fenêtres** : le split est fait par enregistrement d'origine, pas en tirant
  des fenêtres indépendamment. Les hashes train/val sont vérifiés avant toute lecture audio.
- **Normalisation contaminée** : les statistiques log-mel sont calculées sur le train
  seulement ; elles ne sont pas recalculées sur la validation ou le test.
- **Réglage sur le test** : cette étape ne lit pas le test et règle seuil/arrêt anticipé
  uniquement sur la validation.
- **Source DADS inventée** : les sous-sources ne sont pas connues par fichier. Le score CSV
  utilise `DADS` comme origine globale seulement si aucune colonne `source` n'existe.
- **Dépendance à la RAM** : les fenêtres NPY sont des matrices mémorisées via `mmap`, et les
  statistiques sont calculées par lots ; le jeu complet n'est pas copié dans un gros tenseur.
- **Interface partagée supposée acquise** : le contrat NPY/CSV reste provisoire. Le notebook
  doit échouer clairement si le manifeste ou les tableaux ne respectent pas ce schéma.

## Questions probables du jury

**Pourquoi utiliser un CNN plutôt que la baseline harmonique ?**  
La baseline encode explicitement l'hypothèse des harmoniques ; le CNN peut apprendre des
indices plus variés. La comparaison doit porter sur le même jeu de fenêtres.

**Comment éviter qu'un même clip soit dans train et validation ?**  
Le partage des données doit affecter les clips/groupes avant le fenêtrage ; les fenêtres
conservent le `hash_audio` d'origine. Le chargeur refuse un hash commun à train et val.

**Pourquoi calculer la normalisation sans validation ?**  
La validation doit mesurer une généralisation à des exemples non utilisés pour apprendre
les paramètres de prétraitement. Le train seul détermine moyenne et écart-type.

**Comment le seuil est-il choisi ?**  
On balaie les seuils induits par les scores de validation et on garde celui qui maximise
la F1. Ce seuil est enregistré avec le checkpoint.

**La source originale est-elle connue dans DADS ?**  
Non, le dataset agrégé n'a pas de colonne source/session. `DADS` dans le CSV signifie
uniquement l'origine globale ; les sous-sources ne doivent pas être inventées.

**Pourquoi stocker des fenêtres int16 ?**  
L'int16 conserve le PCM 16 bits tout en occupant deux fois moins de place qu'un tableau
float32. La conversion en amplitude [-1, 1] est faite à la lecture. Il faut cependant
surveiller la taille totale du corpus préparé.

## Résumé en cinq lignes

1. Le lecteur prend une ligne de manifeste et récupère sa fenêtre depuis un NPY PCM int16.
2. L'audio devient un log-mel de 64 bandes puis est normalisé avec des statistiques train.
3. Le CNN à quatre blocs est entraîné avec équilibrage et augmentations réservées au train.
4. L'arrêt anticipé et le seuil maximisant la F1 utilisent exclusivement la validation.
5. Le checkpoint et le CSV de scores sont sauvegardés ; le test reste intact jusqu'à l'évaluation finale.
