# Dossier analyse linguistique des modèles de langue

## Lecture critique de l'article

### 1. Quel est le modèle ? Son type (encodeur, décodeur, encodeur-décodeur), sa taille, sa langue, ses données d’entraînement.

Dans cet article, les modèles qui sont comparés sont FlauBERT et CamemBERT.  
Ce sont deux modèles français appartenant à la famille BERT, ils sont donc des modèles encodeurs.  

FlauBERT et CamemBERT, dans leur forme basique, possèdent tous deux, 12 couches ainsi que 12 têtes d'attention. Ils possèdent les mêmes dimensions en termes de plongements, à savoir 768. Cependant, leur taille, données d'entraînement et vocabulaire sont différents. En effet, FlauBERT possède 140 millions de paramètres, tandis que CamemBERT en possède 110 millions.  
FlauBERT compte environ 69 000 tokens dans son vocabulaire et CamemBERT en possède 32 000.  

Concernant aux données d'entraînement, FlauBERT a été entrainé sur 71 Go provenant de 24 corpus differents, tel que WMT19, OPUS, les jeux de données de Wikimedia et du Common Crawl[^ref1]. Ces derniers ont ensuite été nettoyé donnant ainsi une meilleure qualité des données d'entraiment.  
CamemBERT a quant à lui été entrainé sur 138 Go du corpus OSCAR[^ref2] issues exclusivement d'un crawl de site internet[^ref3].  
Les deux modèles sont étudiés sous deux états, le modèle pré-entrainé puis le modèle fine-tuné pour classifier la polarité des textes.

[^ref1]: [FlauBERT: Unsupervised Language Model Pre-training for French](https://aclanthology.org/2020.lrec-1.302.pdf) Section 3.1, consulté le 20/12/2026.
[^ref2]: [CamemBERT: a Tasty French Language Model - Hugging Face](https://huggingface.co/almanach/camembert-base#pre-trained-models) consulté le 7/12/2026.
[^ref3]: [OSCAR](https://oscar-project.org/), consulté le 20/12/2026.

### 2. Que prédit le cours ? Avant de lire les résultats, dites à quoi vous vous attendez, en vous appuyant sur une séance du cours.

Les modèles étant de structures similaire et suivant un pré-entrainement similaire, le cours ne prédit pas spécifiquement de différence entre les deux modèles.  

Les différences que nous pourrions observer pourraient être liées à la qualité du texte d'entrainement, au nombre de paramètres ou à la différence de vocabulaire.
FlauBERT possédant plus de paramètres que CamemBERT et ayant été entrainé sur des données de meilleure qualité, on peut supposer qu'il serait plus performant.  
Néanmoins, FlauBERT a été entrainé sur moins de données que CamemBERT, cela pourrait amené à CamemBERT surpassant FlauBERT.  

Ainsi, le cours ne dit rien spécifiquement sur ce point mais nous pourrions le résumer à des résultats qui feront s'affronter la quantité de données de CamemBERT à la qualité de données de FlauBERT.

### 3. Quel est le protocole d’évaluation ? Y a-t-il une référence humaine ou une baseline ?

Il n'y a pas fait mention de référence humaine ou de baseline.  
Il s'agit surtout d'une étude comparative entre les modèles FlauBERT et CamemBERT de base et fine-tunés.  

L'étude cherche également à savoir si des modèles entrainés en français ont la même tendance que des modèles anglais à produire un espace de plongement anisotropique.  

Pour ce qui est du protocole, les chercheurs utilisent plusieurs outils de comparaison. Tout d'abord, ils utilisent des matrices de covariance des plongements.  
Ils calculent également les similarités cosinus à l'intérieur des phrases pour vérifier la distribution des vecteurs dans l'espace.  
Le dernier outil utilisé est le rang effectif des plongements. Ce dernier, permet de rendre compte des dimensions qui sont réellement utilisées par le modèle.  

Les chercheurs utilisent ensuite ces différents résultats pour étudier les comportements des modèles à travers les différentes couches.

### 4. À quoi se rattache ce protocole ? Dites de quelle famille de méthodes d’analyse il relève et en quoi il diffère des méthodes présentées pendant le cours (le cas échéant).

Le protocole correspond principalement à la famille des sondes.  

Les chercheurs observent ce qu'il y a dans les vecteurs du modèle dans les différentes couches sans modifier le modèle (à l'exception du fine-tuning) et sans se limiter simplement aux sorties du modèle.  
En effet, les chercheurs vont récupérer le plongement dans les couches 5, 7, 9, 11 et 12. De plus, ils entrainent un classifieur pour prédire la polarité, ce qui correspond à la famille B du cours.  

Cependant, tout le protocole de l'article ne se limite pas aux seules méthodes vues en cours.  
Ici, l'article effectue une analyse géométrique qui ne rentre pas dans le périmètre du cours.  
Les mesures principales de l'article (variance, similarité cosinus et rang effectif) ne sont pas des sondes, elles servent à décrire la forme de l'espace des plongements.  

Ainsi, ce protocole sort du cadre du cours mais correspond tout de même plus ou moins à la partie "Sonder les représentations".

# Compte-rendu de l'expérience

## Objectif
Nous avons décidé de faire une expérience sur les différences des espaces de plongements entre les modèles base et large des modèles CamemBERT et FlauBERT, et plus spécifiquement sur l'effet de ses différences sur l'anisotropie de leurs espaces de plongements.  
En effet, le fait qu'il y ait plus de couches pourrait peut-être avoir une influence du la concentration des plongements dans une région particulière de l'espace. 

## Modèles utilisés
Nous avons utilisé les modèles :
- almanach/camembert-base
- almanach/camembert-large
- flaubert/flaubert_base_cased
- flaubert/flaubert_large_cased

Tous sont issus de la plateforme Hugging Face.

## Construction du corpus d'étude
Le corpus utilisé est une suite de 1000 phrases tirées au hasard depuis l'ensemble de Wikipedia[^ref4]. Le corpus est divisé en 3 sous-corpus en fonction du nombre de mots dans les phrases.  
Ainsi le corpus se segmente de la façon suivante :
| Nom du sous-corpus | Nombre de mots | Nombre de phrases |
| --- | --- | --- |
| short | 5 à 10 | 333 |
| medium | 11 à 20 | 333 |
| long | 21 à 40 | 334 |  

La sélection des phrases se fait à travers un choix aléatoire d'environ 1% des articles dans un bloc de 100 article.  
Les articles sélectionnés sont ensuite nettoyé de leur wikitext, puis sont sélectionnée des phrases biens formées (càd. commençant par une majuscule et se finissant par un point, un point d'interrogation ou point d'exclamation) pour les ajouter aux réservoirs de selection correspondant.  
Ce processus est répété jusqu'à ce que l'intégralité des articles aient été traités.
Est ensuite choisi aléatoirement, parmi ces réservoirs, 333 phrases pour le corpus principal + 300 phrases supplémentaire, afin de pouvoir faire des remplacement de phrases si nécessaire.
<sub>(Toute mention d'aléatoire est réalisé sur base d'une seed, afin de pouvoir reproduire les résultats de sélection, sans pour autant inclure de biais de sélection)</sub>


[^ref4]: [Wikipedia Dumps - frwiki](https://dumps.wikimedia.org/frwiki/20261201/)

## Métriques prises en compte

L'utilisation d'un corpus à 3 sous-corpus à été décidé pour pouvoir prendre en compte l'impact de la longueur des phrases dans la direction des plongements.  
De plus, il a été décidé de faire les mesures sur les tokens (plus tard référencés comme "sous-tokens/sub-tokens"), mais aussi d'agréger des tokens en unités sémantiques (qu'on assimilera à des "mots/words"), pour palier à d'éventuelle différences de tokenization. 

Lors de l'expérience avons pris en compte : 
- La variance, qui mesure la dipersion des plongements des sous-tokens (token bruts) et des mots (agrégats) au sein d'une phrase. Une faible valeur marquerait un rapprochement des plongements dans l'espace
- Le rang effectif, pour obtenir une estimation générale de la véritable utilisation des dimension dans l'espace attendu. De fait, des vecteurs peuvent se concentrer sur des "tranches", rendant des dimensions inutiles. Le rang effectif sera également normalisé pour palier des différences de dimensions entre les modèles.
- La similarité cosinus, pour mesurer l'alignement direction des plongements entre eux. Une valeur élevée montre un fort alignement.


## Détails d'observations

Les observations lors de l'expérience ont mis en évidence une différence majeure entre les deux modèles FlauBERT et CamemBERT. Là où CamemBERT_base part d'un espace plus isotropique pour finir sur un espace plus anisotropique lors des dernières couches, FlauBERT_base reste dans un espace anisotropique et éclate sa representation uniquement lors de la dernière couche. Cette observations est particulièrement remarquable dans les graphiques de variance ci-dessous.

<table>
    <tr>
        <td align="center" width="50%">
            <img src="./plots/variance_by_model_word.png" width="100%" alt="GraphWord">
            <br>
            <strong>Graphique pour les mots</strong>
            <br>
        </td>
        <td align="center" width="50%">
            <img src="./plots/variance_by_model_subtoken.png" width="100%" alt="GraphSubtoken">
            <br>
            <strong>Graphique pour les sous-tokens</strong>
            <br>
        </td>
    </tr>
</table>

Les mesures de similarité cosinus et de rang effectif corroborent également ces affirmations. À noter que les observations réalisées concordent avec les résultats obtenu par l'article de référence.  

La comparaison entre CamemBERT_base et CamemBERT_large montre que les deux modèles, bien que différents sur de nombreux abords et notament sur la question de la profondeur, ne présentent pas de différences significatives dans leur façon d'opérer.  
Les mesures de similarité cosinus et de rang effectif normalisé sont largement équivalente, avec seulement la variance étant plus élevée d'un facteur entre 3 et 5 entre le modèles large (0.05 - 0.15) et le modèles base (0.01 - 0.05).  

À l'inverse, les modèles de FlauBERT fonctionnent dans une logique inverse et ont, surprenament des progressions divergentes, biens que similaires dans leurs finalités.
Comme dit précédement FlauBERT_base et FlauBERT_large partent d'un espace de plongements fortement anisotropique avant de l'isotropiser.  

Cependant la comparaison s'arrête ici.  
FlauBERT_large à en effet une progressions vers l'isotropie qui est plus progressives, en se répartissant à travers les couches successives, là où FlauBERT_base isotropise explosivement lors de la dernière couche uniquement.  
En effet :  
- Pour FlauBERT_large : Les progressions de variances sont linéaire dans leur aspect général. Le rang effectif augmente légèrement dans les premières couches avant de ce stabiliser. Les similarités cosinus ont une décroisance monotone de la couche 1 à la couche 25 (donc à travers toutes les couches de transformers).  
- Pour FlauBERT_base : La progression de la variance est explosive sur la dernière couche uniquement. Le rang effectif normalisé diminue à partir des couches centrales, avant un léger rebond sur la dernière couche. Les similarité cosinus augmente avant de se mettre à fortement osciller sur les dernières couches et de finir sur une valeur basse, donc proche de l'orthogonalité.  

### Point sur la longueur des phrases.

Nous avons remarqué lors de nos mesure qu'ils y a une corrélation forte en entre isotropie et longueur de phrase, et ce, quels que soient les modèles.  
Ceci pourrait s'expliquer par le fait que plus la phrase s'allonge plus la contexte peut se transmettre et permettent de pointer une phrase dans une direction qui lui est plus spécifique d'une phrase courte.  
De la même façon qu'il y a plusieurs manières de faire comprendre "J'ai très faim maintenant." mais moins de façons d'exprimer "Aujourd'hui, j'ai fini mon travail avec une bonne bière dans un bar que m'ont recommandé les collègues".

## Limites de l'expérience

- Des tendances peuvent être observés cependant, l'abcences d'intervalle de confiance ne permet pas d'affirmer avec certitude de la significativité des résultats.  
- Les statisques et mesures réalisé sur FlauBERT_large en ne sur les sous-tokens montrent une anomalie qui n'est pas retrouvé sur les études en mots. C'est mesures innatendues peuvent être expliqué par plusieurs facteurs potentiels, tel qu'une erreur de calculs, des valeurs extrèmes ou une tokenisation excessive, que la segmentation en mots viendrais gommer. Voir les graphiques, ci-dessous pour référence.

<table>
    <tr>
        <td align="center" width="50%">
            <img src="./plots/effective_rank_word_uncentered.png" width="100%" alt="GraphWord">
            <br>
            <strong>Graphique pour les mots</strong>
            <br>
        </td>
        <td align="center" width="50%">
            <img src="./plots/effective_rank_subtoken_uncentered.png" width="100%" alt="GraphSubtoken">
            <br>
            <strong>Graphique pour les sous-tokens</strong>
            <br>
        </td>
    </tr>
</table>
