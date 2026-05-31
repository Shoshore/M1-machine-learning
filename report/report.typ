#import "template.typ": template
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge, shapes

#show: template.with(
  title: [Projet HAI817I: Machine Learning],
  subtitle: [Classification de tweets],
  short_title: [Projet HAI817I],
  author: ([Clément Barbe], [Clément Potier], [Clément Sapérès], [Ferdinand Souchet], [Yanis Bourouh]),
)


// // Les profs veulent pas qu'on parle des données ici, donc on utilise pas ça :(
// 
// Clément B - Oui bah mon diagramme il était joli :<
// 
// #diagram(
//   debug: 0,
// {
//   import shapes: brace

//   node((0, 0), name: "root")

//   node((-1, 1), [Science related], name: "science", width: 70pt)
//   node((+1, 1), [Not science related], name: "not-science", width: 70pt)

//   node((-1, 2), [Claim / Question], name: "claim", width: 70pt)
//   node((+0, 2), [Reference], name: "ref", width: 70pt)
//   node((+1, 2), [Research context], name: "context", width: 70pt)

//   node(enclose: (<science>, <not-science>), stroke: teal, fill: teal.transparentize(80%))
//   node(enclose: (<claim>, <ref>, <context>), stroke: red, fill: red.transparentize(80%))

//   //node(enclose: ((-1, 1), (+1, 1)), stroke: teal, fill: teal.transparentize(80%))
//   //node(enclose: ((-1, 2), (+1, 2)), stroke: red, fill: red.transparentize(80%))

//   edge(<root>, <science>, "->")
//   edge(<root>, <not-science>, "->")

//   edge(<science>, <claim>, "->")
//   edge(<science>, <ref>, "->")
//   edge(<science>, <context>, "->")

//   node(enclose: (<claim>, <ref>, (-0.5, 2.4)), shape: brace.with(dir: bottom, label: [Scientific knowledge]))

// })


= Introduction


Nous avons entraîné nos modèles pour prédire si un tweet est lié à la science (colonne `science_related`). Si un tweet est lié à la science, on parlera de valeur positive (eg. prédiction positive du modèle), autrement on parlera de valeur négative.


= Modèle Gaussien


#figure(
  caption: [Statistiques pour le modèle gaussien avec seulement TF-IDF. C'est le modèle le plus simple, on peut donc l'utiliser comme baseline. On note les scores parfaits sur les données d'entraînement, qui est en général signe d'overfitting. On note aussi une Positive Predictive Value (PPV) de seulement 52.76%, donc une mauvaise généralisation probablement causée par le déséquilibre de représentation des classes.],
  {
    grid(
      columns: 2,
      [
        #image("images/baseline_gaussian_train.png")
        Scores données d'entraînement.
      ],
      [
        #image("images/baseline_gaussian_test.png")
        Scores données de test.
      ]
    )
    [
      #image("images/baseline_gaussian_train_test_comp.png")
      Comparaison train/test.
    ]
  }
)


Notre implémentation de TF-IDF fait la différence entre des mots avec et sans majuscule ("this" est compté comme un mot distinct de "This"). En rajoutant une passe de preprocessing où nous mettons tous les mots en minuscule, on obtient une petite amélioration (@gaussian_lowercase). Les autres méthodes de preprocessing ne semble pas pouvoir améliorer ce résultat, et nous n'avons pas trouvé de caractéristique particulière des tweets donnant des faux positifs ou faux négatifs. Cela indique possiblement que l'on arrive à la limite de ce modèle (avec ce set de données - et sans faire d'upsampling / downsampling, que nous n'avons pas eu le temps d'effectuer).


#figure(
  caption: [Scores pour le modèle gaussien pour les données de test sans prendre en compte la capitalisation des mots et TF-IDF.],
  image("images/gaussian_lowercase.png", width: 60%)
) <gaussian_lowercase>


= Modèle random forest


#figure(
  caption: [Meilleur résultat obtenu avec une random forest. Pour ce modèle on supprime les url, les mentions (@) et les hashtags des tweets. On mets les tweets en minuscule et on score avec TF-IDF.],
  grid(
    columns: 2,
    [
      #image("images/random_forest_train_scores.png")
      Scores pour les données d'entraînement.
    ],
    [
      #image("images/random_forest_test_scores.png")
      Scores pour les données de test.
    ]
  )
) <best_random_forest>


Nous avons remarqué avec les modèles random forest que la majorité des réponses données sont négatives (certains de nos modèles donnaient même systématiquement des réponses négatives). Même dans @best_random_forest le modèle ne renvoie que 10% de réponse positives. Cependant, lorsque le modèle donne des réponses positives, elles sont majoritairement correcte. Bien que nous ne l'avons pas fait, il aurait été interessant de regarder les conditions utilisé dans la forêt pour arriver à ces résultats, ce qui donnerait une idée des paramètre donnant (probablement) une indication d'un tweet scientifique. Nous n'avons cependant pas trouvé de similitudes particulières entre les tweets donnant des vrais positifs.

Il semble évident que ces modèles donne majoritairement des réponses négatives à cause de la prévalence très faible dans le set de données, et qu'il est difficile de trouver (avec les étapes de preprocessing que nous avons utilisé) une tendance parmis les tweets liés à la science. Peut-être que ce modèle aurait de meilleurs résultats avec un set de données plus équilibré, ou avec plus de données.




= Modèle vector machine


#figure(
  caption: [Meilleur résultat obtenu avec une vector machine. Pour ce modèle on supprime les url, les mentions (@) ainsi que les petits mots faibles de sens. On applique ensuite une lemmatisation puis on score avec TF-IDF.],
  grid(
    columns: 2,
    column-gutter: 3pt,
    [
      #rect(inset : 0pt)[#image("images/vector_machine_train_15iter.svg")]
      Scores pour les données d'entraînement.
    ],
    [
      #rect(inset : 0pt)[#image("images/vector_machine_test_15iter.svg")]
      Scores pour les données de test.
    ]
  )
) <best_vector_machine>

Après un premier entraînement avec seulement le TF-IDF, la première chose que nous remarquons est ce qui semble être de l'overfitting, puisque les résultats sont quasiment parfaits sur les données d'entraînement. Nous avons d'abord essayé de réduire le nombre d'itérations lors de l'entraînement pour voir si l'overfitting n'était pas dû à un modèle trop entraîné mais même avec 2 itérations nous remarquons toujours de l'overfitting, et avec une seule itération, l'aspect aléatoire de l'entraînement permet parfois de faire disparaître les scores parfaits des données d'entraînement, mais alors, les données de test deviennent très mauvaises. Nous avons donc décidé d'essayer d'ajouter du pré-traitement, à la fois pour tenter de faire disparaître cet overfitting tout en essayant d'améliorer les résultats.

Nous avons essayé de retirer les liens, les mentions (@), ainsi que les hashtags, et ils semblent que retirer les liens et les mentions (@) améliore légèrement les résultats, mais retirer les hashtags ne semble pas affecter les résultats. On peut effectivement s'attendre à ce que les mentions ou les liens soient trop spécifique pour apporter une information intéressante, donc il est plus judicieux de les retirer. Il aurait par contre pu être intéressant, si nous avions eu plus de temps, de les compter au lieu de simplement les retirer ou non.

Ensuite, nous avons essayé d'appliquer une lemmatisation, et c'est là que nous avons le plus amélioré notre modèle, ce qui peut paraître cohérent avec le TF-IDF car la lemmatisation permet de mettre en relation des mots de sens proches.

Puis nous avons essayé de retirer les petits mots de faible sens (comme les déterminent ou les préposition). On obtient un résultat global légèrement meilleur mais on peut surtout remarquer que la quantité de positifs prédits augmente à l'inverse de celle des négatifs, ce qui n'est pas plus mal car depuis le début et sur la plupart de nos modèle, nous arrivons plus facilement à deviner les négatifs, cela est sûrement dû au déséquilibre entre les données positives et négatives de notre jeu d'entraînement.

Enfin, nous avons donc les étapes de pré-traitement suivantes :
- Retirer les liens
- Retirer les mentions
- Retirer les mots de faible sens
- Appliquer une lemmatisation
- Calculer un score avec TF-IDF
Nous avons systématiquement essayer de réduire le nombre d'entraînement sans réussir à faire disparaître l'overfitting, par contre nous avons essayer d'augmenter le nombre pour voir si les résultats étaient meilleurs et il en est sorti qu'au delà de 15 itérations, les résultats ont tendances à baisser, probablement dû à un entraînement trop spécialisé sur les données d'entraînement. Mais en-dessous de 10 itérations, le modèle ne semble pas suffisamment entraîné. Il est cependant difficile de donner un nombre idéal d'itérations entre 10 et 15 car, à cause de l'aspect aléatoire de l'entraînement, nous avons observé des résultats légèrement variables et de façon difficilement prévisible, mais dans cet intervalle, les variations sont de toute façon très faibles. Ces résultats peuvent être observés dans @best_vector_machine.


= Modèle KNN

Pour le modèle KNN, on applique les étapes de prétraitement usuelles (retirer liens, mentions, ect..., ), retirer la casse, et TF-IDF. On obtient les résultats suivant sur les données de test :

#figure(
  image("images/best_knn.png", width: 80%)
)

Dans ce contexte, ce modèle n'est pas très efficace. On peut voir que si le modèle prédit qu'un tweet est scientifique, il y a en réalité presque 50% de chances qu'il ne le soit pas, signifiant que sa prédiction n'a pour ainsi dire aucune valeur. Ses prédictions de tweets non scientifiques sont cependant plutôt fiables.

Étonnamment, pour ce modèle, la lemmatisation a tendance à avoir un impact légèrement négatif sur la qualité de la prédiction. Nous avons comparé les tweets où les réponses étaient différentes, mais nous n'avons pas particulièrement vu de signe distinctif.


= Prédiction multi-classes

Enfin, nous avons implémenté de la prédiction multi-classes. Les deux cas d'étude sont assez particulier, car les classes ne sont pas mutuellement exclusives, bien au contraire : parmi les tweet scientifiques, plus de 30% sont dans les trois catégories `claim`, `affirmation` et `context`.

#figure(
  image("images/representation_scientific.png", width: 50%)
)

Nous avons utilisé le modèle KNN pour la prédiction multi-classes. Les matrices de confusions ne sont pas particulièrement significatives : le modèle est plutôt mauvais. La taille du jeu de donnée étant trop petite, le modèle est constant : il prédit que presque tous les tweets, sinon tous, sont (ou ne sont pas) dans la classe en question, car cela est le meilleur résultat qu'il puisse faire.