#import "@preview/cetz:0.4.2"
#import "@preview/cetz-plot:0.1.3"
#import "@preview/suiji:0.5.1"


#let transition-display(threshold, body) = t => {
  (if threshold <= t {it => it} else {hide})(body)
}


#let slide(
  body
) = context page(
  margin: 0pt,
  flipped: true,
  paper: "a6",
  {
    place(
      top + center,
      block(
        width: 100%,
        height: 20pt,
        clip: true,
        fill: gradient.linear(blue, purple)
      )
    )

    place(
      bottom + center,
      block(
        width: 100%,
        height: 20pt,
        clip: true,
        fill: gradient.linear(blue, purple),
        place(right + horizon, dx: -1em, text(weight: "bold", size: 1.2em, fill: white, counter(page).display("1 / 1", both: true)))
      )
    )

    place(
      left + horizon,
      block(
        width: 100%,
        inset: (x: 20pt),
        body
      )
    )
  }
)

#let index-to-board(x, y) = {
  return (0.5 * calc.sqrt(3.) * (x - y), -0.5 * (x + y))
}

#let hex-board(
  size,
  data,
  canvas-length: 28.35pt,
  edges: true,
  body: {}
) = {
  assert(data.len() == size * size)

  cetz.canvas(length: canvas-length, {
    import cetz.draw: *
    import cetz.vector

    let X = (+0.5*calc.sqrt(3.), -0.5)
    let Y = (-0.5*calc.sqrt(3.), -0.5)

    

    for y in range(size){
      for x in range(size){
        polygon(
          index-to-board(x, y), 6, radius: calc.sqrt(3) / 3
        )

        let owner = data.at(size * y + x)
        let color = if owner == 1 {blue} else {red}
        if owner != 0{
          circle(index-to-board(x, y), radius: 0.35, fill: gradient.radial(color.lighten(20%), color, color.darken(20%), ), stroke: none)
        }
      }
    }

    // Edges
    if (edges){
      line(
        index-to-board(-0.5, -0.5),
        ..range(size).map(
          i => (
            index-to-board(-1/3 + i, -2/3),
            index-to-board(+1/3 + i, -1/3)
          )
        ).sum(),
        stroke: blue + 5pt
      )

      line(
        index-to-board(-0.5, -0.5),
        ..range(size).map(
          i => (
            index-to-board(-2/3, -1/3 + i),
            index-to-board(-1/3, +1/3 + i)
          )
        ).sum(),
        stroke: red + 5pt
      )


      line(
        index-to-board(size - 0.5, size - 0.5),
        ..range(size).map(
          i => (
            index-to-board(size - 1 - (-1/3 + i), size - 1/3),
            index-to-board(size - 1 - (+1/3 + i), size - 2/3)
          )
        ).sum(),
        stroke: blue + 5pt
      )

      line(
        index-to-board(size - 0.5, size - 0.5),
        ..range(size).map(
          i => (
            index-to-board(size - 1/3, size - 1 - (-1/3 + i)),
            index-to-board(size - 2/3, size - 1 - (+1/3 + i))
          )
        ).sum(),
        stroke: red + 5pt
      )
    }

    body
  })
}

/*
  Démo
  Architecture
  Structures de données
  Aspect combinatoire
  Aspect implémentation
  Quelques stats
*/

#show link: it => {
  underline(text(blue, it))
}

#set text(font: "Yrsa")

#slide[
  = Projet de machine learning
  *Classification de tweets scientifiques*

  - Clément BARBE
  - Clément POTIER
  - Clément SAPÉRÈS
  - Ferdinand SOUCHET
  - Yanis BOUROUH
]

#slide[
  == Introduction

  #grid(
    columns: (1fr, 1fr),
    align: top,
    image("images/representation_overall.png"),
    image("images/representation_scientific.png")
  )
]

#slide[
  == Prétraitements implémentés

  - Suppression des hashtags, mentions, émojis, liens, ...
  - Retirer les "stopwords"
  - Ignorer la casse (tout en minuscule)
  - Lemmatisation
  - TF-IDF
  - N-Grammes
]

#slide[
  == Matrice de confusion

  #figure(
    image("images/baseline_gaussian_test.png", width: 70%)
  )
]

#slide[
  == Classification des tweets scientifiques

  - Gaussian
  - Random forest
  - KNN
  - Vector machine
  
]

#slide[
  === Gaussian

  #figure(
    image("images/gaussian_lowercase.png", width: 80%)
  ) 
]

#slide[
  === Random forest

  #figure(
    image("images/random_forest_train_scores.png", width: 80%)
  ) 
]

#slide[
  === KNN

  #figure(
    image("images/best_knn.png", width: 80%)
  )
]

#slide[
  === Vector machine

  #figure(
    image("images/vector_machine_test_15iter.svg", width: 80%)
  ) 
]

#slide[
  == Classification des types de tweet scientifiques
]

#slide[
  == Contexte scientifique VS référence ou affirmation scientifique


  #grid(
    columns: (1fr, 1fr),
    align: center,
    gutter: 5pt,
    image("images/2_context.png"),
    image("images/2_claim_ref.png"),
    [Contexte scientifique],
    [Affirmation ou référence scientifique]
  )
  
]

#slide[
  == Contexte VS référence VS affirmation scientifique

  #grid(
    columns: (1fr, 1fr, 1fr),
    align: center,
    gutter: 5pt,

    image("images/3_context.png"),
    image("images/3_ref.png"),
    image("images/3_claim.png"),

    [Contexte scientifique],
    [Référence scientifique],
    [Affirmation scientifique]
  )
]