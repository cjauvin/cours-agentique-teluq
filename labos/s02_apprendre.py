import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Semaine 2 — apprendre à prédire")


@app.cell
def _():
    import math
    from collections import Counter, defaultdict

    import marimo as mo
    import numpy as np

    from agentique.verif import rapport, verifier
    from agentique.viz import courbe_perte, nuage
    return Counter, courbe_perte, defaultdict, math, mo, np, nuage, rapport, verifier


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Laboratoire 2 — apprendre à prédire

    Dans la page de la semaine, le bigramme neuronal s'entraînait tout seul :
    la fonction `entrainer` vous était donnée. Ici, vous en écrivez les
    morceaux vous-même. Trois parties :

    1. écrire le softmax et l'entropie croisée, en NumPy;
    2. écrire le gradient $p - y$ et la descente de gradient, puis entraîner le
       bigramme neuronal;
    3. mesurer l'effet de la dimension $d$ et du taux d'apprentissage, et
       observer les plongements appris.
    """)
    return


@app.cell
def _(Counter, defaultdict, math, np):
    CORPUS = """
    le chat dort sur le tapis . le chien dort sur le canapé .
    le chat mange la souris . le chien mange le repas du chat .
    la souris dort dans le trou . le chat regarde le chien .
    le chien regarde la souris . la souris regarde le fromage .
    la souris mange le fromage . le chat dort dans le panier .
    le chien court dans le jardin . le chat court après la souris .
    la souris court dans le trou . le chien dort dans le jardin .
    le chat mange le fromage du chien . la souris dort sur le tapis .
    """
    jetons = ["."] + CORPUS.split()
    vocabulaire = sorted(set(jetons))
    index = {m: i for i, m in enumerate(vocabulaire)}
    x = np.array([index[m] for m in jetons[:-1]])  # le mot précédent
    y = np.array([index[m] for m in jetons[1:]])   # le mot à prédire
    V, N = len(vocabulaire), len(x)

    # Le plancher : l'entropie croisée du bigramme par comptage (semaine 1)
    _comptes = defaultdict(Counter)
    for _a, _b in zip(jetons, jetons[1:]):
        _comptes[_a][_b] += 1
    plancher = -sum(
        math.log2(_comptes[_a][_b] / sum(_comptes[_a].values()))
        for _a, _b in zip(jetons, jetons[1:])
    ) / N
    return N, V, plancher, vocabulaire, x, y


@app.cell(hide_code=True)
def _(N, V, mo, plancher):
    _plancher = f"{plancher:.2f}".replace(".", ",")
    mo.md(rf"""
    Les données sont celles de la page : le corpus de la semaine 1, avec
    $V = {V}$ mots et $N = {N}$ exemples. Le tableau `x` contient l'indice du
    mot précédent, `y` celui du mot à prédire. Le plancher, l'entropie croisée
    du bigramme par comptage, vaut **{_plancher} bits** : aucun bigramme,
    neuronal ou non, ne peut faire mieux sur ce corpus.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Exercice — le softmax et l'entropie croisée

    `softmax(z)` reçoit une matrice de logits, une ligne par exemple et une
    colonne par mot du vocabulaire, et rend la matrice des probabilités de
    même forme, ligne par ligne :

    $$\mathrm{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

    Attention : $e^{1000}$ dépasse la capacité d'un nombre à virgule flottante.
    Retranchez d'abord à chaque ligne son plus grand logit; la page de la
    semaine a montré que cela ne change pas les probabilités.

    `entropie_croisee(z, y)` rend la perte moyenne, en bits : la moyenne, sur
    les exemples, de $-\log_2 P(y_t \mid x_t)$, où $P(y_t \mid x_t)$ est la
    probabilité que le softmax de la ligne $t$ donne au bon mot $y_t$.
    """)
    return


@app.cell
def _(np):
    def softmax(z):
        # À compléter
        ...

    def entropie_croisee(z, y):
        # À compléter
        ...
    return entropie_croisee, softmax


@app.cell(hide_code=True)
def _(entropie_croisee, math, np, rapport, softmax, verifier):
    _z = np.array([[0.0, math.log(3)], [2.0, 2.0]])
    rapport([
        verifier("softmax garde la forme des logits",
                 lambda: softmax(np.zeros((4, 7))).shape == (4, 7)),
        verifier("chaque ligne somme à 1",
                 lambda: np.allclose(softmax(np.random.default_rng(0).normal(size=(5, 9))).sum(axis=1), 1)),
        verifier("softmax([0, ln 3]) = [0,25, 0,75]",
                 lambda: np.allclose(softmax(_z)[0], [0.25, 0.75])),
        verifier("ajouter une constante ne change rien",
                 lambda: np.allclose(softmax(_z + 5), softmax(_z))),
        verifier("pas de débordement avec de grands logits",
                 lambda: np.allclose(softmax(np.array([[1000.0, 1000.0]])), 0.5)),
        verifier("des logits tous nuls donnent une perte de log₂ V bits",
                 lambda: math.isclose(entropie_croisee(np.zeros((6, 8)), np.arange(6)), 3.0)),
        verifier("une prédiction presque certaine donne une perte presque nulle",
                 lambda: entropie_croisee(np.array([[20.0, 0.0, 0.0]]), np.array([0])) < 1e-6),
        verifier("la perte est la moyenne des surprises",
                 lambda: math.isclose(entropie_croisee(_z, np.array([1, 0])),
                                      (-math.log2(0.75) + 1) / 2)),
    ], titre="Tests — softmax et entropie croisée")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Exercice — la descente de gradient

    Le bigramme neuronal a trois paramètres : la matrice des plongements $E$
    (une ligne par mot), la matrice de sortie $W$ et le biais $b$. Pour chaque
    exemple, il lit la ligne du mot précédent, puis calcule les logits :

    $$h = E_{x_t}, \qquad z = h\,W + b, \qquad p = \mathrm{softmax}(z)$$

    **`gradients(E, W, b, x, y)`** rend les trois gradients `(gE, gW, gb)`, de
    mêmes formes que `E`, `W` et `b`. La rétropropagation part du gradient par
    rapport aux logits, $p - y$ : la distribution prédite moins la bonne
    réponse (1 pour le bon mot, 0 pour les autres), divisée par $N$ puisque la
    perte est une moyenne. Ensuite :

    - `gW = h.T @ g` et `gb = g.sum(axis=0)`, où `g` est la matrice des $p - y$;
    - le gradient par rapport à $h$ est `g @ W.T`, une ligne par exemple; chaque
      ligne revient au plongement du mot précédent de cet exemple. Un même mot
      apparaît plusieurs fois dans `x` : ses contributions s'additionnent, ce
      que fait `np.add.at(gE, x, gh)`.

    (Le gradient $p - y$ est celui de la perte mesurée avec le logarithme
    naturel. En bits, il faudrait le diviser par $\ln 2$, ce qui revient
    seulement à changer le taux d'apprentissage. Nous gardons $p - y$, comme la
    page.)

    **`entrainer(d, pas, taux, graine=0)`** tire $E$ et $W$ au hasard (loi
    normale d'écart type 0,1), met $b$ à zéro, puis répète `pas` fois : calculer
    la perte (votre `entropie_croisee`), calculer les gradients, faire un petit
    pas dans la direction opposée (`E -= taux * gE`, et de même pour $W$ et $b$).
    Elle rend `(E, W, b, pertes)`, où `pertes` est la liste des pertes, une par
    pas.
    """)
    return


@app.cell
def _(N, V, entropie_croisee, np, softmax, x, y):
    def gradients(E, W, b, x, y):
        # À compléter
        ...

    def entrainer(d, pas, taux, graine=0):
        rng = np.random.default_rng(graine)
        E = rng.normal(0, 0.1, (V, d))
        W = rng.normal(0, 0.1, (d, V))
        b = np.zeros(V)
        pertes = []
        # À compléter : la boucle d'entraînement
        return E, W, b, pertes
    return entrainer, gradients


@app.cell(hide_code=True)
def _(V, entrainer, entropie_croisee, gradients, math, np, plancher, rapport, verifier, vocabulaire, x, y):
    _rng = np.random.default_rng(1)
    _E, _W, _b = _rng.normal(0, 0.5, (V, 3)), _rng.normal(0, 0.5, (3, V)), _rng.normal(0, 0.5, V)

    def _perte_nats(E, W, b):
        return entropie_croisee(E[x] @ W + b, y) * math.log(2)

    def _numerique(nom, i):
        # Dérivée par différence finie, pour une seule case du paramètre `nom`
        params = {"E": _E.copy(), "W": _W.copy(), "b": _b.copy()}
        eps = 1e-5
        params[nom][i] += eps
        haut = _perte_nats(**params)
        params[nom][i] -= 2 * eps
        bas = _perte_nats(**params)
        return (haut - bas) / (2 * eps)

    def _concorde(nom, k, i):
        return abs(gradients(_E, _W, _b, x, y)[k][i] - _numerique(nom, i)) < 1e-6

    def _entraine():
        return entrainer(2, 300, 2.0)

    rapport([
        verifier("les gradients ont les formes de E, W et b",
                 lambda: [g.shape for g in gradients(_E, _W, _b, x, y)] == [_E.shape, _W.shape, _b.shape]),
        verifier("les gradients du biais somment à 0 (chaque ligne de p − y aussi)",
                 lambda: abs(gradients(_E, _W, _b, x, y)[2].sum()) < 1e-9),
        verifier("gW concorde avec une dérivée numérique",
                 lambda: _concorde("W", 1, (2, 5))),
        verifier("gb concorde avec une dérivée numérique",
                 lambda: _concorde("b", 2, 4)),
        verifier("gE concorde avec une dérivée numérique (mot fréquent : « le »)",
                 lambda: _concorde("E", 0, (vocabulaire.index("le"), 1))),
        verifier("entrainer rend une perte par pas",
                 lambda: len(_entraine()[3]) == 300),
        verifier("la perte de départ est d'environ log₂ V bits",
                 lambda: abs(_entraine()[3][0] - math.log2(V)) < 0.1),
        verifier("la perte descend",
                 lambda: _entraine()[3][-1] < _entraine()[3][0] - 1),
        verifier("après 300 pas (d = 2, taux 2), la perte est à moins de 0,3 bit du plancher",
                 lambda: _entraine()[3][-1] < plancher + 0.3),
    ], titre="Tests — gradients et entraînement")
    return


@app.cell(hide_code=True)
def _(courbe_perte, entrainer, math, mo, np, plancher, V):
    def _pret():
        try:
            return len(entrainer(2, 2, 1.0)[3]) == 2
        except Exception:
            return False

    mo.stop(not _pret(), mo.md("*La courbe apparaîtra quand `entrainer` fonctionnera.*"))
    _pertes = entrainer(2, 300, 2.0)[3]
    mo.vstack([
        mo.md("**Votre entraînement** (d = 2, taux 2, 300 pas) :"),
        courbe_perte([p for p in _pertes if np.isfinite(p)], plancher, math.ceil(math.log2(V))),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Expérience — la dimension, le taux d'apprentissage et les plongements

    Le tableau suivant entraîne votre bigramme 300 pas pour chaque dimension $d$
    et chaque taux d'apprentissage, et donne la perte finale, en bits. « diverge »
    signifie que la perte est devenue infinie : chaque pas a dépassé la vallée au
    lieu d'y descendre.
    """)
    return


@app.cell(hide_code=True)
def _(entrainer, mo, np, plancher):
    def _pret():
        try:
            return len(entrainer(2, 2, 1.0)[3]) == 2
        except Exception:
            return False

    mo.stop(not _pret(), mo.md("*Le tableau apparaîtra quand `entrainer` fonctionnera.*"))
    TAUX = [0.1, 0.5, 1, 2, 5, 10]
    _lignes = []
    with np.errstate(all="ignore"):
        for _d in [1, 2, 3, 4, 8]:
            _ligne = {"d": _d}
            for _t in TAUX:
                _p = entrainer(_d, 300, _t)[3]
                _ligne[f"taux {str(_t).replace('.', ',')}"] = (f"{_p[-1]:.2f}".replace(".", ",") if _p and np.isfinite(_p[-1])
                                        else "diverge")
            _lignes.append(_ligne)
    mo.vstack([
        mo.ui.table(_lignes, selection=None, pagination=False),
        mo.md(f"Plancher : **{plancher:.2f} bits**.".replace(".", ",", 1)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Observez maintenant les plongements que votre entraînement a appris. Au-delà
    de 2 dimensions, on projette sur les deux directions où les points s'étalent
    le plus.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    dimension = mo.ui.slider(steps=[1, 2, 3, 4, 8], value=2, label="Dimension d", show_value=True)
    n_pas = mo.ui.slider(0, 500, step=10, value=300, label="Pas d'entraînement", show_value=True)
    mo.vstack([dimension, n_pas])
    return dimension, n_pas


@app.cell(hide_code=True)
def _(dimension, entrainer, mo, n_pas, np, nuage, vocabulaire):
    def _pret():
        try:
            return len(entrainer(2, 2, 1.0)[3]) == 2
        except Exception:
            return False

    mo.stop(not _pret(), mo.md("*Les plongements apparaîtront quand `entrainer` fonctionnera.*"))

    def _plan(M):
        if M.shape[1] == 1:
            return np.hstack([M, np.zeros_like(M)])
        centre = M - M.mean(axis=0)
        return centre @ np.linalg.svd(centre, full_matrices=False)[2][:2].T

    _E = entrainer(dimension.value, n_pas.value, 2.0)[0]
    nuage(_plan(_E), vocabulaire, 520, 320)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Questions

    Notez vos réponses dans votre carnet de laboratoire.

    1. Avec $d = 1$, la perte plafonne au-dessus du plancher, quel que soit le
       taux. Pourquoi un seul nombre par mot ne suffit-il pas?
    2. Avec $d = 8$, la perte passe-t-elle sous le plancher? Pourquoi est-ce
       impossible, même avec beaucoup plus de dimensions et de pas?
    3. Quel taux d'apprentissage donne la plus petite perte après 300 pas? Que
       se passe-t-il avec un taux trop petit, puis trop grand? Faites le lien
       avec la vallée de la page.
    4. Dans le nuage des plongements, quels mots se regroupent? Expliquez ces
       groupes par le mot qui **suit** chaque mot dans le corpus.
    5. Ajoutez au corpus la phrase « le lapin dort sur le tapis . », et une
       seule. Où atterrit le plongement de « lapin »? Qu'est-ce que le réseau a
       généralisé à partir d'un seul exemple, et qu'est-ce que le bigramme par
       comptage aurait appris?
    """)
    return


if __name__ == "__main__":
    app.run()
