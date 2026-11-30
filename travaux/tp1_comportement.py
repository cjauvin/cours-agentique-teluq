import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="TP1 — le comportement d'un vrai modèle")


@app.cell
def _():
    import hashlib
    import math
    import random
    import time
    import unicodedata
    from collections import Counter

    import marimo as mo
    import torch
    import torch.nn.functional as F

    from agentique.verif import rapport, verifier
    return Counter, F, hashlib, math, mo, random, rapport, time, torch, unicodedata, verifier


@app.cell
def _():
    def nombre(x, chiffres=2):
        """Un nombre à la française, avec une virgule décimale."""
        return f"{x:.{chiffres}f}".replace(".", ",")

    def pourcentage(p):
        """Une probabilité en pourcentage; deux chiffres significatifs pour les petites."""
        if p >= 0.1:
            return f"{nombre(100 * p, 0)} %"
        return f"{100 * p:.2g} %".replace(".", ",")
    return nombre, pourcentage


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # TP1 — le comportement d'un vrai modèle

    Ce travail compte pour **20 %** de la note. L'énoncé complet, la grille
    d'évaluation et les consignes de remise sont sur le
    [site du cours](https://cjauvin.github.io/cours-agentique-teluq/travaux/tp1.html).

    Trois expériences sur Qwen2.5-0.5B, le modèle du laboratoire 3 :

    1. **les jetons** : ce que coûte un texte, et ce que le découpage change à
       la surprise du modèle;
    2. **le contexte** : ce que le modèle gagne à voir plus loin, jusqu'où il
       voit, et ce que ça coûte;
    3. **la variabilité** : pourquoi le même modèle, sur la même question, ne
       donne pas toujours la même réponse, ni la bonne.

    Une quatrième partie en tire les conséquences pour un agent.

    Chaque expérience suit le même ordre : vous écrivez d'abord votre
    **hypothèse**, puis vous écrivez la fonction qui **mesure**, et enfin vous
    **expliquez** le résultat avec les mécanismes des semaines 1 à 3. Pour
    écrire dans une case de réponse, double-cliquez dessus; le texte que vous y
    tapez est enregistré dans ce fichier.

    Vos chiffres seront différents de ceux des autres personnes étudiantes :
    ils dépendent de vos textes, de vos questions et de votre matricule.
    Citez-les tels que votre notebook les affiche; la correction réexécute
    votre notebook.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 0. Vos données

    Remplissez la cellule suivante.

    - `MATRICULE` : votre matricule de la TÉLUQ. Il fixe les tirages au hasard
      de ce travail (les fautes de frappe, les jetons aléatoires,
      l'échantillonnage).
    - `TEXTE` : un texte en français d'**au moins 1 500 mots**, écrit par une
      ou des personnes : un texte du domaine public (sur
      [Wikisource](https://fr.wikisource.org), par exemple), un article ou un
      travail que vous avez écrit. Pas une page de ce cours, ni un texte
      produit par une IA.
    - `TEXTE_FR` et `TEXTE_EN` : **le même contenu** en français et en anglais,
      d'au moins 150 mots chacun. Les sites des gouvernements du Canada et du
      Québec, ou d'organismes internationaux, en offrent beaucoup.
    - `CODE` : au moins 30 lignes de code source, dans le langage de votre
      choix.
    - `QUESTIONS` : **8 questions factuelles** de votre choix, chacune avec sa
      bonne réponse et une réponse **plausible mais fausse** (une erreur qu'une
      personne pourrait faire). Les réponses commencent par une espace. Pas les
      exemples de cet énoncé.
    """)
    return


@app.cell
def _():
    MATRICULE = ""

    TEXTE = """
    """

    TEXTE_FR = """
    """

    TEXTE_EN = """
    """

    CODE = """
    """

    # (question, bonne réponse, réponse plausible mais fausse)
    QUESTIONS = [
        # ("Quelle est la capitale de l'Australie?", " Canberra", " Sydney"),
    ]
    return CODE, MATRICULE, QUESTIONS, TEXTE, TEXTE_EN, TEXTE_FR


@app.cell(hide_code=True)
def _(CODE, hashlib, MATRICULE, QUESTIONS, rapport, TEXTE, TEXTE_EN, TEXTE_FR, verifier):
    _verifs = [
        verifier("un matricule", lambda: MATRICULE.strip() != ""),
        verifier(f"TEXTE : au moins 1 500 mots ({len(TEXTE.split())})", lambda: len(TEXTE.split()) >= 1500),
        verifier(f"TEXTE_FR : au moins 150 mots ({len(TEXTE_FR.split())})", lambda: len(TEXTE_FR.split()) >= 150),
        verifier(f"TEXTE_EN : au moins 150 mots ({len(TEXTE_EN.split())})", lambda: len(TEXTE_EN.split()) >= 150),
        verifier(f"CODE : au moins 30 lignes ({len(CODE.strip().splitlines())})",
                 lambda: len(CODE.strip().splitlines()) >= 30),
        verifier(f"8 questions ({len(QUESTIONS)})",
                 lambda: len(QUESTIONS) == 8 and all(len(q) == 3 for q in QUESTIONS)),
        verifier("les réponses commencent par une espace",
                 lambda: len(QUESTIONS) > 0 and all(b.startswith(" ") and f.startswith(" ") for _, b, f in QUESTIONS)),
    ]
    donnees_ok = all(v.startswith("✅") for v in _verifs)
    # Une graine propre à chaque personne, tirée du matricule.
    graine = int(hashlib.sha256(MATRICULE.strip().encode()).hexdigest()[:8], 16)
    rapport(_verifs, titre="Vos données")
    return donnees_ok, graine


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    La cellule suivante charge Qwen2.5-0.5B, déjà téléchargé au laboratoire 3.
    """)
    return


@app.cell
def _(torch):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    NOM = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(NOM)
    modele = AutoModelForCausalLM.from_pretrained(NOM, dtype=torch.float32)
    modele.eval()
    return modele, tok


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Les jetons

    La fenêtre de contexte, le prix des API et la vitesse de génération se
    comptent en jetons, pas en mots
    ([semaine 3](https://cjauvin.github.io/cours-agentique-teluq/modules/1-predire/s03.html#jetons)).
    Combien de jetons coûtent vos textes?

    **Votre hypothèse.** Avant d'exécuter la cellule suivante, classez vos
    quatre textes (`TEXTE`, `TEXTE_FR`, `TEXTE_EN`, `CODE`) du plus économe au
    moins économe en jetons par mot, et dites pourquoi.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > _Votre hypothèse ici._
    """)
    return


@app.cell(hide_code=True)
def _(CODE, donnees_ok, mo, nombre, TEXTE, TEXTE_EN, TEXTE_FR, tok):
    mo.stop(not donnees_ok, mo.md("_Remplissez d'abord vos données (partie 0)._"))

    def _ligne(nom, texte):
        _n = len(tok(texte.strip()).input_ids)
        _m = len(texte.split())
        return f"| {nom} | {_m} | {_n} | {nombre(_n / _m, 2)} | {nombre(len(texte.strip()) / _n, 2)} |"

    mo.md(
        "| texte | mots | jetons | jetons par mot | caractères par jeton |\n|:--|--:|--:|--:|--:|\n"
        + "\n".join(_ligne(n, t) for n, t in
                    [("TEXTE", TEXTE), ("TEXTE_FR", TEXTE_FR), ("TEXTE_EN", TEXTE_EN), ("CODE", CODE)])
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercice A — `surprises`

    Toute la suite repose sur une seule mesure : la **surprise** du modèle pour
    chaque jeton, $-\log_2 P(\text{jeton} \mid \text{tout ce qui précède})$,
    en bits ([semaine 3](https://cjauvin.github.io/cours-agentique-teluq/modules/1-predire/s03.html#qwen)).

    `surprises(ids)` reçoit une liste de $n$ identifiants de jetons et retourne
    un tenseur de $n - 1$ surprises : l'élément $i$ est la surprise du jeton
    $i + 1$, sachant les jetons $0$ à $i$. Le premier jeton n'a pas de surprise,
    puisque rien ne le précède.

    C'est la `perplexite` du laboratoire 3, sans la moyenne : un seul appel au
    modèle (`modele(torch.tensor([ids])).logits`, sans gradient), un
    `log_softmax`, les bons jetons, puis une conversion des nats en bits.
    """)
    return


@app.cell
def _(F, math, modele, torch):
    def surprises(ids):
        # À compléter
        ...
    return (surprises,)


@app.cell(hide_code=True)
def _(math, modele, rapport, surprises, tok, torch, verifier):
    _ids = tok("Le chat noir qui dormait sur la chaise s'est réveillé.").input_ids
    _hasard = list(range(5000, 5040))

    def _reference(ids):
        _x = torch.tensor([ids])
        with torch.no_grad():
            return float(modele(_x, labels=_x).loss) / math.log(2)

    _verifs = [
        verifier("n - 1 surprises", lambda: len(surprises(_ids)) == len(_ids) - 1),
        verifier("toutes positives ou nulles", lambda: bool((surprises(_ids) >= 0).all())),
        verifier("leur moyenne égale la perte de transformers, en bits",
                 lambda: math.isclose(float(surprises(_ids).mean()), _reference(_ids), rel_tol=1e-3)),
        verifier("une suite répétée est bien moins surprenante la seconde fois",
                 lambda: float(surprises(_hasard + _hasard)[40:].mean()) < float(surprises(_hasard)[1:].mean()) / 4),
    ]
    ok_surprises = all(v.startswith("✅") for v in _verifs)
    rapport(_verifs, titre="Tests — surprises")
    return (ok_surprises,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exercice B — `bits_par_caractere`

    Pour comparer deux façons d'écrire **le même** texte, on ne peut pas
    comparer la surprise moyenne par jeton : les deux versions n'ont pas le même
    nombre de jetons. On divise plutôt la surprise **totale** par le nombre de
    **caractères** du texte.

    `bits_par_caractere(texte)` découpe le texte en jetons, additionne leurs
    surprises et divise par `len(texte)`.
    """)
    return


@app.cell
def _(surprises, tok):
    def bits_par_caractere(texte):
        # À compléter
        ...
    return (bits_par_caractere,)


@app.cell(hide_code=True)
def _(bits_par_caractere, math, ok_surprises, rapport, surprises, tok, verifier):
    _t = "Le chat noir qui dormait sur la chaise s'est réveillé."
    _verifs = [
        verifier("surprise totale divisée par le nombre de caractères",
                 lambda: math.isclose(float(bits_par_caractere(_t)),
                                      float(surprises(tok(_t).input_ids).sum()) / len(_t), rel_tol=1e-4)),
        verifier("une phrase vaut mieux que ses mots mélangés",
                 lambda: bits_par_caractere(_t) < bits_par_caractere("chaise la s'est qui noir réveillé sur chat dormait Le.")),
    ]
    ok_bits = ok_surprises and all(v.startswith("✅") for v in _verifs)
    rapport(_verifs, titre="Tests — bits_par_caractere")
    return (ok_bits,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Expérience — le même texte, écrit autrement

    On prend les 1 500 premiers caractères de votre `TEXTE` et on les récrit de
    quatre façons : en majuscules, sans accents, avec des fautes de frappe (deux
    lettres voisines inversées, dans 5 % des cas, tirées au hasard selon votre
    matricule), et avec une espace entre chaque caractère.

    **Votre hypothèse.** Pour chaque version, le nombre de jetons va-t-il
    monter ou baisser? Et la surprise par caractère? Classez les cinq versions
    de la moins surprenante à la plus surprenante.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > _Votre hypothèse ici._
    """)
    return


@app.cell
def _(graine, random, TEXTE, unicodedata):
    def avec_fautes(texte, taux=0.05, graine=0):
        hasard = random.Random(graine)
        c = list(texte)
        for i in range(len(c) - 1):
            if c[i].isalpha() and c[i + 1].isalpha() and hasard.random() < taux:
                c[i], c[i + 1] = c[i + 1], c[i]
        return "".join(c)

    def sans_accents(texte):
        return "".join(ch for ch in unicodedata.normalize("NFD", texte)
                       if unicodedata.category(ch) != "Mn")

    _base = " ".join(TEXTE.split())[:1500]
    VERSIONS = {
        "normale": _base,
        "MAJUSCULES": _base.upper(),
        "sans accents": sans_accents(_base),
        "fautes de frappe": avec_fautes(_base, graine=graine),
        "e s p a c é e": " ".join(_base),
    }
    return (VERSIONS,)


@app.cell(hide_code=True)
def _(bits_par_caractere, donnees_ok, mo, nombre, ok_bits, surprises, TEXTE_EN, TEXTE_FR, tok, VERSIONS):
    mo.stop(not (donnees_ok and ok_bits), mo.md("_Il faut vos données et les exercices A et B au vert._"))

    def _ligne(nom, texte):
        _ids = tok(texte).input_ids
        _total = float(surprises(_ids).sum())
        return (f"| {nom} | {len(texte)} | {len(_ids)} | {nombre(len(texte) / len(_ids), 2)} | "
                f"{nombre(_total / (len(_ids) - 1), 2)} | {nombre(bits_par_caractere(texte), 2)} | {nombre(_total, 0)} |")

    _entete = ("| version | caractères | jetons | caractères par jeton | bits par jeton | "
               "bits par caractère | bits au total |\n|:--|--:|--:|--:|--:|--:|--:|\n")
    _fr, _en = " ".join(TEXTE_FR.split()), " ".join(TEXTE_EN.split())
    mo.vstack([
        mo.md(_entete + "\n".join(_ligne(n, t) for n, t in VERSIONS.items())),
        mo.md("Et votre texte bilingue :\n\n" + _entete + _ligne("TEXTE_FR", _fr) + "\n" + _ligne("TEXTE_EN", _en)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions.**

    1. Comparez le résultat à votre hypothèse. Pour chaque version, expliquez
       l'écart avec la version normale par le découpage en jetons (BPE) et par
       le corpus d'entraînement du modèle.
    2. Trouvez dans votre tableau une version dont la surprise **par jeton**
       baisse alors que sa surprise **par caractère** monte. Comment est-ce
       possible? Laquelle des deux mesures dit la vérité sur la difficulté du
       texte pour le modèle?
    3. Votre texte bilingue : combien de jetons de plus (en %) coûte la version
       française? Les deux versions disent la même chose : pourquoi le modèle
       n'est-il pas aussi surpris par les deux?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > _Vos réponses ici._
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Le contexte

    Le bigramme ne voyait que le mot précédent; le mini-transformeur du
    laboratoire 3 passait sous son plancher dès qu'on lui donnait 8 jetons de
    contexte. Que gagne un vrai modèle à voir plus loin?

    ### Exercice C — `surprise_par_position`

    Une seule passe sur un long texte donne déjà la réponse. Coupez la liste de
    jetons en blocs consécutifs de `L` jetons (laissez tomber le reste) et
    calculez les surprises de chaque bloc **séparément**. Dans un bloc, le
    jeton à la position $j + 1$ est prédit avec $j + 1$ jetons de contexte, et
    pas plus.

    `surprise_par_position(ids, L)` retourne un tenseur de $L - 1$ valeurs :
    l'élément $j$ est la surprise moyenne, sur tous les blocs, du jeton
    $j + 1$ de chaque bloc.
    """)
    return


@app.cell
def _(surprises, torch):
    def surprise_par_position(ids, L):
        # À compléter
        ...
    return (surprise_par_position,)


@app.cell(hide_code=True)
def _(math, ok_surprises, rapport, surprise_par_position, surprises, tok, torch, verifier):
    _ids = tok("Le chat noir qui dormait sur la chaise s'est réveillé. " * 6).input_ids
    _L = 16
    _blocs = [_ids[i:i + _L] for i in range(0, len(_ids) - _L + 1, _L)]
    _verifs = [
        verifier("L - 1 valeurs", lambda: len(surprise_par_position(_ids, _L)) == _L - 1),
        verifier("la moyenne des surprises des blocs, position par position",
                 lambda: torch.allclose(surprise_par_position(_ids, _L),
                                        torch.stack([surprises(b) for b in _blocs]).mean(0), atol=1e-4)),
        verifier("un seul bloc : ses surprises",
                 lambda: torch.allclose(surprise_par_position(_ids[:_L + 3], _L), surprises(_ids[:_L]), atol=1e-4)),
    ]
    ok_position = ok_surprises and all(v.startswith("✅") for v in _verifs)
    rapport(_verifs, titre="Tests — surprise_par_position")
    return (ok_position,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Expérience — ce que rapporte le contexte

    **Votre hypothèse.** Sur votre `TEXTE`, avec 1 seul jeton de contexte, le
    modèle n'est guère plus qu'un bigramme de jetons : quelle surprise moyenne
    attendez-vous, en bits par jeton? Où la courbe va-t-elle cesser de
    descendre : après 10 jetons, 100, 500?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > _Votre hypothèse ici._
    """)
    return


@app.cell(hide_code=True)
def _(donnees_ok, mo, nombre, ok_position, surprise_par_position, TEXTE, tok):
    mo.stop(not (donnees_ok and ok_position), mo.md("_Il faut vos données et les exercices A et C au vert._"))
    _ids = tok(" ".join(TEXTE.split())).input_ids
    _s = surprise_par_position(_ids, 512)
    TRANCHES = [(1, 1), (2, 4), (5, 16), (17, 64), (65, 256), (257, 511)]
    par_tranche = [float(_s[a - 1:b].mean()) for a, b in TRANCHES]
    mo.md(
        f"{len(_ids) // 512} blocs de 512 jetons.\n\n"
        "| jetons de contexte | surprise moyenne (bits par jeton) |\n|:--|--:|\n"
        + "\n".join(f"| {a} | {nombre(v, 2)} |" if a == b else f"| {a} à {b} | {nombre(v, 2)} |"
                    for (a, b), v in zip(TRANCHES, par_tranche))
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Expérience — jusqu'où le modèle voit-il?

    On tire au hasard 50 jetons (selon votre matricule), une suite qui n'a
    aucun sens, et on la répète deux fois, séparées par $d$ jetons de votre
    `TEXTE`. La seconde copie est-elle moins surprenante que la première, et
    cela dépend-il de la distance $d$? Chaque distance est essayée avec trois
    suites différentes.

    **Votre hypothèse.** Quelle surprise attendez-vous sur la première copie?
    Sur la seconde, quand $d = 0$? Quand $d = 2\,000$?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > _Votre hypothèse ici._
    """)
    return


@app.cell(hide_code=True)
def _(donnees_ok, graine, mo, nombre, ok_surprises, surprises, TEXTE, tok, torch):
    mo.stop(not (donnees_ok and ok_surprises), mo.md("_Il faut vos données et l'exercice A au vert._"))
    _remplissage = tok(" ".join(TEXTE.split())).input_ids
    _g = torch.Generator().manual_seed(graine)
    _lignes = []
    for _d in [0, 200, 1000, 2000]:
        _premiere, _seconde = [], []
        for _ in range(3):
            _r = torch.randint(1000, 30000, (50,), generator=_g).tolist()
            _s = surprises(_r + _remplissage[:_d] + _r)
            _premiere.append(float(_s[:49].mean()))
            _seconde.append(float(_s[-49:].mean()))
        _lignes.append(f"| {_d} | {nombre(sum(_premiere) / 3, 2)} | {nombre(sum(_seconde) / 3, 2)} | "
                       + ", ".join(f"{nombre(v, 2)}" for v in _seconde) + " |")
    mo.md("| distance $d$ (jetons) | 1re copie (bits par jeton) | 2e copie | 2e copie, par essai |\n"
          "|--:|--:|--:|:--|\n" + "\n".join(_lignes))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Expérience — ce que coûte le contexte

    On mesure le temps d'une passe du modèle selon la longueur du texte.
    Fermez les autres applications lourdes pendant la mesure.
    """)
    return


@app.cell(hide_code=True)
def _(donnees_ok, mo, modele, nombre, TEXTE, time, tok, torch):
    mo.stop(not donnees_ok, mo.md("_Remplissez d'abord vos données (partie 0)._"))
    _ids = tok(" ".join(TEXTE.split())).input_ids
    _ids = (_ids * (4096 // len(_ids) + 1))[:4096]
    _lignes = []
    for _n in [256, 512, 1024, 2048, 4096]:
        _x = torch.tensor([_ids[:_n]])
        with torch.no_grad():
            modele(_x)  # une passe d'échauffement
            _t = time.perf_counter()
            modele(_x)
            _dt = time.perf_counter() - _t
        _lignes.append(f"| {_n} | {nombre(_dt, 2)} | {nombre(1000 * _dt / _n, 2)} |")
    mo.md("| jetons | secondes | millisecondes par jeton |\n|--:|--:|--:|\n" + "\n".join(_lignes))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions.**

    1. Comparez la courbe de la surprise à votre hypothèse. Que gagne le modèle
       entre 1 et 16 jetons de contexte, et entre 65 et 511? Reliez ce que vous
       voyez au bigramme (semaine 1) et à l'attention (semaine 3).
    2. Pourquoi la seconde copie d'une suite **aléatoire**, que le modèle n'a
       jamais pu voir à l'entraînement, est-elle presque gratuite? Quel
       mécanisme de la semaine 3 le permet? Que montre l'effet de la distance?
    3. Le temps par jeton est-il constant? L'attention compare chaque jeton à
       tous ceux qui le précèdent : pourquoi le temps ne quadruple-t-il pas
       chaque fois qu'on double la longueur? À partir de votre tableau,
       estimez le temps d'une passe sur 100 000 jetons, et dites ce que votre
       estimation néglige.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > _Vos réponses ici._
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. La variabilité

    On pose une question au modèle en la plaçant dans un petit gabarit de
    questions et de réponses, pour qu'un modèle de base, qui ne fait que
    continuer du texte, continue par une réponse.

    ### Exercice D — `proba_reponse`

    `proba_reponse(invite, reponse)` retourne la probabilité que le modèle
    continue `invite` par `reponse`, jeton après jeton. Découpez séparément
    l'invite et la réponse, mettez les deux listes bout à bout, prenez les
    surprises des seuls jetons de la réponse, et convertissez leur somme en
    probabilité.
    """)
    return


@app.cell
def _():
    GABARIT = (
        "Question : Quelle est la capitale de la France?\nRéponse : Paris\n\n"
        "Question : {question}\nRéponse :"
    )
    return (GABARIT,)


@app.cell
def _(surprises, tok):
    def proba_reponse(invite, reponse):
        # À compléter
        ...
    return (proba_reponse,)


@app.cell(hide_code=True)
def _(F, GABARIT, math, modele, ok_surprises, proba_reponse, rapport, tok, torch, verifier):
    _q = GABARIT.format(question="Qui a écrit Les Misérables?")

    def _reference(invite, reponse):
        _i, _r = tok(invite).input_ids, tok(reponse).input_ids
        with torch.no_grad():
            _lp = F.log_softmax(modele(torch.tensor([_i + _r])).logits[0], -1)
        return math.exp(sum(float(_lp[len(_i) - 1 + k, j]) for k, j in enumerate(_r)))

    _verifs = [
        verifier("une probabilité, entre 0 et 1", lambda: 0 < proba_reponse(_q, " Victor Hugo") < 1),
        verifier("la probabilité de toute la réponse",
                 lambda: math.isclose(float(proba_reponse(_q, " Victor Hugo")), _reference(_q, " Victor Hugo"), rel_tol=1e-3)),
        verifier("deux réponses différentes ne dépassent pas 1 ensemble",
                 lambda: proba_reponse(_q, " Victor Hugo") + proba_reponse(_q, " Émile Zola") <= 1),
    ]
    ok_proba = ok_surprises and all(v.startswith("✅") for v in _verifs)
    rapport(_verifs, titre="Tests — proba_reponse")
    return (ok_proba,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Expérience — plausible ou vrai?

    **Votre hypothèse.** Pour lesquelles de vos 8 questions le modèle
    préférera-t-il la réponse fausse? Pourquoi celles-là?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > _Votre hypothèse ici._
    """)
    return


@app.cell(hide_code=True)
def _(donnees_ok, GABARIT, mo, ok_proba, pourcentage, proba_reponse, QUESTIONS):
    mo.stop(not (donnees_ok and ok_proba), mo.md("_Il faut vos données et les exercices A et D au vert._"))
    probas = [(proba_reponse(GABARIT.format(question=q), b), proba_reponse(GABARIT.format(question=q), f))
              for q, b, f in QUESTIONS]
    mo.md(
        "| # | question | P(bonne) | P(fausse) | le modèle préfère |\n|--:|:--|--:|--:|:--|\n"
        + "\n".join(f"| {i} | {q} | {pourcentage(pb)} | {pourcentage(pf)} | {'la bonne' if pb > pf else '**la fausse**'} |"
                    for i, ((q, _b, _f), (pb, pf)) in enumerate(zip(QUESTIONS, probas)))
    )
    return (probas,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Expérience — la même question, 50 fois

    On génère maintenant 50 réponses à deux de vos questions, à quatre
    températures : 0 (le décodage glouton de la
    [semaine 1](https://cjauvin.github.io/cours-agentique-teluq/modules/1-predire/s01.html#decodage)),
    0,7, 1 et 1,5. La cellule choisit la question où la bonne réponse est la
    plus probable, et celle où la réponse fausse l'emporte le plus nettement
    sur la bonne. Le tirage est fixé par votre matricule.

    **Votre hypothèse.** À la température 1, sur 50 réponses, combien de bonnes
    réponses attendez-vous pour chacune des deux questions? Servez-vous du
    tableau précédent.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > _Votre hypothèse ici._
    """)
    return


@app.cell
def _(modele, tok, torch):
    def echantillonner(invite, temperature, n=50, graine=0):
        """n continuations de l'invite, chacune coupée à la fin de sa première ligne."""
        x = tok(invite, return_tensors="pt")
        options = {"do_sample": False} if temperature == 0 else {
            "do_sample": True, "temperature": temperature, "top_k": 0, "top_p": 1.0}
        torch.manual_seed(graine)
        with torch.no_grad():
            sorties = modele.generate(
                x.input_ids.repeat(n, 1), attention_mask=x.attention_mask.repeat(n, 1),
                max_new_tokens=12, pad_token_id=tok.eos_token_id, **options)
        return [tok.decode(s[x.input_ids.shape[1]:], skip_special_tokens=True).split("\n")[0]
                for s in sorties]
    return (echantillonner,)


@app.cell(hide_code=True)
def _(Counter, donnees_ok, echantillonner, GABARIT, graine, mo, nombre, ok_proba, pourcentage, probas, QUESTIONS):
    mo.stop(not (donnees_ok and ok_proba), mo.md("_Il faut vos données et les exercices A et D au vert._"))
    _facile = max(range(8), key=lambda i: probas[i][0])
    _piege = min((i for i in range(8) if i != _facile),
                 key=lambda i: probas[i][0] / max(probas[i][1], 1e-30))
    _blocs = []
    for _i in [_facile, _piege]:
        _q, _b, _f = QUESTIONS[_i]
        _lignes = []
        for _T in [0, 0.7, 1.0, 1.5]:
            _reps = [r.strip() for r in echantillonner(GABARIT.format(question=_q), _T, graine=graine + _i)]
            _c = Counter(_reps)
            _bonnes = sum(r.startswith(_b.strip()) for r in _reps)
            _fausses = sum(r.startswith(_f.strip()) for r in _reps)
            _freq = ", ".join(f"« {r} » ({k})" for r, k in _c.most_common(3))
            _lignes.append(f"| {nombre(_T, 1) if _T else 0} | {_bonnes} | {_fausses} | {len(_c)} | {_freq} |")
        _blocs.append(mo.md(
            f"**Question {_i}** : {_q} (bonne : « {_b.strip()} », P = {pourcentage(probas[_i][0])}; "
            f"fausse : « {_f.strip()} », P = {pourcentage(probas[_i][1])})\n\n"
            "| température | bonnes | fausses | réponses distinctes | les plus fréquentes |\n"
            "|--:|--:|--:|--:|:--|\n" + "\n".join(_lignes)))
    mo.vstack(_blocs)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Questions.**

    1. Pour les questions où le modèle préfère la réponse fausse, qu'ont en
       commun les réponses fausses que vous aviez choisies? Expliquez cette
       préférence par la façon dont le modèle a été entraîné.
    2. À la température 1, le nombre de bonnes réponses sur 50 correspond-il à
       la probabilité du tableau précédent? Pourquoi devrait-il y
       correspondre? Quel écart est normal avec seulement 50 tirages?
    3. Au décodage glouton, le modèle donne toujours la même réponse. Est-ce
       une garantie qu'elle soit bonne? Que se passe-t-il à 1,5, et pourquoi?
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > _Vos réponses ici._
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Les limites, pour un agent

    Un agent repose sur un modèle comme celui-ci, en beaucoup plus gros et
    adapté pour suivre des consignes (module 2). Il lit des fichiers, des
    résultats d'outils, des pages web, et il écrit du code, des commandes, des
    réponses.

    1. Tirez de vos mesures **trois conséquences** pour un tel agent. Pour
       chacune, citez le chiffre de votre notebook sur lequel elle s'appuie,
       expliquez le mécanisme en cause, et proposez une façon de limiter le
       problème.
    2. Vos propres mesures ont des limites. Nommez-en deux (taille des
       échantillons, choix des textes ou des questions, taille du modèle…) et
       dites comment elles pourraient changer vos conclusions.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > _Vos réponses ici._
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Déclaration de l'usage de l'IA

    L'aide d'un outil d'IA est permise pour le code, à condition de la
    déclarer ici : quel outil, pour quelles fonctions ou cellules, et ce que
    vous avez vérifié ou corrigé vous-même. Si vous n'en avez utilisé aucun,
    écrivez-le. Les hypothèses et les réponses écrites doivent être les
    vôtres, rédigées sans IA.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    > _Votre déclaration ici._
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Remise

    Exportez le notebook en HTML, depuis la racine du dépôt. L'exportation
    réexécute tout le notebook, du début à la fin (quelques minutes) :

    ```bash
    uv run marimo export html travaux/tp1_comportement.py -o tp1.html
    ```

    Remettez **les deux fichiers**, `tp1_comportement.py` et `tp1.html`, dans
    l'environnement d'apprentissage.
    """)
    return


if __name__ == "__main__":
    app.run()
