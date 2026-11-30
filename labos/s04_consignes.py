import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Semaine 4 — des exemples aux consignes")


@app.cell
def _():
    import math
    import random
    import time

    import marimo as mo
    import torch
    import torch.nn as nn

    from agentique.consignes import PAIRES, TESTS
    from agentique.verif import rapport, verifier
    from agentique.viz import courbe_perte
    return PAIRES, TESTS, courbe_perte, math, mo, nn, random, rapport, time, torch, verifier


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Laboratoire 4 — des exemples aux consignes

    Cinq parties :

    1. écrire à la main le gabarit de conversation de Qwen;
    2. comparer le modèle de base et le modèle instruit sur vos propres
       consignes;
    3. préparer un exemple de réglage fin, avec une perte calculée sur la seule
       réponse;
    4. écrire une couche LoRA;
    5. faire de Qwen2.5-0.5B, le modèle de base, un petit assistant, avec 40
       exemples et une minute de calcul.

    La partie 2 télécharge Qwen2.5-0.5B-Instruct à la première exécution
    (environ 1 Go). Le laboratoire garde jusqu'à trois modèles en mémoire :
    prévoyez 6 Go de mémoire vive.
    """)
    return


@app.cell
def _(torch):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    BASE, INSTRUIT = "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    base.eval()
    DEBUT, FIN = "<|im_start|>", "<|im_end|>"
    FIN_ID = tok.convert_tokens_to_ids(FIN)
    FDT_ID = tok.convert_tokens_to_ids("<|endoftext|>")
    return AutoModelForCausalLM, BASE, DEBUT, FDT_ID, FIN, FIN_ID, INSTRUIT, base, tok


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Exercice — `gabarit`

    `gabarit(messages, reponse_a_suivre=True)` reçoit une liste de messages
    `{"role": ..., "content": ...}` et retourne le texte que le modèle voit
    vraiment. Chaque message devient :

    ```
    <|im_start|>rôle
    contenu<|im_end|>
    ```

    suivi d'un saut de ligne. Si `reponse_a_suivre` est vrai, ajoutez à la fin
    le début d'un message de l'assistant, `<|im_start|>assistant` et un saut
    de ligne : c'est là que le modèle continuera. Utilisez les constantes
    `DEBUT` et `FIN`.
    """)
    return


@app.cell
def _(DEBUT, FIN):
    def gabarit(messages, reponse_a_suivre=True):
        # À compléter
        ...
    return (gabarit,)


@app.cell(hide_code=True)
def _(DEBUT, FIN_ID, gabarit, rapport, tok, verifier):
    _conv = [
        {"role": "system", "content": "Tu es un assistant utile."},
        {"role": "user", "content": "Quelle est la capitale du Canada?"},
        {"role": "assistant", "content": "Ottawa."},
        {"role": "user", "content": "Et celle de l'Australie?"},
    ]
    rapport([
        verifier("identique au gabarit officiel de Qwen",
                 lambda: gabarit(_conv) == tok.apply_chat_template(_conv, tokenize=False, add_generation_prompt=True)),
        verifier("sans début de réponse si reponse_a_suivre=False",
                 lambda: gabarit(_conv, False) == tok.apply_chat_template(_conv, tokenize=False)),
        verifier("<|im_start|> et <|im_end|> sont chacun un seul jeton",
                 lambda: tok(gabarit(_conv[:1], False)).input_ids.count(FIN_ID) == 1
                 and tok(gabarit(_conv[:1], False)).input_ids[0] == tok.convert_tokens_to_ids(DEBUT)),
    ], titre="Tests — gabarit")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Le gabarit officiel de Qwen ajoute un message système par défaut
    (« You are Qwen, created by Alibaba Cloud… ») quand la conversation n'en a
    pas. Votre fonction, elle, n'ajoute rien : c'est celle-là que nous
    utiliserons dans la suite.

    ## 2. Expérience — base ou instruit?

    Écrivez une consigne. La cellule suivante la donne de trois façons, en
    décodage glouton : au modèle de base, telle quelle; au modèle de base, dans
    le gabarit; au modèle instruit, dans le gabarit.
    """)
    return


@app.cell
def _(AutoModelForCausalLM, INSTRUIT, torch):
    # En bfloat16 pour économiser la mémoire : on ne fait que générer avec lui.
    instruit = AutoModelForCausalLM.from_pretrained(INSTRUIT, dtype=torch.bfloat16)
    instruit.eval()
    return (instruit,)


@app.cell
def _(mo):
    consigne = mo.ui.text_area(value="Explique en deux phrases ce qu'est un volcan.",
                               label="Consigne", full_width=True)
    consigne
    return (consigne,)


@app.cell
def _(FDT_ID, FIN_ID, tok, torch):
    def generer(modele, texte, n=60):
        """Décodage glouton; retourne le texte produit et le jeton d'arrêt (ou None)."""
        x = tok(texte, return_tensors="pt")
        with torch.no_grad():
            sortie = modele.generate(**x, max_new_tokens=n, do_sample=False,
                                     pad_token_id=FDT_ID, eos_token_id=[FIN_ID, FDT_ID])
        ids = sortie[0, x.input_ids.shape[1]:].tolist()
        arret = next((tok.decode(i) for i in ids if i in (FIN_ID, FDT_ID)), None)
        return tok.decode([i for i in ids if i not in (FIN_ID, FDT_ID)]), arret
    return (generer,)


@app.cell(hide_code=True)
def _(base, consigne, gabarit, generer, instruit, mo):
    _g = gabarit([{"role": "user", "content": consigne.value}])
    mo.stop(_g is None, mo.md("_Il faut d'abord la fonction `gabarit`._"))

    def _bloc(titre, resultat):
        texte, arret = resultat
        fin = f"s'arrête sur `{arret}`" if arret else "coupé après 60 jetons"
        return mo.md(f"**{titre}** ({fin})\n\n```text\n{texte}\n```")

    mo.vstack([
        _bloc("Base, texte brut", generer(base, consigne.value)),
        _bloc("Base, dans le gabarit", generer(base, _g)),
        _bloc("Instruit, dans le gabarit", generer(instruit, _g)),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Exercice — `exemple_sft`

    Un exemple de réglage fin est une conversation complète. Le modèle ne doit
    pas apprendre à écrire la consigne, seulement la réponse : la perte ne porte
    que sur les jetons de la réponse.

    `exemple_sft(consigne, reponse)` retourne deux listes de même longueur :

    - `ids` : les jetons du gabarit (`gabarit([{"role": "user", "content": consigne}])`),
      puis ceux de la réponse suivie de `FIN`;
    - `cibles` : `-100` pour chaque jeton du gabarit, puis les jetons de la
      réponse et de `FIN`.

    Découpez le gabarit et la réponse **séparément**, puis mettez les listes bout
    à bout. La valeur `-100` dit à PyTorch d'ignorer une position dans la perte.
    Comme dans la semaine 3, c'est `transformers` qui décale les cibles d'une
    position : `cibles[t]` est le jeton que le modèle doit prédire **après** avoir
    lu `ids[:t]`.
    """)
    return


@app.cell
def _(FIN, gabarit, tok):
    def exemple_sft(consigne, reponse):
        # À compléter
        ...
    return (exemple_sft,)


@app.cell(hide_code=True)
def _(FIN_ID, base, exemple_sft, gabarit, rapport, tok, torch, verifier):
    _ids, _cibles = exemple_sft("Quelle est la capitale du Japon?", "Tokyo.") or (None, None)
    _g = gabarit([{"role": "user", "content": "Quelle est la capitale du Japon?"}])
    _n_gabarit = len(tok(_g).input_ids) if _g else 0

    def _perte_reponse():
        with torch.no_grad():
            logits = base(torch.tensor([_ids])).logits[0]
        lp = logits.log_softmax(-1)
        reponse = range(_n_gabarit, len(_ids))
        return -sum(float(lp[t - 1, _ids[t]]) for t in reponse) / len(reponse)

    def _perte_transformers():
        with torch.no_grad():
            return float(base(torch.tensor([_ids]), labels=torch.tensor([_cibles])).loss)

    rapport([
        verifier("deux listes de même longueur", lambda: len(_ids) == len(_cibles)),
        verifier("-100 sur tout le gabarit, et seulement là",
                 lambda: _cibles[:_n_gabarit] == [-100] * _n_gabarit and -100 not in _cibles[_n_gabarit:]),
        verifier("la réponse se termine par <|im_end|>", lambda: _ids[-1] == FIN_ID and _cibles[-1] == FIN_ID),
        verifier("la perte de transformers est celle de la seule réponse",
                 lambda: abs(_perte_transformers() - _perte_reponse()) < 1e-3),
    ], titre="Tests — exemple_sft")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Exercice — la couche `LoRA`

    `LoRA(couche, r, alpha)` enveloppe une couche linéaire `couche` (de
    `couche.in_features` entrées et `couche.out_features` sorties), dont les
    poids restent gelés, et lui ajoute une correction de rang $r$ :

    $$y = W x + \frac{\alpha}{r}\, B A x$$

    - `A` : un `nn.Parameter` de forme $(r, \text{entrées})$, tiré au hasard
      (`torch.randn`) et divisé par $\sqrt{\text{entrées}}$;
    - `B` : un `nn.Parameter` de forme $(\text{sorties}, r)$, rempli de zéros.

    Avec `B` nul, la correction est nulle : au départ, le modèle enveloppé
    calcule exactement la même chose que le modèle d'origine. Dans `forward`,
    `x` a la forme `(..., entrées)` : calculez `x @ A.T @ B.T`, sans jamais
    former la matrice $BA$.
    """)
    return


@app.cell
def _(math, nn, torch):
    class LoRA(nn.Module):
        def __init__(self, couche, r=8, alpha=16):
            super().__init__()
            self.couche = couche
            self.echelle = alpha / r
            # À compléter : self.A et self.B

        def forward(self, x):
            # À compléter
            ...
    return (LoRA,)


@app.cell(hide_code=True)
def _(LoRA, base, rapport, torch, verifier):
    _q = base.model.layers[0].self_attn.q_proj
    _x = torch.randn(2, 5, _q.in_features)

    def _couche():
        torch.manual_seed(0)
        return LoRA(_q, r=8, alpha=16)

    def _apres_reglage():
        c = _couche()
        with torch.no_grad():
            c.B.normal_()
            attendu = _q(_x) + 2.0 * (_x @ c.A.T @ c.B.T)
        return torch.allclose(c(_x), attendu, atol=1e-4)

    rapport([
        verifier("A est (8, 896) et B est (896, 8)",
                 lambda: tuple(_couche().A.shape) == (8, 896) and tuple(_couche().B.shape) == (896, 8)),
        verifier("au départ, exactement la couche d'origine", lambda: torch.equal(_couche()(_x), _q(_x))),
        verifier("ensuite, W x + (alpha / r) B A x", _apres_reglage),
        verifier("14 336 nombres à apprendre", lambda: sum(p.numel() for p in _couche().parameters()
                                                           if p is not _q.weight and p is not _q.bias) == 14_336),
    ], titre="Tests — LoRA")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Expérience — faire un assistant

    On recharge une copie fraîche du modèle de base, on gèle tous ses
    paramètres, et on enveloppe dans votre `LoRA` les quatre matrices de
    l'attention de ses 24 blocs. Puis on l'entraîne sur les 40 paires
    consigne → réponse de `PAIRES`, mises dans le gabarit : 60 pas de descente,
    par lots de 8 exemples. Les 7 consignes de `TESTS` ne font pas partie de
    l'entraînement.

    La case suivante ajoute une seule pièce : une correction apprise de la ligne
    de `<|im_end|>` dans la couche de sortie (896 nombres). Faites l'expérience
    sans elle, puis avec elle. Sur un ordinateur portable récent, l'entraînement
    dure environ une minute.
    """)
    return


@app.cell
def _(mo):
    ligne_fin = mo.ui.checkbox(value=False, label="corriger la ligne de <|im_end|> dans la couche de sortie")
    lancer = mo.ui.run_button(label="Entraîner")
    mo.hstack([ligne_fin, lancer], justify="start")
    return lancer, ligne_fin


@app.cell
def _(nn, torch):
    class SortieFin(nn.Module):
        """La couche de sortie, plus une correction apprise de la seule ligne du jeton i."""

        def __init__(self, sortie, i):
            super().__init__()
            self.sortie, self.i = sortie, i
            self.delta = nn.Parameter(torch.zeros(sortie.in_features))

        def forward(self, h):
            z = self.sortie(h)
            ligne = z[..., self.i:self.i + 1] + (h @ self.delta)[..., None]
            return torch.cat([z[..., :self.i], ligne, z[..., self.i + 1:]], -1)
    return (SortieFin,)


@app.cell
def _(FDT_ID, FIN_ID, TESTS, gabarit, tok, torch):
    def tester(modele):
        """Les réponses glouton aux consignes de test, et si elles s'arrêtent sur <|im_end|>."""
        resultats = []
        for c in TESTS:
            x = tok(gabarit([{"role": "user", "content": c}]), return_tensors="pt")
            with torch.no_grad():
                s = modele.generate(**x, max_new_tokens=30, do_sample=False,
                                    eos_token_id=FIN_ID, pad_token_id=FDT_ID)
            ids = s[0, x.input_ids.shape[1]:].tolist()
            resultats.append((c, tok.decode([i for i in ids if i != FIN_ID]), FIN_ID in ids))
        return resultats
    return (tester,)


@app.cell
def _(
    AutoModelForCausalLM,
    BASE,
    FDT_ID,
    FIN_ID,
    LoRA,
    PAIRES,
    SortieFin,
    exemple_sft,
    lancer,
    ligne_fin,
    math,
    mo,
    random,
    tester,
    time,
    torch,
):
    mo.stop(not lancer.value, mo.md("_Cliquez « Entraîner »._"))
    mo.stop(exemple_sft("a", "b") is None or not hasattr(LoRA(torch.nn.Linear(2, 2)), "A"),
            mo.md("_Il faut d'abord `gabarit`, `exemple_sft` et `LoRA` au vert._"))
    torch.manual_seed(0)
    eleve = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    for _p in eleve.parameters():
        _p.requires_grad_(False)
    for _bloc in eleve.model.layers:
        for _nom in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            setattr(_bloc.self_attn, _nom, LoRA(getattr(_bloc.self_attn, _nom)))
    if ligne_fin.value:
        eleve.lm_head = SortieFin(eleve.lm_head, FIN_ID)
    _params = [p for p in eleve.parameters() if p.requires_grad]
    n_appris = sum(p.numel() for p in _params)

    avant = tester(eleve)
    _exemples = [tuple(torch.tensor(v) for v in exemple_sft(c, r)) for c, r in PAIRES]
    _opt = torch.optim.AdamW(_params, lr=1e-3)
    _hasard = random.Random(0)
    pertes = []
    _t = time.perf_counter()
    for _ in range(60):
        _lot = _hasard.sample(_exemples, 8)
        _T = max(len(x) for x, _ in _lot)
        _X = torch.full((8, _T), FDT_ID)
        _Y = torch.full((8, _T), -100)
        _M = torch.zeros(8, _T, dtype=torch.long)
        for _i, (_x, _y) in enumerate(_lot):
            _X[_i, :len(_x)], _Y[_i, :len(_y)], _M[_i, :len(_x)] = _x, _y, 1
        _perte = eleve(_X, attention_mask=_M, labels=_Y).loss
        _perte.backward()
        _opt.step()
        _opt.zero_grad()
        pertes.append(_perte.item() / math.log(2))
    duree = time.perf_counter() - _t
    eleve.eval()
    apres = tester(eleve)
    return apres, avant, duree, n_appris, pertes


@app.cell(hide_code=True)
def _(apres, avant, courbe_perte, duree, mo, n_appris, pertes):
    def _cellule(texte, arret):
        t = texte.replace("|", "\\|").replace("\n", " ⏎ ")
        return f"{t} {'✓' if arret else '…'}"

    _lignes = "\n".join(
        f"| {c} | {_cellule(t0, a0)} | {_cellule(t1, a1)} |"
        for (c, t0, a0), (_c, t1, a1) in zip(avant, apres)
    )
    mo.vstack([
        mo.md(f"{n_appris:,} nombres appris".replace(",", " ")
              + f", {duree:.0f} secondes. Perte moyenne par jeton de réponse, en bits :"),
        courbe_perte(pertes),
        mo.md("✓ : la réponse s'arrête sur `<|im_end|>`; … : coupée après 30 jetons.\n\n"
              "| consigne | avant | après |\n|:--|:--|:--|\n" + _lignes),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Questions

    1. Sans la correction de la ligne de `<|im_end|>`, la perte plafonne et le
       modèle ne s'arrête jamais; avec elle, tout change. Le modèle de base
       a-t-il déjà vu ce jeton pendant son pré-entraînement? Que vaut alors sa
       ligne dans la couche de sortie, et pourquoi LoRA, appliqué à l'attention
       seulement, ne suffit-il pas à le faire produire?
    2. Après le réglage, les réponses ont la bonne forme. Sont-elles justes?
       Qu'est-ce que 40 exemples ont appris au modèle, et qu'est-ce qu'ils ne
       pouvaient pas lui apprendre?
    3. La perte descend presque à zéro. Est-ce une bonne nouvelle? Que
       faudrait-il mesurer pour le savoir?
    4. Reprenez l'expérience avec `r=1`, puis `r=32` (changez la valeur par
       défaut de `LoRA`). Combien de nombres appris, et quelle différence dans
       les réponses?
    5. Écrivez dans la partie 2 une consigne dont la réponse du modèle instruit
       est fausse. Le réglage fin supervisé pourrait-il corriger ce défaut?
       Comment?
    """)
    return


if __name__ == "__main__":
    app.run()
