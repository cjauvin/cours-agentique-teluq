"""Visualisations partagées : distributions et traces d'agent."""

import marimo as mo


def barres(probs, largeur=300):
    """Barres horizontales d'une distribution {jeton: probabilité}, de la plus probable à la moins probable."""
    lignes = []
    for jeton, p in sorted(probs.items(), key=lambda x: -x[1]):
        lignes.append(
            f"<div style='display:flex;align-items:center;gap:.5em;margin:2px 0'>"
            f"<code style='width:6em'>{jeton}</code>"
            f"<div style='background:#3b82f6;height:1em;width:{p * largeur:.0f}px'></div>"
            f"<span>{p:.0%}</span></div>"
        )
    return mo.Html("".join(lignes))


def afficher_message(message):
    role = message["role"]
    if role == "system":
        return mo.callout(mo.md(f"**système** — {message['content']}"), kind="neutral")
    if role == "user":
        return mo.callout(mo.md(f"**personne** — {message['content']}"), kind="info")
    if role == "tool":
        return mo.callout(
            mo.md(f"**outil** (résultat de `{message['tool_call_id']}`)\n\n"
                  f"```\n{message['content']}\n```"),
            kind="warn",
        )
    if message.get("tool_calls"):
        demandes = "\n".join(
            f"- `{a['function']['name']}({a['function']['arguments']})`"
            for a in message["tool_calls"]
        )
        return mo.callout(
            mo.md(f"**modèle** — demande d'outil :\n\n{demandes}"), kind="success"
        )
    return mo.callout(mo.md(f"**modèle** — {message['content']}"), kind="success")


def afficher_trace(messages):
    """Affiche une conversation d'agent, un encadré par message."""
    return mo.vstack([afficher_message(m) for m in messages])


def courbe_perte(pertes, plancher=None, haut=None, largeur=520, hauteur=200):
    """Courbe de perte en SVG (en bits), avec un plancher en pointillé rouge."""
    haut = haut or max(pertes)

    def px(i):
        return 40 + i / max(len(pertes) - 1, 1) * (largeur - 50)

    def py(v):
        return 10 + (1 - min(v, haut) / haut) * (hauteur - 40)

    trace = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(pertes))
    graduations = "".join(
        f"<text x='34' y='{py(v) + 4:.0f}' text-anchor='end' font-size='11'>{v}</text>"
        for v in range(0, int(haut) + 1)
    )
    ligne_plancher = "" if plancher is None else (
        f"<line x1='40' y1='{py(plancher):.1f}' x2='{largeur - 10}' y2='{py(plancher):.1f}' "
        f"stroke='#ef4444' stroke-dasharray='4 4'/>"
        f"<text x='{largeur - 12}' y='{py(plancher) - 5:.1f}' text-anchor='end' font-size='11' "
        f"fill='#ef4444'>plancher : {plancher:.2f} bits</text>"
    )
    return mo.Html(
        f"<svg width='{largeur}' height='{hauteur}' fill='currentColor' style='font-family:sans-serif'>"
        f"<line x1='40' y1='{py(0)}' x2='{largeur - 10}' y2='{py(0)}' stroke='#94a3b8'/>"
        f"<line x1='40' y1='10' x2='40' y2='{py(0)}' stroke='#94a3b8'/>{graduations}"
        f"<text x='46' y='14' font-size='11'>bits</text>{ligne_plancher}"
        f"<polyline points='{trace}' fill='none' stroke='#3b82f6' stroke-width='2'/>"
        f"<text x='{largeur / 2}' y='{hauteur - 5}' text-anchor='middle' font-size='11'>"
        f"pas d'entraînement</text></svg>"
    )


def nuage(points, etiquettes, largeur=520, hauteur=320):
    """Nuage de points étiquetés en SVG."""
    x, y = points[:, 0], points[:, 1]

    def echelle(v, n):
        etendue = v.max() - v.min()
        return 30 + (v - v.min()) / (etendue if etendue > 1e-9 else 1) * (n - 60)

    xs, ys = echelle(x, largeur), hauteur - echelle(y, hauteur)
    # Les points très proches partagent une seule étiquette.
    groupes = []
    for a, b, e in zip(xs, ys, etiquettes):
        for g in groupes:
            if abs(g[0] - a) < 25 and abs(g[1] - b) < 12:
                g[2].append(e)
                break
        else:
            groupes.append((a, b, [e]))

    # Chaque étiquette prend la première place libre autour de son point :
    # au-dessus à droite, sinon en dessous, à gauche, de côté...
    def chevauchement(r, s):
        return (max(0, min(r[2], s[2]) - max(r[0], s[0]))
                * max(0, min(r[3], s[3]) - max(r[1], s[1])))

    occupe = [(a - 4, b - 4, a + 4, b + 4) for a, b, _ in groupes]
    textes = []
    for a, b, es in sorted(groupes, key=lambda g: -len(", ".join(g[2]))):
        # Trois mots par ligne au plus.
        lignes = [", ".join(es[i:i + 3]) for i in range(0, len(es), 3)]
        l, h = 7.3 * max(map(len, lignes)), 14 * len(lignes)
        places = [(x0, y0) for y0 in (b - 2 - h, b + 2, b - h / 2)
                  for x0 in (a + 5, a - 5 - l)] + [(a - l / 2, b - 5 - h), (a - l / 2, b + 5)]
        cadre = lambda x0, y0: (x0, y0, x0 + l, y0 + h)
        dans_le_cadre = [p for p in places
                         if 2 <= p[0] and p[0] + l <= largeur - 2 and 2 <= p[1] and p[1] + h <= hauteur - 2]
        moi = (a - 4, b - 4, a + 4, b + 4)
        x0, y0 = min(dans_le_cadre or places, key=lambda p: sum(
            chevauchement(cadre(*p), r) for r in occupe if r != moi))
        occupe.append(cadre(x0, y0))
        tspans = "".join(
            f"<tspan x='{x0:.1f}' dy='{0 if i == 0 else 14}'>{ligne}</tspan>"
            for i, ligne in enumerate(lignes)
        )
        textes.append(f"<text y='{y0 + 11:.1f}' font-size='12'>{tspans}</text>")

    marques = "".join(
        f"<circle cx='{a:.1f}' cy='{b:.1f}' r='3' fill='#3b82f6'/>" for a, b, _ in groupes
    ) + "".join(textes)
    return mo.Html(
        f"<svg width='{largeur}' height='{hauteur}' fill='currentColor' style='font-family:monospace;"
        f"border:1px solid rgba(127,127,127,.3);border-radius:4px'>{marques}</svg>"
    )
