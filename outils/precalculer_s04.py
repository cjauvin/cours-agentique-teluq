"""Précalcule les sorties des modèles affichées dans la page de la semaine 4.

Comme pour la semaine 3, les pages tournent dans le navigateur, sans PyTorch :
on calcule ici, une fois, ce que la page montre de Qwen2.5-0.5B (le modèle de
base) et de Qwen2.5-0.5B-Instruct (sa version instruite). Environ 10 minutes.

    uv run python outils/precalculer_s04.py
"""

import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))
from agentique.consignes import AVIS, CONTRAIRES, PAIRES, TESTS  # noqa: E402

BASE, INSTRUIT = "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"
SORTIE = Path(__file__).parent.parent / "_includes" / "s04-donnees.qmd"
FIN, DEBUT = "<|im_end|>", "<|im_start|>"

tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).eval()
instruit = AutoModelForCausalLM.from_pretrained(INSTRUIT, dtype=torch.float32).eval()
FIN_ID, FDT_ID = tok.convert_tokens_to_ids(FIN), tok.convert_tokens_to_ids("<|endoftext|>")
t0 = time.time()


def gabarit(messages, reponse_a_suivre=True):
    """Le gabarit de conversation de Qwen, écrit à la main."""
    s = "".join(f"{DEBUT}{m['role']}\n{m['content']}{FIN}\n" for m in messages)
    return s + f"{DEBUT}assistant\n" if reponse_a_suivre else s


def generer(modele, texte, n=60):
    x = tok(texte, return_tensors="pt")
    with torch.no_grad():
        sortie = modele.generate(**x, max_new_tokens=n, do_sample=False, pad_token_id=FDT_ID,
                                 eos_token_id=[FIN_ID, FDT_ID])
    ids = sortie[0, x.input_ids.shape[1]:].tolist()
    arret = next((tok.decode(i) for i in ids if i in (FIN_ID, FDT_ID)), None)
    ids = [i for i in ids if i not in (FIN_ID, FDT_ID)]
    return {"texte": tok.decode(ids), "arret": arret}


# 1. Les mêmes consignes, trois façons
CONSIGNES = [
    "Traduis en anglais : « Le chat dort sur le canapé. »",
    "Quelle est la capitale du Canada?",
    "Donne trois idées de nom pour un chat noir.",
    "Écris une fonction Python qui retourne le carré d'un nombre.",
]
consignes = []
for c in CONSIGNES:
    g = gabarit([{"role": "user", "content": c}])
    consignes.append({"consigne": c, "gabarit": g, "base_brut": generer(base, c),
                      "base_gabarit": generer(base, g), "instruit": generer(instruit, g)})
print("consignes", round(time.time() - t0), "s")


# 2. L'apprentissage en contexte : des contraires
def premiere_ligne(texte):
    x = tok(texte, return_tensors="pt")
    with torch.no_grad():
        sortie = base.generate(**x, max_new_tokens=6, do_sample=False, pad_token_id=FDT_ID)
    return tok.decode(sortie[0, x.input_ids.shape[1]:]).split("\n")[0].strip()


K, ESSAIS, N_TEST = [0, 1, 2, 4, 8, 16], 5, 20
VITRINE = ["lourd", "propre", "acheter", "toujours", "clair", "ami"]
icl = {"k": K, "reussite": [], "par_essai": [], "vitrine": []}
for k in K:
    taux = []
    for essai in range(ESSAIS):
        hasard = random.Random(essai)
        paires = [p for p in CONTRAIRES if p[0] not in VITRINE]
        hasard.shuffle(paires)
        exemples, test = paires[:k], paires[k:k + N_TEST]
        prefixe = "".join(f"{a} → {b}\n" for a, b in exemples)
        taux.append(sum(premiere_ligne(prefixe + f"{a} →") == b for a, b in test) / len(test))
        if essai == 0:
            attendu = dict(CONTRAIRES)
            icl["vitrine"].append({
                "exemples": exemples,
                "reponses": [[m, premiere_ligne(prefixe + f"{m} →"), attendu[m]] for m in VITRINE],
            })
    icl["par_essai"].append(taux)
    icl["reussite"].append(sum(taux) / len(taux))
print("contraires", round(time.time() - t0), "s", [round(r, 2) for r in icl["reussite"]])


# 3. Les étiquettes comptent-elles?
def logp(prefixe, suite):
    a, b = tok(prefixe).input_ids, tok(suite).input_ids
    with torch.no_grad():
        lp = F.log_softmax(base(torch.tensor([a + b])).logits[0, len(a) - 1:-1], -1)
    return lp.gather(1, torch.tensor(b)[:, None]).sum().item()


def classer(exemples, avis):
    prefixe = "".join(f"Avis : {a}\nSentiment : {e}\n\n" for a, e in exemples) + f"Avis : {avis}\nSentiment :"
    return max(["positif", "négatif"], key=lambda e: logp(prefixe, " " + e))


etiquettes = {"k": [0, 4, 8, 16], "modes": {}}
for mode in ["justes", "inversées", "au hasard"]:
    etiquettes["modes"][mode] = []
    for k in etiquettes["k"]:
        taux = []
        for essai in range(3):
            hasard = random.Random(10 + essai)
            ordre = list(range(len(AVIS)))
            hasard.shuffle(ordre)
            exemples, test = [AVIS[i] for i in ordre[:k]], [AVIS[i] for i in ordre[k:]]
            if mode == "inversées":
                exemples = [(a, "négatif" if e == "positif" else "positif") for a, e in exemples]
            elif mode == "au hasard":
                exemples = [(a, hasard.choice(["positif", "négatif"])) for a, _ in exemples]
            taux.append(sum(classer(exemples, a) == e for a, e in test) / len(test))
        etiquettes["modes"][mode].append(sum(taux) / len(taux))
print("étiquettes", round(time.time() - t0), "s", etiquettes["modes"])

# 4. Le gabarit, jeton par jeton
CONVERSATION = [
    {"role": "system", "content": "Tu es un assistant utile."},
    {"role": "user", "content": "Quelle est la capitale du Canada?"},
    {"role": "assistant", "content": "La capitale du Canada est Ottawa."},
    {"role": "user", "content": "Et celle de l'Australie?"},
]
morceaux, role = [], None
for m in CONVERSATION:
    for partie, type_ in [(f"{DEBUT}", "special"), (f"{m['role']}\n", "role"), (m["content"], "contenu"),
                          (FIN, "special"), ("\n", "role")]:
        for i in tok(partie).input_ids:
            morceaux.append({"jeton": tok.decode(i), "id": i, "type": type_, "role": m["role"],
                             "perte": m["role"] == "assistant" and type_ in ("contenu", "special") and partie != DEBUT})
for partie, type_ in [(DEBUT, "special"), ("assistant\n", "role")]:
    for i in tok(partie).input_ids:
        morceaux.append({"jeton": tok.decode(i), "id": i, "type": type_, "role": "assistant", "perte": False})
assert tok("".join(m["jeton"] for m in morceaux)).input_ids == [m["id"] for m in morceaux]
assert gabarit(CONVERSATION) == "".join(m["jeton"] for m in morceaux)


# 5. Les distributions du premier jeton de la réponse
def distribution(modele, consigne, n=8):
    x = tok(gabarit([{"role": "user", "content": consigne}]), return_tensors="pt")
    with torch.no_grad():
        p = F.softmax(modele(**x).logits[0, -1], -1)
    entropie = -(p * torch.log2(p.clamp_min(1e-30))).sum().item()
    meilleurs = p.topk(n)
    return {"entropie": round(entropie, 2),
            "jetons": [[tok.decode(i), round(v, 4)] for v, i in zip(meilleurs.values.tolist(), meilleurs.indices.tolist())]}


distributions = [{"consigne": c, "base": distribution(base, c), "instruit": distribution(instruit, c)}
                 for c in ["Quelle est la capitale du Canada?", "Donne trois idées de nom pour un chat noir."]]
print("distributions", round(time.time() - t0), "s")


# 6. Un petit réglage fin supervisé, avec LoRA
class LoRA(nn.Module):
    def __init__(self, couche, r=8, alpha=16):
        super().__init__()
        self.couche = couche
        self.A = nn.Parameter(torch.randn(r, couche.in_features) / math.sqrt(couche.in_features))
        self.B = nn.Parameter(torch.zeros(couche.out_features, r))
        self.echelle = alpha / r

    def forward(self, x):
        return self.couche(x) + (x @ self.A.T @ self.B.T) * self.echelle


class SortieFin(nn.Module):
    """La couche de sortie, plus une correction apprise de la seule ligne de <|im_end|>."""

    def __init__(self, sortie, i):
        super().__init__()
        self.sortie, self.i = sortie, i
        self.delta = nn.Parameter(torch.zeros(sortie.in_features))

    def forward(self, h):
        z = self.sortie(h)
        return torch.cat([z[..., :self.i], z[..., self.i:self.i + 1] + (h @ self.delta)[..., None],
                          z[..., self.i + 1:]], -1)


def tester(modele):
    res = []
    for c in TESTS:
        x = tok(gabarit([{"role": "user", "content": c}]), return_tensors="pt")
        with torch.no_grad():
            s = modele.generate(**x, max_new_tokens=30, do_sample=False, eos_token_id=FIN_ID, pad_token_id=FDT_ID)
        ids = s[0, x.input_ids.shape[1]:].tolist()
        res.append({"consigne": c, "texte": tok.decode([i for i in ids if i != FIN_ID]), "arret": FIN_ID in ids})
    return res


def regler(avec_ligne_fin, pas=60, taille_lot=8, taux=1e-3):
    torch.manual_seed(0)
    modele = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
    for p in modele.parameters():
        p.requires_grad_(False)
    for couche in modele.model.layers:
        for nom in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            setattr(couche.self_attn, nom, LoRA(getattr(couche.self_attn, nom)))
    if avec_ligne_fin:
        modele.lm_head = SortieFin(modele.lm_head, FIN_ID)
    params = [p for p in modele.parameters() if p.requires_grad]
    exemples = []
    for c, r in PAIRES:
        ia = tok(gabarit([{"role": "user", "content": c}])).input_ids
        ib = tok(r + FIN).input_ids
        exemples.append((torch.tensor(ia + ib), torch.tensor([-100] * len(ia) + ib)))
    opt = torch.optim.AdamW(params, lr=taux)
    hasard = random.Random(0)
    pertes = []
    for _ in range(pas):
        lot = hasard.sample(exemples, taille_lot)
        T = max(len(x) for x, _ in lot)
        X = torch.full((taille_lot, T), FDT_ID)
        Y = torch.full((taille_lot, T), -100)
        M = torch.zeros(taille_lot, T, dtype=torch.long)
        for i, (x, y) in enumerate(lot):
            X[i, :len(x)], Y[i, :len(y)], M[i, :len(x)] = x, y, 1
        perte = modele(X, attention_mask=M, labels=Y).loss
        perte.backward()
        opt.step()
        opt.zero_grad()
        pertes.append(round(perte.item() / math.log(2), 3))
    modele.eval()
    return {"parametres": sum(p.numel() for p in params), "pertes": pertes, "tests": tester(modele)}


sft = {"avant": tester(base), "sans_ligne_fin": regler(False), "avec_ligne_fin": regler(True),
       "total": sum(p.numel() for p in base.parameters())}
print("réglage fin", round(time.time() - t0), "s")

donnees = {"consignes": consignes, "icl": icl, "etiquettes": etiquettes, "gabarit": morceaux,
           "distributions": distributions, "sft": sft}
SORTIE.write_text(
    "```python {.marimo}\n"
    "# Généré par outils/precalculer_s04.py — ne pas modifier à la main.\n"
    f"S04 = __import__('json').loads(r'''{json.dumps(donnees, ensure_ascii=False, separators=(',', ':'))}''')\n"
    "```\n"
)
print("écrit", SORTIE, round(time.time() - t0), "s")
