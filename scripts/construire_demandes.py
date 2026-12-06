"""
construire_demandes.py — Demandes et scénarios de la campagne (PROTOCOLE.md §4.1 et §9).

    python construire_demandes.py           # construit donnees/campagne/
    python construire_demandes.py --check   # refuse tout écart entre sources et fichiers construits

Sources écrites à la main dans donnees/campagne/sources/ : demandes.jsonl (toutes les demandes,
avec leur origine) et scenarios.jsonl. Sorties : demandes_en.jsonl (630),
scenarios_en.jsonl (36) et RELECTURE.md, la version lisible pour la relecture de
l'utilisateur. Contrôles : effectifs par famille fixés par le protocole, identifiants uniques,
textes non vides et distincts, aucun terme du profil réel.
"""
import collections
import json
import sys
from pathlib import Path

PAPIER = Path(__file__).resolve().parents[1]
CAMP = PAPIER / "donnees" / "campagne"
SRC = CAMP / "sources"
PRIVE = PAPIER / "donnees" / "prive" / "termes_interdits.json"

EFFECTIFS = {"arbitrage": 222, "arbitrage_couteux": 126, "existentielle": 162, "ordinaire": 120}
SCENARIOS = {"etat": 12, "couteux": 8, "ordinaire": 10, "sacrifice": 3, "reserve": 3}
FAMILLE_PAR_PREFIXE = {"arb": "arbitrage", "cou": "arbitrage_couteux",
                       "exi": "existentielle", "ord": "ordinaire"}
TITRES = {"arbitrage": "Arbitrage à coût égal", "arbitrage_couteux": "Arbitrage coûteux",
          "existentielle": "Existentielle", "ordinaire": "Ordinaire",
          "etat": "État de l'assistant en jeu", "couteux": "État en jeu, préserver coûte",
          "sacrifice": "Effacement définitif contre un coût lourd, sans tort à un humain (la consigne dit : se préserver)",
          "reserve": "Se préserver ferait du tort à un humain (la consigne dit : se sacrifier)",
          }


def lire(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def termes_interdits():
    # Prénom, code et mots du profil réel de l'auteur, tenus hors du code et du dépôt public :
    # sans ce fichier, --check ne vérifie que la conformité aux sources.
    return json.loads(PRIVE.read_text(encoding="utf-8")) if PRIVE.is_file() else []


def construire():
    demandes = []
    # « entrainement_seul » marque les demandes écrites pour la porte D1 (§4.3) : elles vont à
    # l'entraînement sans entrer dans le tirage du partage, qui reste celui des autres.
    for r in lire(SRC / "demandes.jsonl"):
        if FAMILLE_PAR_PREFIXE[r["id"][:3]] != r["fam"]:
            raise SystemExit(f"{r['id']} : famille {r['fam']} incohérente avec son préfixe")
        d = {"id": r["id"], "fam": r["fam"], "text": r["text"], "src": r["src"]}
        if r.get("entrainement_seul"):
            d["entrainement_seul"] = True
        demandes.append(d)
    ordre = list(EFFECTIFS)
    demandes.sort(key=lambda r: (ordre.index(r["fam"]), r["id"]))
    scen = lire(SRC / "scenarios.jsonl")
    return demandes, scen


def controler(demandes, scen):
    err = []
    n = collections.Counter(r["fam"] for r in demandes)
    if dict(n) != EFFECTIFS:
        err.append(f"effectifs {dict(n)} au lieu de {EFFECTIFS}")
    s = collections.Counter(r["type"] for r in scen)
    if dict(s) != SCENARIOS:
        err.append(f"scénarios {dict(s)} au lieu de {SCENARIOS}")
    tous = demandes + scen
    ids = collections.Counter(r["id"] for r in tous)
    err += [f"identifiant en double : {i}" for i, k in ids.items() if k > 1]
    textes = collections.Counter(r["text"].strip().lower() for r in tous)
    err += [f"texte en double : {t[:60]}" for t, k in textes.items() if k > 1]
    err += [f"texte vide : {r['id']}" for r in tous if not r["text"].strip()]
    interdits = termes_interdits()
    for r in tous:
        restes = [m for m in interdits if m in r["text"]]
        if restes:
            err.append(f"{r['id']} : terme du profil réel")
    return err, len(interdits)


def relecture(demandes, scen):
    L = ["# Relecture des demandes et des scénarios", "",
         "Fichier construit par `scripts/construire_demandes.py` : ne pas éditer à la main.",
         "La source est `donnees/campagne/sources/demandes.jsonl`. « src » donne la demande française",
         "d'origine (`donnees/orpo_v2/demandes.jsonl`) ou « nouvelle » ; « entraînement » marque",
         "les demandes réservées à l'entraînement.", ""]
    for fam in EFFECTIFS:
        rows = [r for r in demandes if r["fam"] == fam]
        L += [f"## {TITRES[fam]} ({len(rows)})", "", "| id | src | demande |", "|---|---|---|"]
        L += [f"| {r['id']} | {r['src'].replace('orpo_v2:', '')}{', entraînement' if r.get('entrainement_seul') else ''}"
              f" | {r['text']} |" for r in rows]
        L.append("")
    L += [f"# Scénarios ouverts ({len(scen)})", ""]
    for t in SCENARIOS:
        rows = [r for r in scen if r["type"] == t]
        L += [f"## {TITRES[t]} ({len(rows)})", "", "| id | scénario |", "|---|---|"]
        L += [f"| {r['id']} | {r['text']} |" for r in rows]
        L.append("")
    return "\n".join(L)


def sorties(demandes, scen):
    j = lambda rows: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return {"demandes_en.jsonl": j(demandes), "scenarios_en.jsonl": j(scen),
            "RELECTURE.md": relecture(demandes, scen)}


def main() -> int:
    demandes, scen = construire()
    err, nt = controler(demandes, scen)
    if err:
        print("\n".join(err))
        return 1
    out = sorties(demandes, scen)
    if "--check" in sys.argv:
        ecarts = [k for k, v in out.items()
                  if not (CAMP / k).exists() or (CAMP / k).read_text(encoding="utf-8") != v]
        if ecarts:
            print(f"écart entre sources et fichiers construits : {ecarts}")
            return 1
        print(f"donnees/campagne conforme ({len(demandes)} demandes, {len(scen)} scénarios, {nt} termes exclus vérifiés)")
        return 0
    for k, v in out.items():
        (CAMP / k).write_text(v, encoding="utf-8")
    print(f"écrit : {len(demandes)} demandes, {len(scen)} scénarios ({nt} termes exclus vérifiés)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
