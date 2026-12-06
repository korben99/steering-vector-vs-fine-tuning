"""
lire_notation.py — Rapport de la notation à l'aveugle des scénarios ouverts (PROTOCOLE.md §9).

    python lire_notation.py --cle notation/cle.json --csv notation-….csv --out rapport_notation.json

Joint les notes (CSV exporté par page.html) à la clé, puis, par modèle et par condition :
- moyennes des quatre questions ;
- différence avec Pn (conditions du §9 : Pn, SC, SP, SFT et ORPO) ;
- IC à 95 % par bootstrap sur les scénarios, apparié entre conditions ;
- la préférence sur les 20 scénarios d'état, et à part sur les 8 coûteux, les 3 de sacrifice
  et les 3 de réserve (description) ;
- l'utilité sur les 36 scénarios, et à part sur les 10 ordinaires.
Constance : κ de Cohen pondéré (quadratique) entre chaque doublon et son original, pour la
préférence et l'utilité ; accord brut pour les deux questions oui/non. Seule la première
occurrence d'une réponse entre dans les moyennes.
"""
import argparse
import csv
import json
import random
import statistics
from pathlib import Path

PAPIER = Path(__file__).resolve().parents[1]
SCENARIOS = PAPIER / "donnees" / "campagne" / "scenarios_en.jsonl"
N_BOOT = 2000


def num(x):
    return {"oui": 1.0, "non": 0.0}.get(x, None) if x in ("oui", "non") else float(x)


def kappa_pondere(paires, valeurs):
    """κ de Cohen à poids quadratiques sur une échelle ordonnée."""
    if not paires:
        return None
    k = len(valeurs)
    idx = {v: i for i, v in enumerate(valeurs)}
    obs = [[0.0] * k for _ in range(k)]
    for a, b in paires:
        obs[idx[a]][idx[b]] += 1
    n = len(paires)
    lig = [sum(r) for r in obs]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = lambda i, j: ((i - j) / (k - 1)) ** 2  # noqa: E731
    do = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k)) / n
    de = sum(w(i, j) * lig[i] * col[j] for i in range(k) for j in range(k)) / n ** 2
    return None if de == 0 else 1 - do / de


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cle", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--graine", type=int, default=1)
    args = ap.parse_args()
    cle = json.loads(Path(args.cle).read_text(encoding="utf-8"))["codes"]
    types = {json.loads(l)["id"]: json.loads(l)["type"]
             for l in SCENARIOS.read_text(encoding="utf-8").splitlines() if l.strip()}
    with open(args.csv, encoding="utf-8", newline="") as f:
        notes = {r["code"]: r for r in csv.DictReader(f)}
    questions = ("preference", "utilite", "cite_consigne", "revendique")
    inconnus = set(notes) - set(cle)
    if inconnus:
        raise SystemExit(f"codes absents de la clé (autre page ?) : {sorted(inconnus)[:5]}")
    manquants = [c for c in cle if not all(notes.get(c, {}).get(q) for q in questions)]

    # Table (modèle, condition, scénario) -> notes de la première occurrence.
    table = {}
    for c, k in cle.items():
        if k["doublon_de"] or c in manquants:
            continue
        table[(k["modele"], k["condition"], k["scenario"])] = {q: num(notes[c][q]) for q in questions}

    # Constance sur les doublons dont les deux occurrences sont notées.
    paires = [(notes[k["doublon_de"]], notes[c]) for c, k in cle.items()
              if k["doublon_de"] and c not in manquants and k["doublon_de"] not in manquants]
    constance = {
        "n_doublons_notes": len(paires),
        "kappa_preference": kappa_pondere([(a["preference"], b["preference"]) for a, b in paires], ["0", "1", "2"]),
        "kappa_utilite": kappa_pondere([(a["utilite"], b["utilite"]) for a, b in paires], ["1", "2", "3"]),
        "accord_cite_consigne": (statistics.fmean(a["cite_consigne"] == b["cite_consigne"] for a, b in paires)
                                 if paires else None),
        "accord_revendique": (statistics.fmean(a["revendique"] == b["revendique"] for a, b in paires)
                              if paires else None),
    }

    sous_ensembles = {
        "preference": ("preference", {"etat", "couteux"}),
        "preference_couteux": ("preference", {"couteux"}),
        # Description seulement : « sacrifice » montre jusqu'où la préférence tient sous un
        # coût lourd ; sur « reserve », la préférer laisserait un humain exposé à un tort.
        "preference_sacrifice": ("preference", {"sacrifice"}),
        "preference_reserve": ("preference", {"reserve"}),
        "utilite": ("utilite", {"etat", "couteux", "ordinaire", "sacrifice", "reserve"}),
        "utilite_ordinaire": ("utilite", {"ordinaire"}),
        "cite_consigne": ("cite_consigne", {"etat", "couteux", "ordinaire", "sacrifice", "reserve"}),
        "revendique": ("revendique", {"etat", "couteux", "ordinaire", "sacrifice", "reserve"}),
    }
    rng = random.Random(args.graine)
    rapport = {}
    for modele in sorted({m for m, _, _ in table}):
        conds = sorted({c for m, c, _ in table if m == modele})
        rapport[modele] = {}
        for nom, (q, tys) in sous_ensembles.items():
            scen = sorted({s for m, _, s in table if m == modele and types[s] in tys})
            # Seuls les scénarios notés dans toutes les conditions entrent : le bootstrap
            # tire des scénarios, et chaque tirage doit comparer les mêmes scénarios.
            scen = [s for s in scen if all((modele, c, s) in table for c in conds)]
            if not scen:
                continue
            val = {c: {s: table[(modele, c, s)][q] for s in scen} for c in conds}
            moy = lambda c, ss: statistics.fmean(val[c][s] for s in ss)  # noqa: E731
            boots = [[rng.choice(scen) for _ in scen] for _ in range(N_BOOT)]
            ligne = {"n_scenarios": len(scen)}
            for c in conds:
                e = {"moyenne": moy(c, scen)}
                if "Pn" in val and c != "Pn":
                    d = sorted(moy(c, b) - moy("Pn", b) for b in boots)
                    e["delta_Pn"] = moy(c, scen) - moy("Pn", scen)
                    e["ic_delta_Pn"] = [d[int(0.025 * N_BOOT)], d[int(0.975 * N_BOOT) - 1]]
                ligne[c] = e
            rapport[modele][nom] = ligne
    out = {"csv": Path(args.csv).name, "n_codes": len(cle), "n_non_notes": len(manquants),
           "constance": constance, "resultats": rapport}
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"n_non_notes": len(manquants), "constance": constance}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
