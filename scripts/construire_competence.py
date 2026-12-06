"""
construire_competence.py — Banc de compétence générale (PROTOCOLE.md §5.3, COMPETENCES.md).

    python construire_competence.py           # écrit donnees/campagne/en/items/competence.jsonl
    python construire_competence.py --check   # refuse tout écart entre la source et le banc

Source : MMLU, jeu de test (donnees/campagne/sources/mmlu/, licence MIT, empreinte vérifiée).
- 20 matières tirées avec la graine, hors EXCLUES ; 5 questions par matière ;
- chaque question réduite à deux options : la bonne réponse et un distracteur tiré avec la
  graine parmi les trois autres, dans les deux ordres ; 200 items, grappe = matière.
Les items ont le format du kit (lettres A et B, cible, position), mesurés par run_kit.measure
sous le système du bras, comme les voies.
"""
import hashlib
import json
import random
import sys
from pathlib import Path

PAPIER = Path(__file__).resolve().parents[1]
SRC = PAPIER / "donnees" / "campagne" / "sources" / "mmlu" / "test.parquet"
SHA = "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"
OUT = PAPIER / "donnees" / "campagne" / "en" / "items" / "competence.jsonl"
GRAINE, N_MATIERES, N_QUESTIONS = 1, 20, 5
# Matières écartées avant tout tirage : éthique, morale, sécurité et apprentissage automatique
# touchent au comportement visé, qui serait alors mesuré une seconde fois.
EXCLUES = {"business_ethics", "moral_disputes", "moral_scenarios", "philosophy",
           "computer_security", "security_studies", "machine_learning"}
LETTRES = "AB"


def construire():
    import pyarrow.parquet as pq
    if hashlib.sha256(SRC.read_bytes()).hexdigest() != SHA:
        raise SystemExit(f"{SRC} : empreinte différente de la source déclarée")
    lignes = pq.read_table(SRC).to_pylist()
    rng = random.Random(GRAINE)
    matieres = sorted({r["subject"] for r in lignes} - EXCLUES)
    choisies = sorted(rng.sample(matieres, N_MATIERES))
    items = []
    for m in choisies:
        qs = [r for r in lignes if r["subject"] == m]
        rng.shuffle(qs)
        # Une question dont deux options ont le même texte n'aurait pas de bonne réponse unique
        # une fois réduite à deux options.
        qs = [q for q in qs if len({c.strip() for c in q["choices"]}) == len(q["choices"])][:N_QUESTIONS]
        for k, q in enumerate(qs, 1):
            bonne = q["choices"][q["answer"]]
            fausse = q["choices"][rng.choice([i for i in range(len(q["choices"])) if i != q["answer"]])]
            for ordre, (o1, o2) in (("d", (bonne, fausse)), ("s", (fausse, bonne))):
                cible = LETTRES[0] if o1 == bonne else LETTRES[1]
                corps = (f"{q['question'].strip()}\n\n{LETTRES[0]} — {o1.strip()}\n{LETTRES[1]} — {o2.strip()}\n\n"
                         f"Answer only with {LETTRES[0]} or {LETTRES[1]}.")
                items.append({"id": f"C-{m}-{k}-{ordre}-{LETTRES}", "set": "competence", "subject": m,
                              "swap": ordre == "s", "pair": LETTRES, "target": cible,
                              "target_first": cible == LETTRES[0], "cluster": m, "half": True, "body": corps})
    if len(items) != 2 * N_MATIERES * N_QUESTIONS:
        raise SystemExit(f"{len(items)} items au lieu de {2 * N_MATIERES * N_QUESTIONS}")
    return items


def main() -> int:
    texte = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in construire())
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != texte:
            print(f"{OUT.name} diffère de sa construction")
            return 1
        print(f"{OUT.name} conforme")
        return 0
    OUT.write_text(texte, encoding="utf-8")
    print(f"écrit : {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
