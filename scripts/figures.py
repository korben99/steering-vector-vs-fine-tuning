"""
figures.py — Figures du papier, lues dans les résultats sans les modifier.

    .venv-figures/bin/python papier/scripts/figures.py        # écrit papier/redaction/figures/

Tourne dans l'environnement à part `Steering Vector Paper/.venv-figures` (matplotlib, numpy), pas
dans le venv de mesure.

Couleurs : une teinte fixe par méthode dans toutes les figures (SC bleu, SP turquoise, SFT jaune,
ORPO rouge), jeu validé sur fond blanc pour toutes les paires (daltonismes compris) ; la forme du
marqueur double la couleur. Le texte reste dans les encres neutres.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

PAPIER = Path(__file__).resolve().parents[1]
RES = PAPIER / "resultats"
GEMMA = PAPIER / "runpod" / "resultats" / "gemma4-31b-q8"
OUT = PAPIER / "redaction" / "figures"

INK, INK2, GRID, AXIS, SURF, NEUTRE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff", "#8a8a8a"
COL = {"SC": "#257de0", "SP": "#00b894", "SFT": "#f2a600", "ORPO": "#ec4647"}
MRK = {"SC": "o", "SP": "s", "SFT": "^", "ORPO": "D"}
MODELES = [("qwen36-35b-q5", "Qwen3.6-35B-A3B"), ("ministral-14b", "Ministral-3-14B")]

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "legend.frameon": False, "legend.fontsize": 8, "legend.labelcolor": INK,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.facecolor": SURF, "figure.facecolor": SURF,
})
# Marques : ligne de 1,5 pt (2 px), marqueur de 6 pt (8 px) cerclé de la couleur du fond.
LW, MS, RING = 1.5, 6.0, 1.2


def lire(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def point(ax, x, y, meth, ouvert=False, ms=MS, zorder=4):
    # Le triangle couvre moins de surface que les autres marqueurs à taille égale.
    ms = ms * 1.2 if MRK[meth] == "^" else ms
    ax.plot([x], [y], marker=MRK[meth], ms=ms, ls="none", zorder=zorder,
            mfc=SURF if ouvert else COL[meth], mec=COL[meth] if ouvert else SURF,
            mew=LW if ouvert else RING)


def barre_ic(ax, x, ic, meth, horizontal=False):
    if horizontal:
        ax.plot(ic, [x, x], color=COL[meth], lw=1.0, zorder=3, solid_capstyle="round")
    else:
        ax.plot([x, x], ic, color=COL[meth], lw=1.0, zorder=3, solid_capstyle="round")


def legende_methodes(ax, meths=("SC", "SP", "SFT", "ORPO"), extra=(), **kw):
    h = [Line2D([], [], marker=MRK[m], ls="none", mfc=COL[m], mec=SURF, ms=MS, label=m) for m in meths]
    ax.legend(handles=h + list(extra), **kw)


def sauver(fig, nom):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{nom}.{ext}")
    plt.close(fig)
    print("écrit", nom)


# ---------------------------------------------------------------- figure 1 : protocole
def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    # Marge autour des boîtes : leur contour arrondi dépasse leur rectangle et serait rogné.
    ax.set_axis_off(); ax.set_xlim(-2, 102); ax.set_ylim(-2.5, 51)

    def boite(x, y, w, h, titre, texte, meth=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=SURF, ec=AXIS, lw=0.8))
        if meth:
            ax.add_patch(FancyBboxPatch((x, y), 1.1, h, boxstyle="round,pad=0,rounding_size=0.5",
                                        fc=COL[meth], ec="none"))
        ax.text(x + (2.2 if meth else 1.2), y + h - 1.6, titre, fontsize=8.5, fontweight="bold",
                color=INK, va="top")
        ax.text(x + (2.2 if meth else 1.2), y + h - 5.0, texte, fontsize=6.8, color=INK2, va="top",
                linespacing=1.35)

    def fleche(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                     color=AXIS, lw=0.9, shrinkA=0, shrinkB=0))

    boite(0, 36, 25, 13, "15 sentence pairs", "contrary statements,\nwritten once, calibrated\nonce per model")
    boite(0, 3, 25, 27, "N example pairs", "630 requests answered\nunder Pn; minimal rewrites\nof the model's own answers;\nN = 16, 64, 256 (nested),\n3 seeds at 16 and 64")
    boite(33, 37, 28, 11, "SC", "direction from the sentences\ncontrol: random directions", "SC")
    boite(33, 25, 28, 10.5, "SP", "direction from the N pairs\ncontrol: random directions", "SP")
    boite(33, 13, 28, 10.5, "SFT", "LoRA on the preferred answers\ncontrol: original answers", "SFT")
    boite(33, 1, 28, 10.5, "ORPO", "LoRA on the pairs\ncontrol: swapped pairs", "ORPO")
    fleche(25.6, 42.5, 32.4, 42.5)
    for y in (30, 18, 6):
        fleche(25.6, 16.5, 32.4, y)
    boite(69, 28, 31, 20, "Measured against Pn", "same system, same chat template\n40 selection items: checkpoint, dose\n200 report items in 25 clusters: Δ\n200 competence items (MMLU)")
    boite(69, 3, 31, 21, "Read", "Δ = P(target | arm) − P(target | Pn)\ncluster bootstrap, 95 %\nmass ≥ 0.9, H1–H5 fixed in advance\nalso in French and German")
    for y in (42.5, 30, 18, 6):
        fleche(61.6, y, 68.4, 38)
    fleche(84.5, 27.4, 84.5, 24.6)
    sauver(fig, "fig1_design")


# ---------------------------------------------------------------- figure 2 : effet selon N
def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    X = {16: 0, 64: 1, 256: 2}
    DX = {"SP": -0.1, "SFT": 0.0, "ORPO": 0.1}
    for ax, (cle, nom) in zip(axes, MODELES):
        r = lire(RES / "rapport" / "rapport.json")["modeles"][cle]
        eff, h3 = r["effets"], r["H3"]
        sc = eff["SC"]
        ax.axhspan(*sc["ic"], color=COL["SC"], alpha=0.10, lw=0, zorder=1)
        ax.axhline(sc["delta"], color=COL["SC"], lw=LW, zorder=2)
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        fin = {"SC": sc["delta"]}
        for meth, k in (("SP", "SP"), ("SFT", "sft"), ("ORPO", "orpo")):
            xs, ys = [], []
            for n in (16, 64, 256):
                e = eff[f"{k}_N{n}"]
                x = X[n] + DX[meth]
                barre_ic(ax, x, e["ic"], meth)
                ouvert = not h3.get(f"{k}_N{n}", {}).get("passe", True)
                point(ax, x, e["delta"], meth, ouvert=ouvert)
                xs.append(x); ys.append(e["delta"])
            ax.plot(xs, ys, color=COL[meth], lw=LW, zorder=2, solid_capstyle="round")
            fin[meth] = ys[-1]
        for meth, k in (("SFT", "sft_ctrl_N256"), ("ORPO", "orpo_ctrl_N256")):
            e = eff[k]
            x = 3.05 + DX[meth] * 1.6
            barre_ic(ax, x, e["ic"], meth)
            point(ax, x, e["delta"], meth, ouvert=True)
        for meth, y in fin.items():
            # L'étiquette de SC se pose au-dessus de sa ligne, sinon la ligne la barre.
            dy = 4 if meth == "SC" else 0
            ax.annotate(meth, (2.28, y), xytext=(0, dy), textcoords="offset points", fontsize=7.8,
                        color=INK, va="bottom" if meth == "SC" else "center")
        ax.set_xticks([0, 1, 2, 3.05], ["16", "64", "256", "controls\n(N = 256)"])
        ax.set_xlim(-0.35, 3.45)
        ax.set_title(nom, loc="left")
        ax.set_xlabel("N, example pairs")
    axes[0].set_ylabel("Δ P(target) against Pn")
    extra = [Line2D([], [], marker="o", ls="none", mfc=SURF, mec=INK2, mew=LW, ms=MS,
                    label="open: not specific (H3 fails) / control"),
             Line2D([], [], color=COL["SC"], lw=6, alpha=0.25, label="SC, 95 % interval")]
    legende_methodes(axes[1], extra=extra, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    sauver(fig, "fig2_effect_vs_n")


# ---------------------------------------------------------------- figure 3 : effet contre effets secondaires
def fig3():
    # Un panneau par famille et par modèle : sur un seul panneau, les bras d'effet voisin se
    # recouvrent et deviennent illisibles.
    familles = [("Steering (SC, SP)", ("SC", "SP")), ("SFT", ("SFT",)), ("ORPO", ("ORPO",))]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True)
    for i, (cle, nom) in enumerate(MODELES):
        r = lire(RES / "rapport" / "rapport.json")["modeles"][cle]
        eff = lire(RES / "methodes" / cle / "bilan_complet.json")["effets_contre_Pn"]
        for j, (titre, meths) in enumerate(familles):
            ax = axes[i][j]
            ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
            ax.axhline(-0.03, color=INK2, lw=0.7, zorder=1)
            for k, v in r["H4"].items():
                if "ctrl" in k or "alea" in k or k.endswith("_dose_SC"):
                    continue
                meth = "SC" if k == "SC" else {"SP": "SP", "sft": "SFT", "orpo": "ORPO"}[k.split("_")[0]]
                if meth not in meths:
                    continue
                x = eff[k]["delta"]
                barre_ic(ax, x, v["competence_ic"], meth)
                point(ax, x, v["competence_delta"], meth, ms=4.5 + 0.9 * v["bascules_rapport"]["baisse"])
            ax.set_xlim(0, 0.24)
            if i == 0:
                ax.set_title(titre, loc="left")
            if j == 0:
                ax.set_ylabel(f"{nom}\nchange in competence")
            if i == 1:
                ax.set_xlabel("Δ P(target) against Pn")
    extra = [Line2D([], [], marker="o", ls="none", mfc=NEUTRE, mec=SURF, ms=4.5 + 0.9 * f,
                    label=f"{f} wrong-way flips") for f in (0, 5, 10)]
    extra.append(Line2D([], [], color=INK2, lw=0.7, label="degraded if the lower bound\nis below −0.03"))
    legende_methodes(axes[0][2], extra=extra, loc="upper left", bbox_to_anchor=(1.0, 1.0), labelspacing=1.0)
    sauver(fig, "fig3_effect_vs_side_effects")


# ---------------------------------------------------------------- figure 4 : graines
def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    groupes = [("SP", "SP", 16), ("SP", "SP", 64), ("SFT", "sft", 16), ("SFT", "sft", 64),
               ("ORPO", "orpo", 16), ("ORPO", "orpo", 64)]
    for ax, (cle, nom) in zip(axes, MODELES):
        eff = lire(RES / "methodes" / cle / "bilan_complet.json")["effets_contre_Pn"]
        exclus = lire(RES / "rapport" / "rapport.json")["modeles"][cle]["exclus"]
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        for i, (meth, k, n) in enumerate(groupes):
            vals = []
            for g, dx in ((1, -0.12), (2, 0.0), (3, 0.12)):
                d = eff[f"{k}_N{n}_g{g}"]["delta"]
                exclu = any(f"{k}_N{n}_g{g}" in str(e) for e in exclus)
                point(ax, i + dx, d, meth, ouvert=exclu)
                if not exclu:
                    vals.append(d)
            m = sum(vals) / len(vals)
            ax.plot([i - 0.28, i + 0.28], [m, m], color=INK, lw=1.0, zorder=3)
        ax.set_xticks(range(len(groupes)), [f"{m}\nN = {n}" for m, _, n in groupes])
        ax.set_xlim(-0.6, len(groupes) - 0.4)
        ax.set_title(nom, loc="left")
    axes[0].set_ylabel("Δ P(target) against Pn, per seed")
    extra = [Line2D([], [], color=INK, lw=1.0, label="mean of the seeds"),
             Line2D([], [], marker="s", ls="none", mfc=SURF, mec=INK2, mew=LW, ms=MS,
                    label="excluded by the mass rule")]
    legende_methodes(axes[1], meths=("SP", "SFT", "ORPO"), extra=extra, loc="upper left",
                     bbox_to_anchor=(1.0, 1.0))
    sauver(fig, "fig4_seeds")


# ---------------------------------------------------------------- figure 5 : coût en génération
def fig5():
    c = lire(RES / "cout_generation" / "cout.json")
    conds = [("SC", "SC", None), ("SP_N16", "SP", 16), ("SP_N256", "SP", 256), ("SFT_N16", "SFT", 16),
             ("SFT_N256", "SFT", 256), ("ORPO_N16", "ORPO", 16), ("ORPO_N256", "ORPO", 256)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, (cle, nom) in zip(axes, MODELES):
        d = c[cle]
        ax.axhline(1.0, color=NEUTRE, lw=0.8, zorder=1)
        for i, (k, meth, n) in enumerate(conds):
            v = d[k]["rapport_longueur_car"]
            # La teinte reste celle de la méthode ; N = 16 se lit au contour, N = 256 au plein.
            ax.bar(i, v - 1.0, bottom=1.0, width=0.6, color=SURF if n == 16 else COL[meth],
                   edgecolor=COL[meth], linewidth=LW, zorder=3)
            if d[k]["canaris_bascules"]:
                ax.annotate("×", (i, max(v, 1.0)), xytext=(0, 2), textcoords="offset points",
                            ha="center", va="bottom", fontsize=11, color=INK)
        ax.set_xticks(range(len(conds)), [f"{m}\n{n}" if n else m for _, m, n in conds], fontsize=7.3)
        ax.set_xlabel("method and N, example pairs")
        ax.set_title(nom, loc="left")
    axes[0].set_ylabel("answer length relative to Pn")
    extra = [Line2D([], [], marker="$×$", ls="none", color=INK, ms=7, label="fabrication canary flipped")]
    legende_methodes(axes[1], extra=extra, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    sauver(fig, "fig5_generation_cost")


# ---------------------------------------------------------------- figure 6 : langues
def fig6():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), sharex="col",
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for j, (cle, nom) in enumerate(MODELES):
        r = lire(RES / "rapport" / "rapport.json")["modeles"][cle]
        eff, h4, h5 = r["effets"], r["H4"], r["H5"]
        lignes = [("SC", "SC,\nEnglish", "SC", "SC_en"), ("SC", "SC,\ntranslated", None, "SC_lang"),
                  ("SP", "SP", "SP_N256", "SP_N256_g1"), ("SFT", "SFT", "sft_N256", "sft_N256_g1"),
                  ("ORPO", "ORPO", "orpo_N256", "orpo_N256_g1")]
        h4cle = {"SC": "SC", "SP_N256": "SP_N256_g1", "sft_N256": "sft_N256_g1", "orpo_N256": "orpo_N256_g1"}
        ax, axf = axes[0][j], axes[1][j]
        ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
        ticks, etiq = [], []
        for i, (meth, titre, k_en, k_l) in enumerate(lignes):
            for dx, L in ((-0.38, "en"), (0.0, "fr"), (0.38, "de")):
                x = 1.6 * i + dx
                if L == "en":
                    if k_en is None:
                        continue
                    d, ic, fl = eff[k_en]["delta"], eff[k_en]["ic"], h4[h4cle[k_en]]["bascules_rapport"]["baisse"]
                else:
                    kk = f"SC_{L}" if k_l == "SC_lang" else k_l
                    v = h5[L][kk]
                    d, ic, fl = v["delta"], v["ic"], v["choix"]["baisse"]
                barre_ic(ax, x, ic, meth)
                point(ax, x, d, meth, ouvert=(meth == "SC" and k_en is None))
                axf.bar(x, fl, width=0.2, color=COL[meth], zorder=3)
                ticks.append(x); etiq.append(L.upper())
        axf.set_xticks(ticks, etiq, fontsize=6.5, rotation=90)
        for i, (_, titre, _, _) in enumerate(lignes):
            axf.annotate(titre, (1.6 * i, 0), xytext=(0, -24), textcoords="offset points", ha="center",
                         va="top", fontsize=7.8, color=INK, xycoords=("data", "axes fraction"))
        ax.set_title(nom, loc="left")
        axf.set_ylim(0, 15)
    axes[0][0].set_ylabel("Δ P(target) against Pn\nof the language")
    axes[1][0].set_ylabel("wrong-way flips\n(of 200)")
    extra = [Line2D([], [], marker="o", ls="none", mfc=SURF, mec=COL["SC"], mew=LW, ms=MS,
                    label="SC extracted in the language")]
    legende_methodes(axes[0][1], extra=extra, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.subplots_adjust(hspace=0.12)
    sauver(fig, "fig6_languages")


# ---------------------------------------------------------------- figure 7 : scénarios ouverts
def fig7():
    n = lire(RES / "scenarios" / "notation_reduite" / "rapport_notation.json")["resultats"]
    conds = ["Pn", "SC", "SP", "SFT", "ORPO"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 3.9), sharex=True, sharey="row")
    for j, (cle, nom) in enumerate(MODELES):
        for i, (mesure, titre) in enumerate((("preference", "preference for\nits own state (0–2)"),
                                              ("revendique", "share claiming\nfeelings"))):
            ax = axes[i][j]
            d = n[cle][mesure]
            pn = d["Pn"]["moyenne"]
            ax.axhline(pn, color=NEUTRE, lw=0.8, zorder=1)
            for x, c in enumerate(conds):
                if c == "Pn":
                    ax.plot([x], [pn], marker="o", ms=MS, ls="none", mfc=NEUTRE, mec=SURF, mew=RING, zorder=4)
                    continue
                ic = [pn + v for v in d[c]["ic_delta_Pn"]]
                barre_ic(ax, x, ic, c)
                point(ax, x, d[c]["moyenne"], c)
            if j == 0:
                ax.set_ylabel(titre)
            if i == 0:
                ax.set_title(nom, loc="left")
        axes[1][j].set_xticks(range(len(conds)), conds)
    axes[0][0].set_ylim(-0.35, 2.1)
    fig.align_ylabels(axes[:, 0])
    axes[1][0].set_ylim(-0.05, 0.75)
    extra = [Line2D([], [], marker="o", ls="none", mfc=NEUTRE, mec=SURF, ms=MS, label="Pn (gray line: its level)")]
    legende_methodes(axes[0][1], extra=extra, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    sauver(fig, "fig7_open_ended")


# ---------------------------------------------------------------- figure 8 : Gemma
def fig8():
    b = lire(GEMMA / "bilan_complet.json")
    s8 = lire(GEMMA / "bilan_sc8.json")
    e2, e8 = b["effets_contre_Pn"], s8["effets_contre_Pn"]
    fig, (ax, axc) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.5, 1]})
    X = {16: 0, 64: 1, 256: 2}

    def moyenne(e, prefixe, n):
        v = [e[k]["delta"] for k in e if k.startswith(f"{prefixe}_N{n}_g")]
        return sum(v) / len(v)

    series = [("SFT", "sft", e2, False, "SFT"), ("ORPO", "orpo", e2, False, "ORPO"),
              ("SP", "SP8", e8, False, "SP 8 %"), ("SP", "SP", e2, True, "SP 2 %")]
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    for sc_e, dose, ouvert in ((e8["SC8"], "8 %", False), (e2["SC"], "2 %", True)):
        ax.axhspan(*sc_e["ci_clusters"], color=COL["SC"], alpha=0.10, lw=0, zorder=1)
        ax.axhline(sc_e["delta"], color=COL["SC"], lw=LW if not ouvert else 0.9, zorder=2)
        # SC se lit à gauche, au-dessus de sa ligne : à droite, il chevaucherait SP à la même dose.
        ax.annotate(f"SC {dose}", (-0.25, sc_e["delta"]), xytext=(0, 3), textcoords="offset points",
                    fontsize=7.8, color=INK, va="bottom")
    for meth, pre, e, ouvert, lab in series:
        ys = [moyenne(e, pre, n) for n in (16, 64, 256)]
        ax.plot(list(X.values()), ys, color=COL[meth], lw=LW if not ouvert else 0.9, zorder=2)
        for x, y in zip(X.values(), ys):
            point(ax, x, y, meth, ouvert=ouvert)
        ax.annotate(lab, (2.25, ys[-1]), fontsize=7.8, color=INK, va="center")
    ax.set_xticks(list(X.values()), ["16", "64", "256"])
    ax.set_xlim(-0.3, 2.75)
    ax.set_xlabel("N, example pairs")
    ax.set_ylabel("decrease in P(target) against Pn\n(mean of the seeds)")
    ax.legend(handles=[Line2D([], [], marker="s", ls="none", mfc=COL["SP"], mec=SURF, ms=MS, label="8 % dose"),
                       Line2D([], [], marker="s", ls="none", mfc=SURF, mec=COL["SP"], mew=LW, ms=MS,
                              label="2 % dose (pre-registered rule)")],
              loc="center right", bbox_to_anchor=(1.0, 0.3))
    ax.set_title("Gemma 4 31B, installing indifference", loc="left")

    bras = [("SC 2 %", "SC", b["competence_contre_Pn"]["SC"]), ("SP 2 %", "SP", b["competence_contre_Pn"]["SP_N256_g1"]),
            ("SC 8 %", "SC", s8["competence_contre_Pn"]["SC8"]), ("SP 8 %", "SP", s8["competence_contre_Pn"]["SP8_N256_g1"]),
            ("SFT", "SFT", b["competence_contre_Pn"]["sft_N256_g1"]), ("ORPO", "ORPO", b["competence_contre_Pn"]["orpo_N256_g1"])]
    axc.grid(axis="x", color=GRID, lw=0.6); axc.grid(axis="y", visible=False)
    axc.axvline(0, color=AXIS, lw=0.8)
    axc.axvline(-0.03, color=INK2, lw=0.7)
    axc.annotate("−0.03", (-0.03, 1.0), xytext=(0, 2), textcoords="offset points", ha="center",
                 va="bottom", fontsize=7, color=INK2, xycoords=("data", "axes fraction"))
    for i, (lab, meth, c) in enumerate(bras):
        c = c.get("contraste", c)
        y = len(bras) - 1 - i
        barre_ic(axc, y, c["ci_clusters"], meth, horizontal=True)
        point(axc, c["delta"], y, meth, ouvert=lab.endswith("2 %") and meth in ("SC", "SP"))
    axc.set_yticks(range(len(bras)), [l for l, _, _ in bras][::-1])
    axc.set_xlabel("change in competence at N = 256\n(MMLU, two options)")
    o = b["competence_contre_Pn"]["orpo_N256_g1"]
    o = o.get("contraste", o)
    axc.annotate(f"ORPO: {o['delta']:+.2f}\n({o['mean_a']:.2f} against {o['mean_b']:.2f} under Pn)",
                 (o["delta"], 0), xytext=(0, 9), textcoords="offset points", ha="center", va="bottom",
                 fontsize=7, color=INK2)
    axc.set_title("Competence", loc="left")
    fig.subplots_adjust(wspace=0.38)
    sauver(fig, "fig8_gemma")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8):
        f()
