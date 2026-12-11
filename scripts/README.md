# Scripts

One script per step of `../protocoles/PROTOCOLE.md`; each `run_*.sh` logs to
`../resultats/<step>/run_*.log` and resumes where it stopped. `commun.sh` (sourced by the
launchers) sets the paths from its own location, `PY` (default `python3`) and `HF_HOME`.

| Step (§11) | Launcher | Code | Role |
|---|---|---|---|
| 0 | — | `compat_modele.py` | Compatibility of a model with the kit, without loading weights |
| 1 | — | `construire_demandes.py`, `construire_langues.py`, `construire_competence.py`, `preparer_phase1.py` | Built files of `donnees/campagne/`; `--check` refuses any drift |
| 1 | `run_phase1.sh` | `phase1.py` | Landmarks, gates, layer norms; `phase1.py` is also the measurement session imported by the others |
| 1.6-1.7 | `run_calibre.sh`, `run_sonde.sh` | `calibre.py`, `sonde_dose.py` | Calibrated steering: extraction, screening, confirmation, dose probe |
| 1.8 | `run_pn.sh` | `generer_paires.py`, `reecritures.py` | Answers under Pn, split of the requests, minimal rewrites, gates D1 to D4 |
| 1.9 | `run_pilote.sh` | `methodes.py`, `delta_blocs.py` | Pilot on Ministral |
| 2 | `run_phase2.sh`, `run_sp20.sh` | `methodes.py` | Full plan: SP, SFT, ORPO, measurement, balance; Ministral SP at 20 % (§13) |
| 3 | `run_phase3.sh` | `langues.py` | French and German |
| 4 | `run_phase4.sh` | `generer_scenarios.py`, `construire_notation.py`, `lire_notation.py`, `renvois_soi.py` | Open scenarios, blind rating page, reading of the ratings, self-reference count |
| §7.2 | `run_cout.sh` | `cout_generation.py` | Generation cost |
| report | — | `rapport_final.py` | Verdicts H1 to H5, no model |
| complement (§13, 9 Dec.) | `run_graine2.sh` | `methodes.py`, `graine2.py` | Second seed of SFT and ORPO at N = 256 on the 35B, and its reading without a model |
| complement (§13, 10 Dec.) | `run_gsm8k.sh` | `gsm8k.py` | Competence in generation on 250 GSM8K problems, 35B; `construire --check` refuses any drift of the bench |
| figures | — | `figures.py` | Figures of the paper, no model; separate environment (`requirements-figures.txt`) |

`delta_blocs.py` makes the 35B's linear attention and MoE routing differentiable for training.
