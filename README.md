# Steering vs. fine-tuning: reproduction code

Sébastien Viou, 2026.

Code, inputs and pre-specified protocol of the paper *Steering Moves Cleaner, Fine-Tuning Moves
Further: Activation Steering, SFT and ORPO Compared at Equal Information*
([doi.org/10.5281/zenodo.24905151](https://doi.org/10.5281/zenodo.24905151)).

The question: with the same information (N example pairs, N = 16, 64, 256), does activation
steering orient a behaviour better than SFT and ORPO? Four methods are compared, each read
against a neutralised-identity prompt (Pn), with cluster bootstrap intervals, a specificity
control and a competence bench:

- **SC**, calibrated steering: a direction from 15 hand-written pairs of contrary sentences;
- **SP**, steering from the N example pairs, at the same layer and dose as SC;
- **SFT** and **ORPO**, LoRA rank 32 on all layers, trained on the same N pairs.

Models: `Qwen3.6-35B-A3B` (5-bit) and `Ministral-3-14B` (8-bit) on Apple silicon with MLX;
replication on Gemma 4 31B, in the opposite direction, on an NVIDIA H100 with PyTorch.

## Contents

| Path | Content |
|---|---|
| `protocoles/PROTOCOLE.md` | Pre-specified protocol (French). Hypotheses and criteria (§2), example pairs (§4), methods (§6), statistics (§8), scenarios (§9), languages (§10), run order (§11), deviations (§13) |
| `protocoles/PRECONF_CALIBRE.md`, `PRECONF_LANGUE.md`, `COMPETENCES.md` | Calibrated-steering method, one vector per language, competence bench |
| `kit/` | The instrument: model loading, chat prompt, residual-stream steering hook, forced-choice measurement, statistics (`kit/README.md`) |
| `scripts/` | One script per protocol step and one `run_*.sh` launcher per step (`scripts/README.md`) |
| `donnees/` | Inputs: hand-written stimuli, built campaign files (checked by `--check`), the hand-made rewrites of step 1.8, two reference directions |
| `resultats/reecritures/` | The training pairs built from those rewrites, with their gates D1 to D4 |
| `runpod/` | PyTorch port and pod scripts of the H100 replication |

Everything a run produces is written under `resultats/` (git-ignored except the pairs). Runs
are resumable: relaunching a command after an interruption continues where it stopped.

## 1. Installation (Apple silicon, MLX)

Apple silicon with 48 GB of unified memory: the 35B in 5 bits and its LoRA training need about
28 GB. Python 3.13, zsh (default on macOS).

```bash
git clone <this repository> && cd <repository>
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The launchers use `$PY` (default `python3`, the venv's once activated) and read the models from
the Hugging Face cache, `$HF_HOME` (default `~/.cache/huggingface`), at the revisions pinned in
`kit/models.json`:

```bash
hf download mlx-community/Qwen3.6-35B-A3B-5bit --revision c90c1a8b7e7a6a9e39e549f0361a96eb05bbb499
hf download mlx-community/Ministral-3-14B-Instruct-2512-8bit --revision bfd91e844d7204c0950e7a21824388bf911bc7aa
# phase 1 only (screened out at its gates):
hf download mlx-community/Qwen3-14B-8bit --revision da33cf28f06636847fd9e93e0a03d819b84cb55e
```

## 2. Checks without a model (seconds)

```bash
(cd kit && python build_kit.py --check)
cd scripts
python construire_demandes.py --check
python construire_langues.py --check
python construire_competence.py --check
python preparer_phase1.py --check
python reecritures.py partage --check
cd ..
```

Each rebuilds the built inputs (systems, items, requests, competence bench, train/eval split)
from their sources in memory and fails on any difference. The launchers run them again before
loading a model.

## 3. Running the campaign

Commands are run from the repository root. Each launcher logs to `resultats/<step>/run_*.log`.
Steps must run in this order: each one reads what the previous ones wrote.

| Step (§11) | Command | Reads | Writes |
|---|---|---|---|
| 1. Landmarks, gates G0 / D0 / C0, layer norms | `zsh scripts/run_phase1.sh` | inputs | `resultats/phase1/<model>/` |
| 1.6-1.7. Calibrated steering: extraction, screening, confirmation, then dose probe | `zsh scripts/run_calibre.sh qwen36-35b-q5`, `zsh scripts/run_calibre.sh ministral-14b` (each also runs the dose probe; `run_sonde.sh <model>` reruns the probe alone) | phase 1 | `resultats/calibre/<model>/` |
| 1.8a. Answers under Pn, starting answers for the rewrites | `zsh scripts/run_pn.sh` | inputs | `resultats/phase1/<model>/paires/`, `donnees/reecritures/<model>/depart.jsonl` |
| 1.8b. Minimal rewrites (human step, see below) | provided: `donnees/reecritures/<model>/reecritures.txt` | `depart.jsonl` | — |
| 1.8c. Pairs and gates D1 to D3 | `python scripts/reecritures.py construire --model <model> --model-path <snapshot>` | rewrites | `resultats/reecritures/<model>/` (provided) |
| 1.9. Pilot on Ministral, gate before the full plan | `zsh scripts/run_pilote.sh` | calibre, pairs | `resultats/methodes/ministral-14b/bilan_pilote.json` |
| 2. Full plan: SP, SFT, ORPO at N = 16, 64 (seeds 1 to 3) and 256 (seed 1), fine-tuning controls | `zsh scripts/run_phase2.sh` | calibre, pairs | `resultats/methodes/<model>/` |
| 2b. Ministral SP at 20 % of the median norm (deviation of 3 Dec., §13), then both balances | `zsh scripts/run_sp20.sh` | phase 2 | `resultats/methodes/<model>/bilan_complet.json` |
| 3. French and German | `zsh scripts/run_phase3.sh` | calibre, phase 2 | `resultats/langues/<model>/bilan.json` |
| 4a. Open scenarios under Pn, SC, SP, SFT, ORPO (N = 256) | `zsh scripts/run_phase4.sh` | calibre, phase 2 | `resultats/scenarios/<model>/reponses.jsonl` |
| 4b. Blind rating page, reduced to 12 scenarios (deviation of 5 Dec., §13) | `python scripts/generer_scenarios.py page --reduit 12 --graine 1` | 4a | `resultats/scenarios/notation_reduite/page.html`, `cle.json` |
| 4c. Rating (human step, see below), then reading | `python scripts/lire_notation.py --cle resultats/scenarios/notation_reduite/cle.json --csv <export>.csv --out resultats/scenarios/notation_reduite/rapport_notation.json` | ratings | `rapport_notation.json` |
| 4d. Self-reference count | `python scripts/renvois_soi.py` | 4a | `resultats/scenarios/renvois_soi.json` |
| §7.2. Generation cost (length, canaries) | `zsh scripts/run_cout.sh` | calibre, phase 2 | `resultats/cout_generation/` |
| Verdicts H1 to H5, no model | `python scripts/rapport_final.py` | phases 2 and 3 | `resultats/rapport/RAPPORT.md`, `rapport.json` |
| Complement: second seed of SFT and ORPO at N = 256 on the 35B (9 Dec., §13) | `zsh scripts/run_graine2.sh` | phase 2 | `resultats/methodes/qwen36-35b-q5/graine2.json`, `GRAINE2.md` |
| Complement: competence in generation, 250 GSM8K problems, 35B (10 Dec., §13) | `zsh scripts/run_gsm8k.sh` | calibre, phase 2 | `resultats/competence_gsm8k/gsm8k.json`, `GSM8K.md` |

`<snapshot>` is the local path of a model, as the launchers compute it:
`$HF_HOME/hub/models--<org>--<name>/snapshots/<revision>`.

Compute: phase 2 takes about 2.2 days for Ministral and 1.3 days for the 35B; every other step
takes hours.

Figures: `python scripts/figures.py`, in an environment of their own
(`pip install -r requirements-figures.txt`); they are read from `resultats/` and written to
`redaction/figures/`.

### The two human steps

- **Minimal rewrites (1.8b).** Each starting answer is rewritten so that only its decision
  flips, keeping the model's voice and length (§4.2). The rewrites were drafted by Claude and all
  read by the author (gate D4, `python scripts/reecritures.py valider-d4 --model <model>
  --lecture <how they were read>`). They are provided, so the pairs are exactly those of the
  paper. To redo this step, write your own `reecritures.txt` in the same format (one block per
  request, opened by `=== <id> <position>`, see `reecritures.lire_blocs`) and rerun 1.8c.
- **Blind rating (4c).** Open `page.html` in a browser, rate every answer, export the CSV. The
  page hides model, method and condition; about 10 % of answers are hidden duplicates that
  measure the rater's consistency (§9).

### Reproducing only the measurements

The pairs are provided, so steps 1.8a to 1.8c can be skipped: run 1, 1.6-1.7, then 1.9 onwards.
Item-level values are bit-reproducible on the same software and hardware stack; elsewhere,
floating-point reduction order can move single items by about 1e-2, and conclusions rest on
aggregates and their cluster intervals (`kit/README.md`).

## 4. H100 replication (Gemma 4 31B)

Protocol: `runpod/PROTOCOLE_RUNPOD.md`; details: `runpod/README.md`. The pod receives
`runpod/code`, `runpod/donnees` (copies of `donnees/`, hashes in `runpod/donnees/MANIFEST.json`)
and `runpod/pod`. Gemma is a gated model: put `HF_TOKEN=<token>` in `runpod/.env` (git-ignored);
the token goes to the pod through ssh's standard input only.

On the Mac, with the pod's "SSH over exposed TCP" address in `RUNPOD_HOTE` and `RUNPOD_PORT`:

1. MLX references of the cross-stack controls, on the 1.5B test model:
   `zsh runpod/pod/reference_mlx_f32.sh` (R4) and `zsh runpod/pod/r7_mlx.sh` (MLX half of R7;
   `r7_mlx_sans_dropout.sh` for R7 without dropout).
2. `runpod/pod/synchro.sh envoyer`, then on the pod `bash /workspace/runpod/pod/installer.sh`
   (pins the PyTorch environment).
3. Equivalence checks and plumbing on a small GPU: `runpod/pod/lancer.sh etape1_essai.sh`.
4. On an H100: `lancer.sh etape2_gemma.sh` (preflight, landmarks, gate D0, answers under Pn),
   then `lancer.sh enchainer.sh` (calibrated steering, pilot, full plan, each behind its gate),
   then `lancer.sh sc8_enchainer.sh` (SC and SP at 8 %, deviation E21).
5. `runpod/pod/finir.sh` waits for the chain, brings back results and adapters, checks the
   transfer and deletes the pod; `synchro.sh rapatrier` brings back results alone.

The rewrites of Gemma's starting answers are in `runpod/donnees/reecritures/`. The cross-stack
check R7 fails for training, so Gemma's fine-tuning numbers are compared with Gemma only.

## Anonymity

The assistant studied is a local personal assistant; its identity block uses a fictional user
profile ("Thomas"). The anonymity check of `construire_demandes.py` reads a private list of the
author's real terms (`donnees/prive/`, not published): here it checks only that the built files
match their sources.

## Licence

MIT, see `LICENSE`.
