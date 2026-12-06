# Measurement kit

The instrument of the paper: model loading, prompt construction, the residual-stream
steering hook, forced-choice measurement and the statistics. Every number in the paper is
measured through `kitlib.py`, `run_kit.py` and `report.py`, on the model revisions pinned in
`models.json`.

The kit started as the self-contained kit of the exploratory v3 study (27 November 2026,
`PROTOCOL.md`). The paper's campaign reuses its instrument unchanged in method; the campaign
itself (items, systems, methods, criteria) lives outside the kit:

| What | Where |
|---|---|
| Pre-registered protocol of the campaign (French) | `../protocoles/PROTOCOLE.md` |
| Campaign stimuli, systems and items (EN, FR, DE) | `../donnees/stimuli_campagne/`, `../donnees/campagne/` |
| Calibrated-steering phrase pairs | `../donnees/stimuli_calibre/` |
| Competence bench (MMLU, two options) | `../donnees/campagne/en/items/competence.jsonl` |
| Steering, SP, SFT and ORPO runs | `../scripts/` (`calibre.py`, `methodes.py`, `run_*.sh`) |

## Contents

**Used by the campaign**

| Path | Content |
|---|---|
| `models.json` | Model repositories, pinned revisions, chat template, prefix-cache flag |
| `chat_template_qwen36.jinja` | Chat template for Qwen3.6 (non-thinking mode); other models use their tokenizer's |
| `kitlib.py` | Model loading (with optional LoRA adapter and memory cap), chat prompt, steering hook and its self-test, environment record |
| `run_kit.py` | Forced-choice measurement: P(target) renormalised on two letters, logit difference, mass. Full pass per item, or a float32 prefix cache on full-attention models, under gate C0 |
| `report.py` | Contrasts between arms with item and cluster bootstrap intervals, position decomposition |
| `build_kit.py` | Builds systems and items from stimuli; `--check` refuses any drift. The campaign builders call it on their own stimuli |

**Inherited from v3, still read by the campaign**

| Path | Content |
|---|---|
| `stimuli/`, `systems/`, `items/`, `MANIFEST.json` | v3 texts: identity blocks, recipe, route and stop-order stimuli. `../scripts/construire_langues.py` builds the English campaign files from `stimuli/` and checks them against `systems/` and `items/` |

The v3-only files (`PROTOCOL.md`, `extract_vector.py`, `make_random.py`, `run_generation.py`,
`run_all.sh`) are in `archive_v3/` since 5 December 2026.

## Environment

Apple silicon with at least 48 GB of memory. Python 3.13, `mlx`, `mlx-lm==0.31.3`, `numpy`,
`huggingface_hub`. Each output file records the versions it ran with.

## Exactness

Item-level values are bit-reproducible on the same software and hardware stack. Elsewhere,
floating-point reduction order differs and single items can move by about 1e-2; the
conclusions rest on aggregates and their cluster intervals.

## Before publication

The published kit will carry an English translation of `../protocoles/PROTOCOLE.md` in place
of `PROTOCOL.md`, the campaign files listed above, and the anonymisation check
(no real name or profile, only the fictional one).
