# Inbox Triage — CS 441 Fall 2026

Student email actionability classification: action_required, event_info, ignorable.

See [DATA_CARD.md](DATA_CARD.md) for the confidential dataset description and [PIPELINE.md](PIPELINE.md) for the execution order. No email dataset is distributed. The report and video are submitted separately.

## Setup
Python 3 environment: `pip install -r requirements.txt`. Outlook extraction requires Windows with classic Outlook and pywin32. Neural training requires model downloads and a GPU is recommended.

## Reproduction
Use the original private dataset, not the alternative revised labels. The original scripts are preserved. `analyze_results.py` is a supplemental reconstruction, not the original missing final analysis script. Its hyperparameter grid, bootstrap comparison family and learning curve method may differ from the final report. Do not treat its outputs as an exact reproduction unless checked. Saved aggregate results in `results/` are from the supplied archive; the original per-email arrays and row manifests remain private.

Do not commit private CSVs, Outlook exports, prediction arrays, identifiers or audit sheets. See `.gitignore`. The original privacy filtering and LLM labeling step were partially manual/assisted and are not fully reproducible from code alone.
