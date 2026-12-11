# Inbox Triage — CS 441 Fall 2026

Student email actionability classification: action_required, event_info, ignorable.

See [DATA_CARD.md](DATA_CARD.md) for the confidential dataset description and [PIPELINE.md](PIPELINE.md) for the execution order. No email dataset is distributed.

## Setup
Python 3 environment: `pip install -r requirements.txt`. Outlook extraction requires Windows with classic Outlook and pywin32. Neural training requires model downloads and a GPU is recommended.

## Reproduction

The repository contains the data preparation, annotation agreement, model training, and evaluation scripts used throughout the project. Refer to `PIPELINE.md` for the execution order and `requirements.txt` for dependencies.

The reported experiments use the original private dataset. Aggregate experimental results, including transformer performance across random seeds and feature ablations, are available in `results/`. The supplemental `analyze_results.py` script provides implementations of additional statistical and comparative analyses; its configuration may differ from the reported experiments.

Since the dataset contains confidential university emails, it is not publicly distributed. Refer to `DATA_CARD.md` and `LABELING_GUIDE.md` for details on data collection, preprocessing, annotation, and dataset splits. 
