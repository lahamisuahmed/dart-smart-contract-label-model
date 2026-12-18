# DART: learning which analyser to trust

Code and results for *Learning Which Analyser to Trust: A Dependency-Aware Label Model with a CPU Code View for Smart
Contract Vulnerability Labelling* (H. L. Ahmed, N. I. Mahmud, M. A. Suleiman, S. Y. Ibrahim, J. C. Nwaukwa;
5th International Conference of the Nigerian Society of Physical Sciences, 2027).

## What it does
For each vulnerability class, the votes of 19 smart contract analysers (SmartBugs 2.0) are combined by a label model
that learns each analyser's reliability without human labels:

| Module | Content |
|---|---|
| `dart/data.py` | Streams the replication package of Salzano et al. (Empirical Software Engineering, 2026) over HTTPS into memory: source code, manual line-level labels, analyser findings, GPT-4o detections. Nothing is downloaded to disk. |
| `dart/labelmodels.py` | At-least-k and majority rules, Dawid-Skene, power-based voting (MultiTagging, 2024), and DART: residual dependence between analysers, tool families, family-factored latent class model with tool failures marginalised. |
| `dart/features.py` | CPU code view: abstracted token n-grams and 37 security-pattern features. |
| `dart/detector.py` | Soft-label detector (logistic regression + gradient boosting), duplicate-aware groups and cross-fitting. |
| `run.py` | Full experiment: label models, co-training with the code view, code-only detectors, evaluation against human labels, paired bootstrap tests. |
| `results/` | Outputs of the run reported in the paper (2,694 s on a 4-core laptop CPU, no GPU). |

## Run
```
pip install -r requirements.txt
python run.py
```
Results are written to `results/`. Per-seed checkpoints let an interrupted run resume.

## Main results (macro-averaged over eight classes, against human labels, 2,167 contracts)

| Method | Macro-F1 | Macro-AUROC |
|---|---|---|
| Majority vote | 0.404 | – |
| Best single analyser (Conkas) | 0.392 | – |
| Power-based voting (fitted on human labels) | 0.300 | – |
| Dawid-Skene | 0.444 | 0.848 |
| DART (tools only) | 0.442 | 0.843 |
| DART (tools + code) | 0.381 | 0.869 |

On the 533 contracts where GPT-4o was run, GPT-4o reaches 0.289 and Dawid-Skene 0.463.
