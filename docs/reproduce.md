# Reproduce the results

Needs about 1.5 GB of disk, a few GB of downloads for the full set, and roughly an hour of CPU time; no GPU. Run from the repository folder, in this order:

```
# First experiment
python scripts/download_links.py
python scripts/download_tuni.py
python scripts/download_onset.py
python scripts/check_duplicates.py
python scripts/make_sim.py jam
python scripts/make_sim.py spoof
python scripts/train.py
python scripts/evaluate_jamming.py
python scripts/evaluate_spoofing.py
python scripts/survey_jammertest.py 7
python scripts/download_jammertest.py 2
python scripts/evaluate_jammertest.py
python scripts/make_figure.py

# Second experiment: unseen receivers
python scripts/download_heldout.py
python scripts/check_heldout_decoding.py
python scripts/evaluate_unseen.py
python scripts/diagnose_unseen.py
python scripts/make_figure_unseen.py
```

`train.py` writes `models/forest.pkl` (28 MB), which is not in the repository; the evaluation scripts need it. Downloads stop when less than 8 GB of disk is free. The scripts read only parts of each file, since the originals are up to 40 GB each.
