# Project 06 — Bias & Fairness Evaluation Lab

**Objective:** Measure demographic parity and equalized odds for a binary classifier, identify bias sources, and apply a fairness mitigation technique.

## Files in this folder
- `main.ipynb` — the full code for this project, as a Colab notebook. Open it in Google Colab and choose Runtime > Run all.
- `REPORT.md` — conclusions, what happened in the code, what to do in the code, and the full printed results.
- `output/` — graph picture(s) only, produced by the Colab run:
  - `graph.png`

## Dataset
`../Dataset/student_dataset.csv` (10,000 students). The code also accepts the
Google Drive path `/content/drive/MyDrive/ML_Lab_Projects/Dataset/student_dataset.csv`
when run in Colab.

## Key result
Conclusion: compare the parity / equalized-odds gaps above with the accuracy cost of each mitigation.
Removing Gender does not guarantee fairness if proxies (Department, etc.) remain — the metrics, not the feature list, are the test.
