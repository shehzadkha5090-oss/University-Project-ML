# Project 12 — Model Calibration Lab

**Objective:** Assess calibration of a classifier, apply Platt scaling and isotonic regression, and measure calibration improvement quantitatively.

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
Conclusion: lower Brier / log loss / ECE after calibration = better-calibrated probabilities, even if accuracy
barely moves. Isotonic is more flexible but needs more data; Platt is safer on smaller samples.
