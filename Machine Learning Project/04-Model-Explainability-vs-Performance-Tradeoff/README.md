# Project 04 — Model Explainability vs Performance Tradeoff

**Objective:** Apply permutation importance to a black-box model, replace it with an interpretable model, and quantify performance loss vs explainability gain.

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
Conclusion: report the accuracy / ROC-AUC gap between RandomForest and the interpretable models above.
Explainability gain = a readable rule set / direct coefficients, at the cost of that measured gap — not a guessed gap.
