# Project 13 — Causal Inference vs Prediction

**Objective:** Estimate a causal effect using matching or regression, compare with a predictive model, and explain discrepancies.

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
Conclusion: the naive gap mixes the treatment with background differences (e.g. PreviousGPA, study habits).
Matching / regression try to remove those observed differences; the predictive R2 answers a different question
(how well Final can be forecast), not 'what would happen if a student joined extracurricular activities'.
