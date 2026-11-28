# Project 19 — Error Analysis & Model Debugging

**Objective:** Perform systematic error analysis, identify failure modes, and propose data or model fixes and validate them.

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
Conclusion: adopt only the fix whose printed Fail F1 / accuracy actually improved on this test set,
and name the failure mode it addresses (e.g. high-FN in a department, or borderline-score students).
