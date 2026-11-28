# Project 20 — End-to-End ML System Design

**Objective:** Translate a vague business problem into an ML formulation, design the data pipeline, select models and metrics, and justify all assumptions and tradeoffs.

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
MODEL CARD — End-to-End System
  Problem: flag at-risk students after the midterm, before the final exam.
  Prediction point: after MidtermScore is known; FinalExamScore is NOT an input.
  Target: Result (Fail = at-risk, 9.87% of students).
  Deployment: batch scores after each midterm; advisors review Fail-probability > threshold, not the raw score alone.
  Monitoring (required, not optional): monthly PSI on Attendance / Midterm / StudyHours, calibration (Brier),
    per-Department and per-Gender error rates, and a retrain trigger on sustained drift (see Project 18).
  Risks / limits: scores in this file are weakly correlated with each other, so real-world accuracy may differ;
    fairness must be re-checked on each retrain (see Project 06); no automated punitive action on a prediction alone.
  Recommendation: deploy the model whose printed Fail recall + F1 above is best, with the interpretable model
    kept as the explanation / fallback model if the gap is small.
