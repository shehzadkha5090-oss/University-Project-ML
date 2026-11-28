# Project 20 — End-to-End ML System Design — Report

## Objective
Translate a vague business problem into an ML formulation, design the data pipeline, select models and metrics, and justify all assumptions and tradeoffs.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
Business problem (chosen and stated explicitly): 'flag at-risk students early enough to intervene'. LEAKAGE RULE for this system: only pre-final features may be used (Attendance, Assignment, Quiz, Midterm, StudyHours, PreviousGPA, background). FinalExamScore is EXCLUDED — it is not known early, and using it would repeat Project 01's leak in production.

## What happened in this code
**Formulation:** binary classification, target = Result (Pass/Fail), prediction point = after the midterm, before the final. **Pipeline:** validation -> leakage-free preprocessing (fitted on train only) -> model -> calibrated probabilities -> threshold chosen by Fail-recall cost -> monitoring (PSI, calibration drift, per-group error). **Metrics:** primary = Fail recall + Fail F1 + PR-AUC (accuracy alone hides at-risk misses); secondary = ROC-AUC, calibration (Brier). **Tradeoffs:** interpretable Logistic Regression for advisor-facing explanations vs Random Forest for accuracy; this prototype runs both and recommends by the printed gap.

The notebook loads the dataset, builds the features, runs the method for this project,
prints the results below, and draws the graph at the end of the code.

## Results (printed output, Colab run)
```text
Drive already mounted at /content/drive; to attempt to forcibly remount, call drive.mount("/content/drive", force_remount=True).
Dataset path used: /content/drive/MyDrive/ML_Lab_Projects/Dataset/student_dataset.csv
Dataset loaded successfully. Shape: (10000, 18)
Shape: (10000, 18)

Columns: ['StudentID', 'StudentName', 'Gender', 'Age', 'Department', 'Semester', 'Attendance', 'AssignmentScore', 'QuizScore', 'MidtermScore', 'FinalExamScore', 'StudyHoursPerDay', 'PreviousGPA', 'Extracurricular', 'InternetAccess', 'FamilyIncome', 'SleepHours', 'Result']

Dtypes:
 StudentID            object
StudentName          object
Gender               object
Age                   int64
Department           object
Semester              int64
Attendance            int64
AssignmentScore       int64
QuizScore             int64
MidtermScore          int64
FinalExamScore        int64
StudyHoursPerDay    float64
PreviousGPA         float64
Extracurricular      object
InternetAccess       object
FamilyIncome         object
SleepHours          float64
Result               object
dtype: object

Missing values per column:
 StudentID           0
StudentName         0
Gender              0
Age                 0
Department          0
Semester            0
Attendance          0
AssignmentScore     0
QuizScore           0
MidtermScore        0
FinalExamScore      0
StudyHoursPerDay    0
PreviousGPA         0
Extracurricular     0
InternetAccess      0
FamilyIncome        0
SleepHours          0
Result              0
dtype: int64

Target (Result) counts:
 Result
Pass    9013
Fail     987
Name: count, dtype: int64

Target proportions:
 Result
Pass    0.9013
Fail    0.0987
Name: proportion, dtype: float64

Numeric summary:
             Age  Semester  Attendance  AssignmentScore  QuizScore  MidtermScore  FinalExamScore  StudyHoursPerDay  PreviousGPA  SleepHours
count  10000.00  10000.00    10000.00         10000.00   10000.00      10000.00        10000.00          10000.00     10000.00    10000.00
mean      21.52      4.48       70.01            67.27      65.14         62.55           62.55              5.21         2.75        6.50
std        2.29      2.29       17.75            19.06      20.44         22.01           21.87              2.74         0.72        1.44
min       18.00      1.00       40.00            35.00      30.00         25.00           25.00              0.50         1.50        4.00
25%       20.00      2.00       55.00            51.00      48.00         44.00           44.00              2.80         2.12        5.30
50%       22.00      4.00       70.00            67.00      65.00         62.00           63.00              5.20         2.74        6.50
75%       24.00      6.00       85.00            84.00      83.00         82.00           82.00              7.60         3.37        7.70
max       25.00      8.00      100.00           100.00     100.00        100.00          100.00             10.00         4.00        9.00
LogisticRegression (interpretable, advisor-facing): Accuracy=0.9292 ROC-AUC=0.9550 PR-AUC(Fail)=0.6965 Fail Recall=0.4534 Fail F1=0.5586
  3-fold CV ROC-AUC on train: 0.9429 (+/- 0.0011)
RandomForest (accuracy candidate): Accuracy=0.9164 ROC-AUC=0.9341 PR-AUC(Fail)=0.6296 Fail Recall=0.1862 Fail F1=0.3056
  3-fold CV ROC-AUC on train: 0.9210 (+/- 0.0018)
```

## Conclusions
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

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
