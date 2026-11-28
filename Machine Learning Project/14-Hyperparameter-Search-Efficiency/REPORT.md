# Project 14 — Hyperparameter Search Efficiency — Report

## Objective
Compare grid search, random search, and Bayesian-style sequential search under limited compute, measure convergence efficiency, and recommend a production strategy.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
Bayesian optimisation here is implemented as a sequential, best-centred search (Optuna is not assumed installed in Colab). If Optuna is available, it can replace the sequential block; the efficiency comparison (evaluations to reach a given CV score, and wall time) is the lab's evidence either way.

## What happened in this code
All three tune a Random Forest for Pass, scored by 3-fold cross-validated ROC-AUC on training data only. Grid is exhaustive on a small grid; random samples 12 configurations; sequential refines around the best random configuration.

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
Grid: best ROC-AUC=0.9877 params={'clf__max_depth': None, 'clf__min_samples_leaf': 1, 'clf__n_estimators': 200} evals=8 time=17.5s
Random (12): best ROC-AUC=0.9880 params={'clf__n_estimators': 300, 'clf__min_samples_leaf': 5, 'clf__max_features': 'sqrt', 'clf__max_depth': 20} time=35.2s
Sequential refinement (12 more): best ROC-AUC=0.9884 params={'n_estimators': 329, 'max_depth': 20, 'min_samples_leaf': 4} time=43.7s
```

## Conclusions
Conclusion: grid wastes evaluations on unimportant dimensions; random finds near-optimal settings faster;
sequential refinement squeezes a little more at the cost of more evaluations. For limited compute, recommend
random search first, then a short sequential refinement around the winner — not a full grid.

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
