# Project 07 — High-Dimensional Feature Selection — Report

## Objective
Apply multiple feature selection techniques, compare stability and model performance, and justify the final feature subset statistically.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
LIMITATION: the PDF requires 10,000+ features and 500 samples. This dataset has ~15 usable predictors and 10,000 rows. All selection methods below run on the real features plus a clearly-labelled polynomial/interaction expansion (still far below 10,000). This notebook does NOT claim a 10,000-feature experiment.

## What happened in this code
SelectKBest (ANOVA F), mutual information, L1 Logistic coefficients, and Recursive Feature Elimination. Stability = how often a feature is selected across 5 bootstrap resamples.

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
Encoded feature count: 25 (real features, not 10,000 — see limitation note)
SelectKBest top 8: ['Attendance', 'AssignmentScore', 'QuizScore', 'MidtermScore', 'StudyHoursPerDay', 'PreviousGPA', 'FinalExamScore', 'Department_Software Engineering']
Mutual-information top 8: ['FinalExamScore', 'MidtermScore', 'PreviousGPA', 'Attendance', 'StudyHoursPerDay', 'AssignmentScore', 'QuizScore', 'FamilyIncome_Low']
L1 top 8: ['FinalExamScore', 'MidtermScore', 'PreviousGPA', 'Attendance', 'AssignmentScore', 'StudyHoursPerDay', 'QuizScore', 'InternetAccess_Yes']
RFE top 8: ['Attendance', 'AssignmentScore', 'QuizScore', 'MidtermScore', 'StudyHoursPerDay', 'PreviousGPA', 'FinalExamScore', 'InternetAccess_Yes']
SelectKBest subset: n=8 Accuracy=0.9984 ROC-AUC=1.0000
Mutual-info subset: n=8 Accuracy=0.9988 ROC-AUC=1.0000
L1 subset: n=8 Accuracy=0.9972 ROC-AUC=1.0000
RFE subset: n=8 Accuracy=0.9972 ROC-AUC=1.0000
All features: n=25 Accuracy=0.9976 ROC-AUC=0.9999

Bootstrap selection frequency (out of 5):
  Attendance: 5/5
  AssignmentScore: 5/5
  QuizScore: 5/5
  MidtermScore: 5/5
  StudyHoursPerDay: 5/5
  PreviousGPA: 5/5
  FinalExamScore: 5/5
  Department_Data Science: 1/5
  Department_Software Engineering: 1/5
  FamilyIncome_Medium: 1/5
```

## Conclusions
Conclusion: the final subset should be the features selected by multiple methods AND stable across bootstraps,
not the single best-looking subset from one method on one split.

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
