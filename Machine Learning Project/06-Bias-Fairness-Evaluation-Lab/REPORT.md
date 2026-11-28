# Project 06 — Bias & Fairness Evaluation Lab — Report

## Objective
Measure demographic parity and equalized odds for a binary classifier, identify bias sources, and apply a fairness mitigation technique.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
ADAPTATION: the PDF describes loan approval; the attached dataset has no loan field. This is a student Pass/Fail fairness lab, with Gender as the primary sensitive attribute and FamilyIncome as a secondary check. It is NOT a loan-approval result. Recorded Gender also looks noisy against names in places — fairness metrics are computed on the recorded attribute, as a lab must.

## What happened in this code
Demographic parity = difference in positive-prediction rates. Equal opportunity = difference in true-positive rates. Equalized odds = max of TPR and FPR differences. Mitigation = sample reweighting by (sensitive group x label) frequency, plus a no-sensitive-attribute baseline.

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
Baseline accuracy: 0.9972

Baseline (all features, incl. Gender)
  Female: predicted-Pass rate=0.8971  TPR=0.9991  FPR=0.0157  n=1225
  Male: predicted-Pass rate=0.9090  TPR=1.0000  FPR=0.0333  n=1275
  Demographic parity diff=0.0119  Equal-opportunity (TPR) diff=0.0009  Equalized-odds max diff=0.0176

No-sensitive-attribute accuracy: 0.9972

Mitigation 1: Gender removed
  Female: predicted-Pass rate=0.8971  TPR=0.9991  FPR=0.0157  n=1225
  Male: predicted-Pass rate=0.9090  TPR=1.0000  FPR=0.0333  n=1275
  Demographic parity diff=0.0119  Equal-opportunity (TPR) diff=0.0009  Equalized-odds max diff=0.0176

Reweighted accuracy: 0.9796

Mitigation 2: Gender x label reweighting
  Female: predicted-Pass rate=0.8735  TPR=0.9745  FPR=0.0000  n=1225
  Male: predicted-Pass rate=0.8878  TPR=0.9801  FPR=0.0000  n=1275
  Demographic parity diff=0.0144  Equal-opportunity (TPR) diff=0.0056  Equalized-odds max diff=0.0056
```

## Conclusions
Conclusion: compare the parity / equalized-odds gaps above with the accuracy cost of each mitigation.
Removing Gender does not guarantee fairness if proxies (Department, etc.) remain — the metrics, not the feature list, are the test.

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
