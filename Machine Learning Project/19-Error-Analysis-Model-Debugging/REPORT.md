# Project 19 — Error Analysis & Model Debugging — Report

## Objective
Perform systematic error analysis, identify failure modes, and propose data or model fixes and validate them.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
Failure modes are reported per Department, Gender, and Semester, and for false negatives (Fail students predicted Pass) specifically — the costly error for an at-risk system.

## What happened in this code
Baseline Random Forest, confusion matrix, per-group error rates, false-negative profile, then three fixes validated on the same test set: class_weight, interaction features, and threshold tuning.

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
Baseline accuracy: 0.9428
Confusion matrix (rows=true Pass 0=Fail,1=Pass; cols=predicted):
 [[ 104  143]
 [   0 2253]]
              precision    recall  f1-score   support

        Fail       1.00      0.42      0.59       247
        Pass       0.94      1.00      0.97      2253

    accuracy                           0.94      2500
   macro avg       0.97      0.71      0.78      2500
weighted avg       0.95      0.94      0.93      2500


Error rate by Department:
Department
Artificial Intelligence    0.0455
Computer Science           0.0690
Cyber Security             0.0535
Data Science               0.0594
Information Technology     0.0580
Software Engineering       0.0598

Error rate by Gender:
Gender
Female    0.0612
Male      0.0533

Error rate by Semester:
Semester
1    0.0637
2    0.0419
3    0.0717
4    0.0609
5    0.0538
6    0.0621
7    0.0600
8    0.0438

False negatives (Fail predicted Pass): 143 | Correctly caught Fail: 104
FN profile vs correctly-caught Fail — mean Final, Midterm, Attendance, StudyHours:
  FN:         {'FinalExamScore': 45.75, 'MidtermScore': 47.24, 'Attendance': 58.86, 'StudyHoursPerDay': 3.74}
  Caught Fail: {'FinalExamScore': 37.95, 'MidtermScore': 37.96, 'Attendance': 55.25, 'StudyHoursPerDay': 3.73}

Fix 1 class_weight balanced: Accuracy=0.9412 Fail F1=0.5788 (baseline Fail F1=0.5926)
Fix 2 interaction features: Accuracy=0.9520 Fail F1=0.6875
Fix 3 threshold Pass-proba < 0.5: Fail F1=0.5845 Accuracy=0.9420
Fix 3 threshold Pass-proba < 0.6: Fail F1=0.7433 Accuracy=0.9580
Fix 3 threshold Pass-proba < 0.7: Fail F1=0.8136 Accuracy=0.9628
Fix 3 threshold Pass-proba < 0.8: Fail F1=0.7253 Accuracy=0.9276
```

## Conclusions
Conclusion: adopt only the fix whose printed Fail F1 / accuracy actually improved on this test set,
and name the failure mode it addresses (e.g. high-FN in a department, or borderline-score students).

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
