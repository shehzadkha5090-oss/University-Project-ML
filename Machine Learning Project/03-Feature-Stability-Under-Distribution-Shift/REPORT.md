# Project 03 — Feature Stability Under Distribution Shift — Report

## Objective
Detect covariate shift between a historical and a future time slice, identify unstable features, and retrain on stable features only.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
ADAPTATION: there is no calendar timestamp. Semester (1-8) is the ordered proxy: Semesters 1-4 = historical, 5-8 = future slice. Shift is across semesters, not dates.

## What happened in this code
Population Stability Index (PSI) and the Kolmogorov-Smirnov statistic compare each numeric feature in Semesters 1-4 vs 5-8. PSI > 0.25 or a large KS statistic flags instability.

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
Historical (Sem 1-4): 5054 rows; Future (Sem 5-8): 4946 rows
Pass rate hist vs future: 0.9007 0.9019
Age: PSI=0.0036  KS=0.0141  p=0.6957
Semester: PSI=7.8212  KS=1.0000  p=0.0000
Attendance: PSI=0.0028  KS=0.0117  p=0.8780
AssignmentScore: PSI=0.0029  KS=0.0129  p=0.7912
QuizScore: PSI=0.0016  KS=0.0173  p=0.4395
MidtermScore: PSI=0.0035  KS=0.0142  p=0.6890
StudyHoursPerDay: PSI=0.0050  KS=0.0220  p=0.1752
PreviousGPA: PSI=0.0028  KS=0.0194  p=0.2958
SleepHours: PSI=0.0038  KS=0.0205  p=0.2378
FinalExamScore: PSI=0.0097  KS=0.0290  p=0.0287

Stable features (PSI < 0.25): ['Age', 'Attendance', 'AssignmentScore', 'QuizScore', 'MidtermScore', 'StudyHoursPerDay', 'PreviousGPA', 'SleepHours', 'FinalExamScore']
Unstable features (PSI >= 0.25): ['Semester']
All features, trained on Sem 1-4, tested on Sem 5-8: Future Accuracy=0.9911 ROC-AUC=0.9996
Stable numeric features + categorical, same split: Future Accuracy=0.9939 ROC-AUC=0.9997
```

## Conclusions
Conclusion: if stable-only performance on the future slice is close to all-feature performance,
the unstable features added little transferable signal; if it drops, the shift itself, not just the
features, must be addressed (reweighting / retraining on recent data). The PSI table above is the evidence.

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
