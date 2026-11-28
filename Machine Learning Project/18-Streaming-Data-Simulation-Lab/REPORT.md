# Project 18 — Streaming Data Simulation Lab — Report

## Objective
Simulate real-time incoming data, update a model incrementally, detect performance decay, and trigger retraining automatically.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
SIMULATION (as the PDF itself says 'Simulate'): the static file is streamed in Semester order in batches of 500. This is not a live stream. The scaler is fitted on the first batch only, so later batches are not leaked into preprocessing.

## What happened in this code
SGDClassifier (log loss) with partial_fit, one batch at a time in Semester order. Decay = rolling batch accuracy falling more than 0.05 below the best rolling accuracy seen so far; on decay, retrain a Logistic Regression on the most recent 2,000 rows.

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
Batch 1: Semester=1 batch accuracy=0.9480 rolling(3)=0.9480 trigger=False
Batch 2: Semester=1 batch accuracy=0.9380 rolling(3)=0.9380 trigger=False
Batch 3: Semester=2 batch accuracy=0.9540 rolling(3)=0.9467 trigger=False
Batch 4: Semester=2 batch accuracy=0.9680 rolling(3)=0.9533 trigger=False
Batch 5: Semester=2 batch accuracy=0.9560 rolling(3)=0.9593 trigger=False
Batch 6: Semester=3 batch accuracy=0.9680 rolling(3)=0.9640 trigger=False
Batch 7: Semester=3 batch accuracy=0.9740 rolling(3)=0.9660 trigger=False
Batch 8: Semester=4 batch accuracy=0.9340 rolling(3)=0.9587 trigger=False
Batch 9: Semester=4 batch accuracy=0.9680 rolling(3)=0.9587 trigger=False
Batch 10: Semester=4 batch accuracy=0.9680 rolling(3)=0.9567 trigger=False
Batch 11: Semester=5 batch accuracy=0.9680 rolling(3)=0.9680 trigger=False
Batch 12: Semester=5 batch accuracy=0.9760 rolling(3)=0.9707 trigger=False
Batch 13: Semester=6 batch accuracy=0.9400 rolling(3)=0.9613 trigger=False
Batch 14: Semester=6 batch accuracy=0.9740 rolling(3)=0.9633 trigger=False
Batch 15: Semester=6 batch accuracy=0.9760 rolling(3)=0.9633 trigger=False
Batch 16: Semester=7 batch accuracy=0.9620 rolling(3)=0.9707 trigger=False
Batch 17: Semester=7 batch accuracy=0.9500 rolling(3)=0.9627 trigger=False
Batch 18: Semester=8 batch accuracy=0.9540 rolling(3)=0.9553 trigger=False
Batch 19: Semester=8 batch accuracy=0.9680 rolling(3)=0.9573 trigger=False

Total batches: 20, retraining triggers: []
```

## Conclusions
Conclusion: a trigger fires only when the printed rolling accuracy actually fell below best - 0.05.
If no trigger fired, that is the result — do not invent one.

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
