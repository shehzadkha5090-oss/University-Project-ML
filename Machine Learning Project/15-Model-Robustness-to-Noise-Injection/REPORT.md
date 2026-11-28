# Project 15 — Model Robustness to Noise Injection — Report

## Objective
Inject noise into features and labels, measure robustness degradation, identify sensitive features, and improve robustness via regularisation or augmentation.

## Dataset
`student_dataset.csv` — 10,000 students, target `Result` (Pass / Fail: 9,013 Pass, 987 Fail).
Noise injection below is a LABELLED experiment: the injected noise is not in the original file. Original data are unchanged; noisy copies are created only inside this notebook for measurement.

## What happened in this code
Gaussian noise (sigma 0.1 / 0.3 / 0.5 on scaled features) at test time, label flips (5% / 10%) in training data only, per-feature sensitivity, and two defences: stronger regularisation and noisy augmentation.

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
Clean test accuracy: 0.9972
Test noise sigma=0.1: accuracy=0.9844
Test noise sigma=0.3: accuracy=0.9516
Test noise sigma=0.5: accuracy=0.9248
Train label flip 5%: clean-test accuracy=0.9696
Train label flip 10%: clean-test accuracy=0.9444

Per-feature sensitivity (sigma=0.3, accuracy drop):
  Age: 0.9972 (drop 0.0000)
  Semester: 0.9972 (drop 0.0000)
  Attendance: 0.9840 (drop 0.0132)
  AssignmentScore: 0.9864 (drop 0.0108)
  QuizScore: 0.9892 (drop 0.0080)
  MidtermScore: 0.9772 (drop 0.0200)
  StudyHoursPerDay: 0.9880 (drop 0.0092)
  PreviousGPA: 0.9812 (drop 0.0160)
  SleepHours: 0.9972 (drop 0.0000)
  FinalExamScore: 0.9748 (drop 0.0224)

Stronger regularisation (C=0.1) under sigma=0.3 noise: 0.9552 (vs baseline 0.9544)
Noisy augmentation under sigma=0.3 noise: 0.9540
```

## Conclusions
Conclusion: report which features the model is most sensitive to, and whether regularisation / augmentation
actually recovered accuracy under noise in this run — the numbers above, not a general claim.

## What to do in this code
1. Install the requirements: `pip install -r ../../requirements.txt` (from the repo root: `pip install -r requirements.txt`).
2. Open `main.ipynb` in Google Colab and choose Runtime > Run all (or run it locally with Jupyter).
3. Check the printed results against the Results section above — the numbers should match.
4. The graph is saved to `output/` and shown on screen.
5. To change the experiment, edit only the project code in the last cell of `main.ipynb`;
   the dataset loading in the first cell stays the same.

## Graph
![graph.png](output/graph.png)
