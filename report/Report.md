# Hybrid Neuro-Fuzzy System for Diabetes Screening

Soft Computing Course Project, Cairo University, Faculty of Computing and Artificial Intelligence

Team members: \[ 20230411, Name 2, Name 3, Name 4\] | TA: \[End.MAhmoud\] | Group: \[Group\]

## 1. Application / Problem Addressed

Diabetes is a chronic disease that often develops silently. Many patients are diagnosed only after complications appear, although early detection allows lifestyle changes and treatment that greatly reduce the risk of serious harm. Screening every patient with full laboratory work-ups is costly, so a tool that flags high-risk patients from a few routine measurements is useful.

This project builds a decision-support system that predicts whether a patient has diabetes (1) or not (0) from eight routine medical measurements: number of pregnancies, plasma glucose, diastolic blood pressure, skin-fold thickness, insulin, body mass index (BMI), diabetes pedigree function, and age. The system is intended as an early-screening aid. It does not replace a doctor’s diagnosis.

The problem is a binary classification task. Our proposed solution is a **hybrid neuro-fuzzy system with a sequential integration strategy**: a fuzzy module converts the raw measurements into linguistic degrees (Low, Medium, High), and a neural network, implemented from scratch in C++, uses those degrees to make the final prediction. We compare it against a baseline neural network trained on the raw standardized features, to test whether the fuzzy stage is useful.

## 2. The Dataset Used

We use the **Pima Indians Diabetes Database**, originally collected by the National Institute of Diabetes and Digestive and Kidney Diseases and publicly available through the UCI Machine Learning Repository and Kaggle.

### 2.1 Description

| Property | Value |
| --- | --- |
| Samples | 768 female patients, aged 21 or older, of Pima Indian heritage |
| Features | 8 numeric features |
| Target | Outcome: 1 = diabetic, 0 = not diabetic |
| Diabetic patients | 268 (34.9%) |
| Non-diabetic patients | 500 (65.1%) |

The classes are moderately imbalanced, so accuracy alone can be misleading. For this reason we also report recall, precision, F1-score and the confusion matrix, since missing a diabetic patient is the costly error.

### 2.2 Features

| Feature | Meaning | Mean | Std | Min | Max |
| --- | --- | --- | --- | --- | --- |
| Pregnancies | Number of times pregnant | 3.85 | 3.37 | 0 | 17 |
| Glucose | Plasma glucose concentration (mg/dL) | 121.66 | 30.42 | 44 | 199 |
| BloodPressure | Diastolic blood pressure (mm Hg) | 72.39 | 12.09 | 24 | 122 |
| SkinThickness | Triceps skin-fold thickness (mm) | 29.11 | 8.79 | 7 | 99 |
| Insulin | 2-hour serum insulin (mu U/mL) | 140.67 | 86.33 | 14 | 846 |
| BMI | Body mass index (kg/m²) | 32.46 | 6.87 | 18.2 | 67.1 |
| DiabetesPedigreeFunction | Genetic risk score from family history | 0.47 | 0.33 | 0.08 | 2.42 |
| Age | Age in years | 33.24 | 11.75 | 21 | 81 |

Statistics are computed after missing-value cleaning (see 2.3).

### 2.3 Preprocessing

**Hidden missing values.** In five columns a value of 0 is physiologically impossible (a living patient cannot have zero glucose or zero BMI), so these zeros represent missing measurements:

| Feature | Zeros | Share of samples |
| --- | --- | --- |
| Glucose | 5 | 0.7% |
| BloodPressure | 35 | 4.6% |
| BMI | 11 | 1.4% |
| SkinThickness | 227 | 29.6% |
| Insulin | 374 | 48.7% |

Pregnancies also contains 111 zeros, but these are valid (no pregnancies), so that column is left unchanged. Each missing value is replaced by the **median** of the non-zero values of its column. We chose the median over the mean because Insulin and SkinThickness contain extreme values (for example, Insulin up to 846) that would pull the mean upwards.

**Shuffling and splitting.** The data is shuffled with a fixed random seed (42) and split 70% / 15% / 15%:

| Set | Samples | Purpose |
| --- | --- | --- |
| Training | 537 | Fit the network |
| Validation | 115 | Choose and tune settings |
| Test | 116 | Final, unbiased evaluation |

A fixed seed makes every experiment reproducible, and changing the seed allows repeated runs on different splits.

**Standardization (baseline network).** Each feature is standardized with the z-score, (x − mean) / std, where the mean and standard deviation come from the **training set only**. The validation and test sets are transformed with the same values, so no test information leaks into training.

**Raw values for the fuzzy module.** The fuzzy membership functions are defined in real medical units (for example, glucose in mg/dL), so the fuzzy module receives the cleaned but unscaled data.

**Limitation.** The medians were computed on the full dataset before splitting, which leaks a very small amount of information. The effect is small, but computing them from the training set only would be stricter.

&#91;Insert Figure: class balance (fig\_class\_balance.png)\]

&#91;Insert Figure: hidden missing values (fig\_missing.png)\]

&#91;Insert Screenshot: DataLoader output showing sample count, zeros before and after cleaning, and split sizes\]

## 3. Why the Selected Soft Computing Techniques Are Appropriate

### 3.1 Artificial Neural Network

- **Non-linear relationships.** Diabetes risk depends on interactions between factors (for example, high glucose combined with high BMI and older age). A neural network with hidden layers can learn such non-linear combinations automatically, which simple threshold rules cannot.
- **Learning from data.** The network learns the weights from labelled examples instead of requiring hand-written rules for every combination of risk factors.
- **Suitable size.** The dataset is small (768 samples, 8 features), so a network implemented from scratch can be trained in seconds and its behaviour can be inspected and explained.

### 3.2 Fuzzy Logic

- **Medical knowledge is vague.** Doctors describe patients with linguistic terms such as “high glucose” or “overweight”, and the boundaries between these terms are not sharp. A glucose of 125 is not meaningfully different from 127, yet a crisp threshold at 126 would place them in opposite classes.
- **Partial membership.** A fuzzy set lets a value belong partly to two neighbouring sets. For example, a pedigree value of 0.727 is 0.615 Medium and 0.385 High. This models the gradual transition between categories.
- **Expert knowledge as input.** The membership ranges for Glucose, BMI, BloodPressure and Age follow clinical guideline values (for example, glucose 100 and 126 mg/dL, BMI 25 and 30). For the features without a clean clinical rule (Pregnancies, SkinThickness, Insulin, DiabetesPedigreeFunction), we chose ranges from the data distribution. This gives the model domain knowledge that a raw network would have to discover by itself from only 537 training samples.
- **Interpretability.** Fuzzy features such as Glucose\_High are readable by a clinician, which makes the system easier to explain than raw numbers.



