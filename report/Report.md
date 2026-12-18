# Hybrid Neuro-Fuzzy System for Diabetes Screening

Soft Computing Course Project, Cairo University, Faculty of Computing and Artificial Intelligence

TA: [Eng. Mahmoud Hadad] | Group: [s1, s2, s3]

| Name | ID |
| --- | --- |
| Asmaa Sayed Mohammed | 20231022 |
| Nagham Mohammed Mostafa| 20231188|
| Omar Gamal Ibrahim| 20230250 |
| Moaz Yasser Mahmour | 20230411 |

---

## 1. Application / Problem Addressed

Diabetes is a chronic disease that often develops silently. Many patients are diagnosed only after complications appear, although early detection allows lifestyle changes and treatment that greatly reduce the risk of serious harm. Screening every patient with full laboratory work-ups is costly, so a tool that flags high-risk patients from a few routine measurements is useful.

This project builds a decision-support system that predicts whether a patient has diabetes (1) or not (0) from eight routine medical measurements: number of pregnancies, plasma glucose, diastolic blood pressure, skin-fold thickness, insulin, body mass index (BMI), diabetes pedigree function, and age. The system is intended as an early-screening aid. It does not replace a doctor’s diagnosis.

The problem is a binary classification task. Our proposed solution is a **hybrid neuro-fuzzy system with a sequential integration strategy**: a fuzzy module converts the raw measurements into linguistic degrees (Low, Medium, High), and a neural network, implemented from scratch in C++, uses those degrees to make the final prediction. We compare it against a baseline neural network trained on the raw standardized features, to test whether the fuzzy stage is useful.

---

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

## 3. Why the Selected Soft Computing Techniques Are Appropriate

### 3.1 Artificial Neural Network

- **Non-linear relationships.** Diabetes risk depends on interactions between factors (for example, high glucose combined with high BMI and older age). A neural network with hidden layers can learn such non-linear combinations automatically, which simple threshold rules cannot.
- **Learning from data.** The network learns the weights from labelled examples instead of requiring hand-written rules for every combination of risk factors.
- **Suitable size.** The dataset is small (768 samples, 8 features), so a network implemented from scratch can be trained in seconds and its behaviour can be inspected and explained.

### 3.2 Fuzzy Logic

- **Medical knowledge is vague.** Doctors describe patients with linguistic terms such as “high glucose” or “overweight”, and the boundaries between these terms are not sharp. A glucose of 125 is not meaningfully different from 127, yet a crisp threshold at 126 would place them in opposite classes.
- **Partial membership.** A fuzzy set lets a value belong partly to two neighbouring sets. For example, a pedigree value of 0.727 is 0.615 Medium and 0.385 High. This models the gradual transition between categories.
- **Expert knowledge as input.** The membership ranges for Glucose, BMI, BloodPressure and Age follow clinical guideline values (for example, glucose 100 and 126 mg/dL, BMI 25 and 30). For the features without a clean clinical rule (Pregnancies, SkinThickness, Insulin, DiabetesPedigreeFunction), we chose ranges from the data distribution. This gives the model domain knowledge that a raw network would have to discover by itself from only 537 training samples.
- **Interpretability.** Fuzzy features such as Glucose_High are readable by a clinician, which makes the system easier to explain than raw numbers.

---

## 4. Hybrid Neuro-Fuzzy System Architecture

We use a **sequential neuro-fuzzy integration** in which a fuzzification stage precedes a feed-forward neural network (`hybrid_neuro_fuzzy`).

```text
Raw Cleaned Input (8 features)
       │
       ├──► Domain-specific mode: FuzzyModule::diabetes()  ──► 24 fuzzy degrees
       │
       └──► General mode: quartile-based sets (Low/Med/High) ─► 3 * F fuzzy degrees
                                                                        │
                                                                        ▼
                                                      NeuralNetwork (implemented from scratch)
                                                                        │
                                                                        ▼
                                                     Diabetes Risk Probability in [0, 1]
```

- **General vs. domain-specific design:** `hybrid_neuro_fuzzy` is designed to be dataset-agnostic. When no `FuzzyModule` is passed, `buildFuzzyFromData()` automatically constructs three linguistic sets (`Low`, `Medium`, `High`) per feature from training quartiles ($q_1, q_2, q_3$), with a fallback for near-constant columns so division by zero or `NaN` values are avoided. For diabetes screening, we pass `FuzzyModule::diabetes()` so the neural network receives domain-grounded membership degrees.
- **Integration & training workflow:** `fit()` validates input dimensions, builds or checks the `FuzzyModule`, transforms `X_train` into fuzzified features (`fuzzy_.transform(X_train)`), sizes the first neural network layer to `fuzzy_.numOutputs()`, and delegates weight optimization (`train`), evaluation (`evaluate`), and persistence (`save`/`load`) to the neural network module. Both `predict()` (batch) and `predictRow()` (single patient) apply the same fuzzification step before forward propagation.

### 4.1 Code Organization & Unified Entry Point

To avoid duplicate `main()` symbols across targets in CMake while keeping test and experiment workflows modular:

- `experiments/run_experiments.cpp` wraps the experiment pipeline in `namespace experiments_runner { int runExperimentsPipeline(); }` and exports `experiments/results_summary.csv`.
- `tests/test_hybrid.cpp` wraps general, diabetes, and edge-case tests in `namespace hybrid_tests { int runHybridTests(); }` (matching the actual file path in `tests/`).
- `main.cpp` provides the single CLI/interactive entry point (`soft_comp`) supporting both command-line flags (`--exp`, `--test`, `--all`, `--predict-file`, `--predict-row`) and an interactive `std::cin` menu when launched without arguments:
  1. `All (Tests + Experiments)` (`1` / `--all`)
  2. `Tests only` (`2` / `--test`)
  3. `Experiments only` (`3` / `--exp`)
  4. `Predict from CSV file` (`4` / `--predict-file`) — prompts for CSV path and optional saved model path (default `models/test_diabetes_hybrid.txt`), skips header rows if present, handles both 8-feature and 9-feature (`Outcome`-suffixed) rows, and prints line-by-line probabilities and binary predictions at threshold $0.5$.
  5. `Predict single patient (interactive)` (`5` / `--predict-row`) — prompts for optional saved model path and reads the 8 clinical features via `std::cin` (`Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`), outputting probability and class via `predictRow()`.
- `CMakeLists.txt` preserves `PROJECT_SOURCES`, keeps `test_hybrid` and `run_experiments` targets, and adds `soft_comp` with `target_include_directories(soft_comp PRIVATE ${CMAKE_SOURCE_DIR})`.
- **Execution requirement:** Set the CLion Run Configuration **Working directory** to the repository root (`Soft--Comp`) so relative paths (`data/diabetes.csv`, `models/test_diabetes_hybrid.txt`, `experiments/results_summary.csv`) resolve cleanly.

---

## 5. Experiments, Evaluation, and Save/Load Verification

### 5.1 Experimental Setup

All experiments use the exact same $70\% / 15\% / 15\%$ split (`seed = 42`, $537$ train / $115$ validation / $116$ test samples) after median zero-replacement on columns $\{1, 2, 3, 4, 5\}$.

- **Baseline Neural Network:** Trained on z-score standardized features ($8$ inputs) so zero-mean, unit-variance inputs stabilize gradient updates.
- **Hybrid Neuro-Fuzzy (`FuzzyModule::diabetes()`):** Trained on raw zero-cleaned features ($8$ features $\rightarrow$ $24$ fuzzy membership inputs) so clinical membership functions evaluate values in their original units.
- **Hybrid Neuro-Fuzzy (Auto Fuzzy):** Trained on raw zero-cleaned features with quartile-generated fuzzy sets ($8$ features $\rightarrow$ $24$ fuzzy membership inputs) as a generality check.
- **Shared hyperparameters & metrics:** Hidden layers `{16, 8}`, activations `{"relu", "relu", "sigmoid"}`, `lr = 0.01`, `epochs = 100`, `batch_size = 32`, evaluated on the held-out test set at threshold $0.5$ using Accuracy, Precision, Recall, F1-Score, and confusion counts ($TP, TN, FP, FN$).

### 5.2 Results Comparison

| Model | Input Representation | Accuracy | Precision | Recall | F1-Score | TP | TN | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline NN | Standardized features ($8$) | 0.7155 | 0.5806 | 0.4737 | 0.5217 | 18 | 65 | 13 | 20 |
| Hybrid Neuro-Fuzzy (Domain) | Raw cleaned + Diabetes Fuzzy ($24$) | 0.7845 | 0.7600 | 0.5000 | 0.6032 | 19 | 72 | 6 | 19 |
| Hybrid Neuro-Fuzzy (Auto) | Raw cleaned + Auto Fuzzy ($24$) | 0.7500 | 0.6364 | 0.5526 | 0.5915 | 21 | 66 | 12 | 17 |

> **[Insert Screenshot / Output: Terminal output from `soft_comp` / `run_experiments.exe`, sample patient predictions, and `experiments/results_summary.csv`.]**

### 5.3 Discussion & Save/Load Check

- **Performance analysis:** On the held-out test set (`threshold = 0.5`), **Hybrid Neuro-Fuzzy (Domain)** achieves the highest accuracy (`0.7845`), precision (`0.7600`), and F1-score (`0.6032`), cutting false positives from `13` (Baseline NN) to `6`. **Hybrid Neuro-Fuzzy (Auto)** achieves the highest recall (`0.5526`) and lowest false negatives (`17` vs. `20` for Baseline and `19` for Domain), demonstrating the generality of quartile-based fuzzification. Across all three models, recall remains moderate (`0.47–0.55`), which is a known limitation under MSE loss and a fixed `0.5` threshold; threshold or loss tuning is left for future work.
- **Model persistence (save / load):** After training, the hybrid model is serialized via `save()` and reloaded into a fresh `hybrid_neuro_fuzzy` instance (initialized with `FuzzyModule::diabetes()`) via `load()`. Running `predict()` before and after loading confirms the saved parameters are restored without drift (`Save/Load check -> max prediction diff: 0.0000`).

---

## 6. AI Usage Appendix

- **Initial design before using AI:** Before using AI assistance, I planned a sequential neuro-fuzzy wrapper (`hybrid_neuro_fuzzy`) that converts crisp inputs through `FuzzyModule` into a neural network, paired with unit tests (`testHybridGeneral` and `testHybridDiabetes`) and a side-by-side comparison against a standardized baseline neural network on `diabetes.csv` with accuracy, precision, recall, F1-score, and confusion matrix reporting.
- **How AI was used:** I used AI to draft and structure `hybrid_neuro_fuzzy` (including quartile-based automatic fuzzy set generation and edge-case guards), expand `tests/test_hybrid.cpp` and `experiments/run_experiments.cpp` with clear `// TODO` integration hooks, wire `Trainer` and persistence checks, organize `main.cpp` + `CMakeLists.txt` with a single entry point, and resolve C++ standard/build/working-directory issues (C++14 standard selection, project include paths, and CLion working directory settings). All generated code and outputs were reviewed and verified against project builds and tests.

### Prompts Used (Prompts 1–20)

#### Prompt 1
```text
A - make a function that collect all other functions as a pipeline that i can use it one time don't call all of them (i want to call one function to clean , scale and load the data)
```

#### Prompt 2
```text
A - make it as simple as possible no advanced coded is needed here.
```

#### Prompt 3
```text
A - from these header file make a class hybrid_neuro_fuzzy (with clean code) to make the code work sequentially the data which is produced from fuzzyfication take it to neural network to predict the values.
B - make the code as simple as possible.
C - don't change any thing in these files use them as i sent to you.
```

#### Prompt 4
```text
A - make it general don't depend on specific dataset
B - make it as simple as possible
C - make in the .cpp file last function as a pipeline so i can only call one function in the main to run the hybrid system
D - add comments for the missing part should be completed from member 3
```

#### Prompt 5
```text
A - i tell you that i want the mix between nn and fuzzy to be general don't depend on data they will know about problem and data when i pass the data to them
```

#### Prompt 6
```text
A - give me a function to add it to unit test file to test the hybrid system one function for general usage and another one for my problem.
```

#### Prompt 7
```text
A - the project give me this error ("fatal error: hybrid/fuzzy_module.h: No such file or directory")
B - i try to add ../ in the beginig of path but no thing change
```

#### Prompt 8
```text
A - the project give me this error: cannot open file: data/diabetes.csv, what are reasons my cause this error
```

#### Prompt 9
```text
A - Write the first part of `experiments/run_experiments.cpp` that loads `data/diabetes.csv`, replaces zeros in columns `{1, 2, 3, 4, 5}` with median, splits `0.7, 0.15, 0.15` (seed `42`), and keeps both raw cleaned and standardized views from the same split. Keep the code simple and student-style.
```

#### Prompt 10
```text
A - Continue `experiments/run_experiments.cpp` using the train/val/test split from step 1.
    Keep the same network architecture and hyperparameters across models for a fair comparison.
    Set up calls for:
    - Baseline NN (on standardized data)
    - Hybrid Neuro-Fuzzy with `FuzzyModule::diabetes()` (on raw cleaned data)
    Add a helper to compute `TP, TN, FP, FN`, `Accuracy`, `Precision`, `Recall`, and `F1-Score` (threshold `0.5`), print a comparison table and sample predictions, and leave `// TODO (Member 2)` where NN training/evaluation is still pending. Keep it simple and clear.
```

#### Prompt 11
```text
A - Finish `experiments/run_experiments.cpp` by saving the experiment summary/metrics to a text or CSV file inside `experiments/`, and adding placeholder `// TODO (Member 2)` hooks for saving and loading the trained hybrid model and verifying predictions match. Keep the code clean and simple.
```

#### Prompt 12
```text
Read ONLY the attached header files first and produce a concise API & compatibility report covering:

A - Exact namespaces, class names, constructors, and const/non-const method signatures for DataLoader, FuzzyModule, hybrid_neuro_fuzzy, NeuralNetwork, Config, Trainer, and Metrics.

B - Type mismatches between existing code and M2's modules (for example std::vector<double> vs Matrix targets N x 1, fitScaler() / standardize(), Trainer::fit / evaluate / save / load).

C - Potential symbol/linking collisions across nn/ headers (especially model_io vs trainer save/load and loss headers).

D - Do NOT write implementation code yet; wait for my confirmation and the exact .cpp snippets for any ambiguous signature.
```

#### Prompt 13
```text
Using the verified header contracts from Step 1, update hybrid/hybrid_neuro_fuzzy.cpp (and hybrid/hybrid_neuro_fuzzy.h only if strictly required for signature alignment) to integrate Member 2's training and persistence pipeline:

A- Keep the sequential neuro-fuzzy flow (FuzzyModule -> fuzzified features -> NeuralNetwork) and dataset-agnostic quartile fallback intact.

B - Convert std::vector<double> labels to N x 1 Matrix cleanly when calling Trainer::fit and Trainer::evaluate.

C - Implement real training inside fit(), evaluation reporting inside evaluate(), and model serialization/deserialization inside save() / load() (handling failures safely without leaving stale/broken state).

D - Preserve C++14 compatibility, avoid breaking tests/test_hybrid.cpp, and list every assumption or symbol that still needs verification in nn/*.cpp.
```

#### Prompt 14
```text
Finalize experiments/run_experiments.cpp and CMakeLists.txt to run end-to-end experiments against Member 2's trained models:

A - Keep the exact same 70/15/15 split (seed = 42), median zero-replacement on {1, 2, 3, 4, 5}, raw data for Neuro-Fuzzy (Domain and Auto), and standardized data (fitScaler() / standardize()) for the Baseline NN.

B - Replace all TODO (Member 2) training/evaluation placeholders with actual Trainer calls, remove the "untrained weights" warning once wired, and enable the save()/load() round-trip check (max_diff verification).

C - Update CMakeLists.txt minimally (keeping existing targets test_hybrid and run_experiments, C++14, and target_include_directories, while excluding nn/test_xor.cpp).

D - Provide exact CLion build/run checks (including working directory at repo root Soft--Comp) and verify experiments/results_summary.csv output.
```
#### Prompt 15
```text
A - allow the main code to take input from user like the file and predict the result
```

#### Prompt 16
```text
A - make network.cpp by calling the functions
```
**Result:** `network.h/.cpp`: `NeuralNetwork` builds the layers from a `Config` and runs `forward()` and `predict()` through them.

#### Prompt 17
```text
A - remove Xavier and He and make the weights be created randomly
```
**Result:** weights now start as random numbers between -0.5 and 0.5, using a seed so the runs are repeatable.

#### Prompt 18
```text
A - make an activations.cpp file where we apply 5 activation functions (Sigmoid, ReLU, Tanh, Linear, Softmax) and their derivatives to matrices
```
**Result:** `activations.h/.cpp` with a base class and 5 activations, each with a function and its derivative applied to whole matrices.

#### Prompt 19
```text
A - remove the init method
B - remove the momentum (it is not explained in the lectures)
```
**Result:** removed both from `Config` and `Layer`, so the weight update is plain gradient descent.

#### Prompt 20
```text
A - make the bias equal to 1 and put its weights with the other weights
```
**Result:** a constant input of 1 is added to every sample, and its weights are row 0 of the weight matrix, trained like the others.

#### Prompt 21
```text
A - what does the batch do in feed forward
```
**Result:** a question only: the forward pass does not use `batch_size`, which matters only in training.
A - Create data/data_loader.h and data/data_loader.cpp (C++14, no external libraries) with a DataLoader class for diabetes.csv (8 numeric features, last column is the 0/1 label, with a header row).
B - load(path) skips broken rows, handles Windows line endings (\r), and stores X, y and the feature names from the header.
C - Add replaceZerosWithMedian(columns), because 0 means "missing" in Glucose, BloodPressure, SkinThickness, Insulin and BMI, plus countZeros(column) to verify the cleaning.
D - Add split(trainRatio, valRatio, seed) that shuffles with std::mt19937 and splits into train / validation / test (test = the remainder).
E - Add fitScaler() (mean and std from the TRAINING set only) and standardize(X) that applies (x - mean) / std, avoiding division by zero.
F - Add getters for everything. Keep it simple, with short comments.
#### Prompt 22
```text
A - Create data/data_loader.h and data/data_loader.cpp (C++14, no external libraries) with a DataLoader class for diabetes.csv (8 numeric features, last column is the 0/1 label, with a header row).
B - load(path) skips broken rows, handles Windows line endings (\r), and stores X, y and the feature names from the header.
C - Add replaceZerosWithMedian(columns), because 0 means "missing" in Glucose, BloodPressure, SkinThickness, Insulin and BMI, plus countZeros(column) to verify the cleaning.
D - Add split(trainRatio, valRatio, seed) that shuffles with std::mt19937 and splits into train / validation / test (test = the remainder).
E - Add fitScaler() (mean and std from the TRAINING set only) and standardize(X) that applies (x - mean) / std, avoiding division by zero.
F - Add getters for everything. Keep it simple, with short comments.
```
**Result:** `data_loader.h/.cpp`: `DataLoader` reads the CSV (skipping broken rows and handling `\r`), replaces zeros with the column median, shuffles and splits the data into train / validation / test, and standardizes data using the training-set mean and std only.
 
#### Prompt 23
```text
A - Create hybrid/membership.h and hybrid/membership.cpp with trapezoid(x, a, b, c, d), where a <= b <= c <= d (1 on top, linear on the edges, 0 outside).
B - Add triangle(x, a, b, c) implemented as a trapezoid with b == c.
C - Add struct FuzzySet { std::string name; double a, b, c, d; double degree(double x) const; }.
D - Make sure shoulder shapes (open-ended Low/High sets) work when the outer points are -1e9 and 1e9.
```
**Result:** `membership.h/.cpp`: the `trapezoid` and `triangle` membership functions and the `FuzzySet` struct, whose `degree(x)` returns a membership value from 0 to 1. Very large outer points (-1e9 / 1e9) make the Low and High sets act as open-ended shoulders.
 
#### Prompt 24
```text
A - Using FuzzySet from membership.h, create hybrid/fuzzy_module.h and hybrid/fuzzy_module.cpp with a FuzzyModule class.
B - addFeature(name, vector<FuzzySet>) registers a feature and its sets.
C - transformRow(row) turns one row of crisp values into fuzzy degrees (one value per set), and transform(X) does the whole dataset.
D - Add numInputs(), numOutputs() and outputNames() (names like "Glucose_Low").
E - Add a static factory FuzzyModule::diabetes() with 3 sets (Low = left shoulder, Medium = trapezoid, High = right shoulder) for each of the 8 features, in the same order as the CSV columns.
```
**Result:** `fuzzy_module.h/.cpp`: `FuzzyModule` turns the 8 crisp features into 24 fuzzy features (e.g. `Glucose_Low`, `Glucose_Medium`, `Glucose_High`). `FuzzyModule::diabetes()` holds the Low / Medium / High parameters for all 8 diabetes features.
 
## Screenshots from the Application
