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


### ---------------------------------------------------------------------------------------------------------------------------------------------------------

### 4 - Hybrid Neuro-Fuzzy System Architecture

We use a **sequential neuro-fuzzy integration** in which a fuzzification stage precedes a feed-forward neural network (`hybrid_neuro_fuzzy`).

```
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

* **General vs. domain-specific design:** `hybrid_neuro_fuzzy` is designed to be dataset-agnostic. When no `FuzzyModule` is passed, `buildFuzzyFromData()` automatically constructs three linguistic sets (`Low`, `Medium`, `High`) per feature from training quartiles ($q_1, q_2, q_3$), with a fallback for near-constant columns so division by zero or `NaN` values are avoided. For diabetes screening, we pass `FuzzyModule::diabetes()` so the neural network receives domain-grounded membership degrees.

* **Integration & training workflow:** `fit()` validates input dimensions, builds or checks the `FuzzyModule`, transforms `X_train` into fuzzified features (`fuzzy_.transform(X_train)`), sizes the first neural network layer to `fuzzy_.numOutputs()`, and delegates weight optimization (`train`), evaluation (`evaluate`), and persistence (`save`/`load`) to the neural network module. Both `predict()` (batch) and `predictRow()` (single patient) apply the same fuzzification step before forward propagation.

### 5 - Experiments, Evaluation, and Save/Load Verification

#### 5.1 Experimental Setup

All experiments use the exact same $70\% / 15\% / 15\%$ split (`seed = 42`, $537$ train / $115$ validation / $116$ test samples) after median zero-replacement on columns $\{1, 2, 3, 4, 5\}$.

* **Baseline Neural Network:** Trained on z-score standardized features ($8$ inputs) so zero-mean, unit-variance inputs stabilize gradient updates.

* **Hybrid Neuro-Fuzzy (`FuzzyModule::diabetes()`):** Trained on raw zero-cleaned features ($8$ features $\rightarrow$ $24$ fuzzy membership inputs) so clinical membership functions evaluate values in their original units.

* **Shared hyperparameters & metrics:** Both models share the same hidden layer sizes, activations, learning rate, epochs, and batch size, and are evaluated on the held-out test set at threshold $0.5$ using Accuracy, Precision, Recall, F1-Score, and confusion counts ($TP, TN, FP, FN$).

#### 5.2 Results Comparison

| Model | Input Representation | Accuracy | Precision | Recall | F1-Score | TP | TN | FP | FN | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| Baseline NN | Standardized features ($8$) | \[Insert Value\] | \[Insert Value\] | \[Insert Value\] | \[Insert Value\] | \[Insert\] | \[Insert\] | \[Insert\] | \[Insert\] | 
| Hybrid Neuro-Fuzzy | Raw cleaned + Diabetes Fuzzy ($24$) | \[Insert Value\] | \[Insert Value\] | \[Insert Value\] | \[Insert Value\] | \[Insert\] | \[Insert\] | \[Insert\] | \[Insert\] | 

> **\[Insert Screenshot / Output:** Terminal output from `test_hybrid` and `experiments/run_experiments.cpp`, plus sample patient predictions and `experiments/results_summary.csv`.**\]**

#### 5.3 Discussion & Save/Load Check

* **Performance analysis:** \[Insert 1 short paragraph comparing Baseline NN vs. Hybrid Neuro-Fuzzy on accuracy, recall/F1, and false negatives (missed diabetic cases), and noting any validation-set tuning adjustments.\]

* **Model persistence (save / load):** After training, the hybrid model is serialized via `save()` and reloaded into a fresh `hybrid_neuro_fuzzy` instance (initialized with `FuzzyModule::diabetes()`) via `load()`. Running `predict()` before and after loading confirms the saved parameters are restored without drift ($\max \text{prediction diff} \approx 0$).

### 6 - AI Usage Appendix

* **Initial design before using AI:** Before using AI assistance, I planned a sequential neuro-fuzzy wrapper (`hybrid_neuro_fuzzy`) that converts crisp inputs through `FuzzyModule` into a neural network, paired with unit tests (`testHybridGeneral` and `testHybridDiabetes`) and a side-by-side comparison against a standardized baseline neural network on `diabetes.csv` with accuracy, precision, recall, F1-score, and confusion matrix reporting.

* **How AI was used:** I used AI to draft and structure `hybrid_neuro_fuzzy` (including quartile-based automatic fuzzy set generation and edge-case guards), expand `tests/test_hybrid.cpp` and `experiments/run_experiments.cpp` with clear `// TODO` integration hooks, and resolve C++ standard/build/working-directory issues (C++14 standard selection, project include paths, and CLion working directory settings). All generated code and outputs were reviewed and verified against project builds and tests.

* **Prompts used:**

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

* **Prompts used:**

#### Prompt 12
```text
A - make an activations.cpp file where we apply 5 activation functions (Sigmoid, ReLU, Tanh, Linear, Softmax) and their derivatives to matrices
```
**Result:** `activations.h/.cpp` with a base class and 5 activations, each with a function and its derivative applied to whole matrices.

#### Prompt 13
```text
A - make the layer.cpp and make sure the feed forward is right
```
**Result:** `layer.h/.cpp`: a `Layer` that holds its weights and computes the forward pass (weights times inputs, then the activation), checked against a hand-computed example.

#### Prompt 14
```text
A - make the config.cpp and make all the parameters hyperparameters (learning rate, activation functions, ... and so on)
```
**Result:** `config.h/.cpp`: a `Config` class holding all the hyperparameters (layer sizes, activations, learning rate, epochs, batch size, ...) with a `validate()` check.

#### Prompt 15
```text
A - make network.cpp by calling the functions
```
**Result:** `network.h/.cpp`: `NeuralNetwork` builds the layers from a `Config` and runs `forward()` and `predict()` through them.

#### Prompt 16
```text
A - remove Xavier and He and make the weights be created randomly
```
**Result:** weights now start as random numbers between -0.5 and 0.5, using a seed so the runs are repeatable.

#### Prompt 18
```text
A - remove the init method
B - remove the momentum (it is not explained in the lectures)
```
**Result:** removed both from `Config` and `Layer`, so the weight update is plain gradient descent.

#### Prompt 19
```text
A - make the bias equal to 1 and put its weights with the other weights
```
**Result:** a constant input of 1 is added to every sample, and its weights are row 0 of the weight matrix, trained like the others.

#### Prompt 20
```text
A - what does the batch do in feed forward
```
**Result:** a question only: the forward pass does not use `batch_size`, which matters only in training.
