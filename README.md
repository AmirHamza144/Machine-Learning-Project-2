# Group 17: Project 2 – Machine Learning Classifier (MLP)

**Updated:** 2025-11-06  

## Overview

This project extends the Group 17 Machine Learning pipeline to implement a **Multi-Layer Perceptron (MLP)** model on the **Adult Income dataset**, predicting whether an individual earns **“>50K”** or “<=50K” per year.  

The notebook automates preprocessing, model tuning, and validation using modern `scikit-learn` utilities such as **Pipelines**, **ColumnTransformers**, and **GridSearchCV**, ensuring consistent transformations and reproducible results across training and validation phases.  

---

## Environment Setup

Before running, ensure we have a Python environment with the following dependencies installed:  

```bash
pip install numpy pandas scikit-learn matplotlib
```

---

## Project Outline

### 1. Data Preprocessing
- Loaded `project_adult.csv` and replaced missing values (`'?'`) with `NaN`.
- Removed redundant columns such as `'Unnamed: 0'` and `'education'` (retaining `'education-num'`).
- Encoded the target variable into numeric labels:  
  - `>50K → 1`  
  - `<=50K → -1`
- Built separate pipelines for:
  - **Numerical features:** `SimpleImputer(strategy='median')` + `StandardScaler`
  - **Categorical features:** `SimpleImputer(fill_value='missing')` + `OneHotEncoder(handle_unknown='ignore')`
- Combined transformations via a `ColumnTransformer`.

---

### 2. Model Training and Tuning
- Performed an 80/20 train-validation split with stratified sampling.  
- Used **MLPClassifier** with early stopping (`n_iter_no_change=15`) and the **Adam** solver.  
- Conducted hyperparameter tuning with **GridSearchCV** using a 3-fold cross-validation.  
- Grid parameters tested:
  ```python
  {
      'classifier__hidden_layer_sizes': [(50,), (100,), (50, 50)],
      'classifier__activation': ['relu', 'tanh'],
      'classifier__alpha': [1e-4, 1e-3, 1e-2]
  }
  ```
- Selected the **best performing model** based on validation accuracy.

---

### 3. Evaluation Metrics
- Computed overall accuracy and generated a full **classification report** (precision, recall, F1-score).
- Assessed validation results using mapped string labels for readability (`<=50K`, `>50K`).

---

### 4. Final Prediction and Output
- Loaded and sanitized the **validation dataset** (`project_validation_inputs.csv`).
- Ensured consistent preprocessing (same encoding and scaling as training).
- Predicted income category for each validation entry.
- Transformed the final predictions as:
  ```python
  1  if income == '>50K'
 -1  otherwise
  ```
- Saved predictions to CSV:
  ```
  Group_17_MLP_Predicted_outputs.csv
  ```

---

## Output File Description

| File Name | Rows | Columns | Column Name | Example Values |
|------------|------|----------|--------------|----------------|
| **Group_17_MLP_Predicted_outputs.csv** | 6513 | 1 | `Predicted_Output` | 1, -1, 1, -1 |

---

## Reproduction Steps

1. Place `project_adult.csv` and `project_validation_inputs.csv` in the same directory as the notebook.  
2. Open `Machine_learning_project_2_grup17.ipynb`.  
3. Run all cells sequentially.  
4. The notebook will automatically:
   - Train and validate the MLP model.  
   - Generate `Group_17_MLP_Predicted_outputs.csv` containing binary predictions.  

---

## Reflection

This project highlights:
- The significance of **consistent preprocessing pipelines** between training and validation.  
- The effect of **activation functions (ReLU vs. tanh)** and **hidden layer sizes** on convergence and generalization.  
- How **early stopping** and **regularization (`alpha`)** prevent overfitting in neural networks.  
- The value of scikit-learn’s pipeline structure for scalable, reproducible ML experimentation.  

---



