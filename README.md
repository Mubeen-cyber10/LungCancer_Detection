# Lung Cancer Detection — Research Paper Replication & Improvisation

This repository contains the replication and improvisation of the machine learning framework presented in the 2025 research paper:
> **"Revolutionizing Lung Cancer Detection: A High-Accuracy Machine Learning Framework for Early Diagnosis"**  
> *Authors:* Tahir Muhammad Ali, Azka Mir, Attique Ur Rehman, Mamoona Humayun, Momina Shaheen, Rafeef T.S. Alshammari  
> *Journal:* BioMed Research International (Wiley), 2025  
> *DOI:* [10.1155/bmri/9961773](https://doi.org/10.1155/bmri/9961773)  
> *Original Repository:* [Azkamir/lungCancer_model](https://github.com/Azkamir/lungCancer_model)

---

## 📌 Project Overview

This project was completed as part of a **Data Science** course. It is divided into two primary phases:
1. **Task 2: Replication:** Reproducing the original paper's machine learning pipelines and verifying their reported classification accuracies.
2. **Task 3: Improvisation:** Improving the methodology across four distinct axes (algorithm diversity, hyperparameter tuning, data cleaning/oversampling, and computational efficiency).

---

## 📂 Project Structure

```text
LungCancer_Detection/
├── datasets/                 # CSV files for Dataset 1 and Dataset 2
│   ├── LungcancerDs.csv      # Dataset 1: Multi-class (3 classes: Low, Medium, High risk)
│   └── SLC_ds.csv            # Dataset 2: Binary (2 classes: Yes, No lung cancer)
├── task2_replication/        # Code & models for reproducing the original paper results
│   ├── Lungcancer_1.ipynb    # Jupyter Notebook replicating Dataset 1 model pipeline
│   ├── lungcancer_slc.py     # Python script replicating Dataset 2 model pipeline
│   ├── lung_model.sav        # Replicated model for Dataset 2
│   └── lung_selector.sav     # Saved feature selector model for Dataset 2
├── task3_improvisation/      # Code & results for the enhanced methodology
│   ├── improvisation.py      # Script executing all 4 improvisation paths
│   ├── README_DifferenceLog.md # Detailed change log between Task 2 and Task 3
│   └── results_improved/     # Output plots and performance csvs from Task 3
│       ├── ds1_results.csv   # Metrics data for Dataset 1
│       ├── ds2_results.csv   # Metrics data for Dataset 2
│       ├── fig1_accuracy_comparison.png # Accuracy comparison plot
│       ├── fig2_ds2_all_metrics.png     # Metric comparison plot for Dataset 2
│       ├── fig3_ablation_ds2.png        # Ablation study plot for Dataset 2
│       ├── fig4_three_way.png           # Three-way classifier comparison
│       └── fig5_confusion_matrix.png    # Confusion matrix of best ensemble
├── documents/                # Key papers and project deliverables
│   ├── Original_Research_Paper.pdf # Original 2025 research publication
│   ├── Replication_Report.pdf      # Detailed report on Task 2 Replication
│   ├── Improvisation_Report.pdf    # Detailed report on Task 3 Improvisation
│   └── Lung_Cancer_PPT.pptx        # Project presentation slides
├── .gitignore                # Standard Git ignore file (excludes venv, caches)
├── requirements.txt          # Python package dependencies
└── README.md                 # This documentation file
```

---

## 📊 Summary of Results

### 1. Task 2: Replication Results
The original paper reported high accuracies using an ensemble voting classifier (Logistic Regression, Random Forest, and SVM). Our replication successfully reproduced these results:
* **Dataset 1 (Multi-class):** Replicated **100.0%** test accuracy (reported as 99.0% in the paper).
* **Dataset 2 (Binary):** Replicated **92.47%** test accuracy (reported as 92.5% in the paper).

> ⚠️ **Critical Finding:** Our replication exposed a severe data quality issue in Dataset 1. Out of 1,000 total rows, **848 rows (84.8%) were exact duplicates**. Keeping these duplicates in both training and test sets artificially inflated the model's accuracy.

### 2. Task 3: Improvisation Results
To address the issues in the original methodology, we implemented four improvement paths:
* **Path 1: Algorithmic Diversity:** Expanded the ensemble with additional algorithms (K-Nearest Neighbors, Decision Trees, and Naive Bayes) to reduce variance.
* **Path 2: Hyperparameter Tuning:** Used randomized search cross-validation to find optimal parameters instead of relying on default values.
* **Path 3: Data Engineering:** Deduped Dataset 1 to reveal the **honest** model performance, and applied advanced imbalance techniques (**ADASYN** and **SMOTETomek**) on Dataset 2.
* **Path 4: Efficiency Gains:** Built a compressed 2-model ensemble (Random Forest + SVM) to speed up inference while maintaining performance.

#### Detailed Performance Comparison
| Dataset | Phase | Accuracy | Metric Used | Key Change / Path Used |
| :--- | :--- | :--- | :--- | :--- |
| **DS1** (Multi-class) | Paper Reported | 99.00% | Test Accuracy | Ensemble (LR + RF + SVM) with duplicates |
| | Task 2 (Replicated) | 100.00% | Test Accuracy | Ensemble (LR + RF + SVM) with duplicates |
| | **Task 3 (Honest)** | **95.65%** | Test Accuracy | **Path 3: Deduplication** (152 unique rows) |
| | **Task 3 (Ensemble)** | **96.36%** | CV Accuracy | **Path 1 & 4:** 5-Model Ensemble & 2-Model Compressed |
| **DS2** (Binary) | Paper Reported | 92.50% | Test Accuracy | Ensemble (LR + RF + SVM) |
| | Task 2 (Replicated) | 92.47% | Test Accuracy | Ensemble (LR + RF + SVM) |
| | **Task 3 (Improved)** | **92.47%** | Test Accuracy | **Path 4:** Compressed 2-Model Ensemble (RF + SVM) |
| | **Task 3 (Generalization)** | **76.91%** | CV F1-Score | **Path 1:** 6-Model Ensemble (improved from 76.29%) |

---

## 🛠️ Setup & Installation

### Prerequisites
* Python 3.9+
* Pip package manager

### Steps
1. Clone the repository (or extract the folder):
   ```bash
   git clone https://github.com/your-username/LungCancer_Detection.git
   cd LungCancer_Detection
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

3. Activate the virtual environment:
   * **Windows:**
     ```bash
     venv\Scripts\activate
     ```
   * **macOS/Linux:**
     ```bash
     source venv/bin/activate
     ```

4. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 How to Run

### Replicating Task 2 (Original Paper)
* **Dataset 1:** Run the Jupyter Notebook located at `task2_replication/Lungcancer_1.ipynb` using Jupyter Notebook or VS Code.
* **Dataset 2:** Run the Python script:
  ```bash
  cd task2_replication
  python lungcancer_slc.py
  ```

### Running Task 3 (Improvisations)
To run all four paths of improvisations and generate the comparative plots and CSVs:
```bash
cd task3_improvisation
python improvisation.py
```
*All generated plots and metrics will be saved in the `task3_improvisation/results_improved/` directory.*

---

## 💡 Key Contributions & Insights
1. **Deduplication:** Removing the 848 duplicate rows in Dataset 1 lowered the test accuracy to an honest **95.65%**. This is a crucial finding, highlighting that the paper's reported 99% accuracy was overly optimistic due to data leakage.
2. **Model Compression:** On Dataset 2, a 2-model ensemble (Random Forest + SVM) achieved the same **92.47%** accuracy as the original 3-model ensemble while reducing model complexity and accelerating inference.
3. **Generalization:** Expanding the voting ensemble to include diverse algorithms improved cross-validation F1-scores on the imbalanced Dataset 2, showing that ensemble diversity boosts robustness.
