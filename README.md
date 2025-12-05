# Multiclass Network Intrusion Detection System (IDS)

This project implements a Deep Learning-based Intrusion Detection System (IDS) capable of classifying network traffic into multiple categories. Unlike traditional binary IDS (Benign vs. Attack), this system identifies specific attack types such as DDoS, DoS, Mirai, Reconnaissance, Spoofing, Web Attacks, and Brute Force.

## 📌 Project Overview

The system uses a Feed-Forward Neural Network (Multilayer Perceptron) built with TensorFlow/Keras to analyze network traffic features and predict the class of traffic.

### Key Features
*   **Multiclass Classification:** Distinguishes between 8 different types of network traffic.
*   **Data Preprocessing:** Handles scaling, label encoding, and mapping of complex attack sub-types into broader categories.
*   **Robust Training:** Implements `EarlyStopping` and `ReduceLROnPlateau` to prevent overfitting and optimize learning.
*   **Comprehensive Evaluation:** Generates detailed metrics including:
    *   Confusion Matrices (Standard & Normalized)
    *   ROC Curves (Receiver Operating Characteristic)
    *   Precision-Recall Curves
    *   Classification Reports (Precision, Recall, F1-Score)
    *   Training History Plots (Loss & Accuracy)

## 📂 Project Structure

```
c:\baseline-model\
├── data/                   # Folder containing raw CSV datasets
├── models/                 # Saved models (.keras) and encoders (.pkl)
├── results/                # Generated graphs and CSV reports
├── src/                    # Source code
│   ├── data_preprocessing.py   # Data loading, cleaning, and mapping
│   ├── model.py                # Neural Network architecture definition
│   ├── train.py                # Training loop with callbacks
│   └── evaluate.py             # Evaluation and plotting scripts
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## 🚀 Getting Started

### Prerequisites
*   Python 3.8+
*   pip (Python Package Manager)

### Installation

1.  **Clone the repository** (if applicable) or navigate to the project folder.
2.  **Create a virtual environment** (optional but recommended):
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # Mac/Linux
    source venv/bin/activate
    ```
3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

### Data Setup
Place your network traffic CSV datasets inside the `data/` folder. The system is designed to combine multiple CSV files found in this directory automatically.

## 🏃‍♂️ Usage

### 1. Train the Model
Run the training script to process data and train the neural network. This will save the best model to the `models/` directory.

```bash
python src/train.py
```

*   **Output:** `models/multiclass_ids_model.keras`, `models/label_encoder.pkl`, `models/training_history.pkl`

### 2. Evaluate the Model
Run the evaluation script to generate performance metrics and visualizations based on the test set.

```bash
python src/evaluate.py
```

*   **Output:** Check the `results` folder for graphs and `report.csv`.

## 📊 Attack Categories

The system maps raw dataset labels into the following 8 categories:

1.  **Benign:** Normal traffic.
2.  **DDoS:** Distributed Denial of Service (e.g., ICMP Flood, UDP Flood).
3.  **DoS:** Denial of Service (e.g., Slowloris).
4.  **Mirai:** Botnet traffic (e.g., Greeth Flood, UDP Plain).
5.  **Recon:** Reconnaissance/Scanning (e.g., OS Fingerprinting, Port Scanning).
6.  **Spoofing:** Identity masking attacks (e.g., ARP Spoofing, DNS Spoofing).
7.  **Web:** Web-based attacks (e.g., SQL Injection, XSS, Brute Force Web).
8.  **BruteForce:** Password guessing attacks.

## 📈 Results & Visualization

After running the evaluation, you will find the following in the `results` folder:

*   **confusion_matrix.png**: Shows raw counts of correct vs. incorrect predictions.
*   **confusion_matrix_normalized.png**: Shows percentages, useful for imbalanced classes.
*   **roc_curves.png**: Displays the trade-off between True Positive Rate and False Positive Rate for each class.
*   **precision_recall_curves.png**: Crucial for evaluating performance on minority attack classes.
*   **training_accuracy.png / training_loss.png**: Visualizes how the model learned over epochs.
*   **report.csv**: A tabular summary of Precision, Recall, and F1-Scores.

## 🛠 Technologies Used
*   **TensorFlow / Keras:** Deep Learning framework.
*   **Pandas & NumPy:** Data manipulation.
*   **Scikit-Learn:** Data splitting, scaling, and metric calculation.
*   **Matplotlib & Seaborn:** Data visualization.
