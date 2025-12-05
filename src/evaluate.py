import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize
import seaborn as sns
import matplotlib.pyplot as plt
from itertools import cycle
from data_preprocessing import load_and_preprocess_data

def plot_training_history(history, results_dir):
    if not history:
        return

    # Plot Accuracy
    plt.figure(figsize=(10, 6))
    plt.plot(history['accuracy'], label='Train Accuracy')
    plt.plot(history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(loc='lower right')
    plt.savefig(os.path.join(results_dir, 'training_accuracy.png'))
    plt.close()

    # Plot Loss
    plt.figure(figsize=(10, 6))
    plt.plot(history['loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')
    plt.savefig(os.path.join(results_dir, 'training_loss.png'))
    plt.close()
    print("Training history plots saved.")

def plot_normalized_confusion_matrix(y_true, y_pred, class_names, results_dir):
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Normalized Confusion Matrix')
    plt.savefig(os.path.join(results_dir, 'confusion_matrix_normalized.png'))
    plt.close()
    print("Normalized confusion matrix saved.")

def plot_roc_curves(y_test, y_score, class_names, results_dir):
    n_classes = len(class_names)
    
    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Plot all ROC curves
    plt.figure(figsize=(12, 8))
    colors = cycle(['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan'])
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label='ROC curve of class {0} (area = {1:0.2f})'
                 ''.format(class_names[i], roc_auc[i]))

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc="lower right")
    plt.savefig(os.path.join(results_dir, 'roc_curves.png'))
    plt.close()
    print("ROC curves saved.")

def plot_precision_recall_curves(y_test, y_score, class_names, results_dir):
    n_classes = len(class_names)
    precision = dict()
    recall = dict()
    average_precision = dict()
    
    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(y_test[:, i], y_score[:, i])
        average_precision[i] = average_precision_score(y_test[:, i], y_score[:, i])

    plt.figure(figsize=(12, 8))
    colors = cycle(['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan'])
    for i, color in zip(range(n_classes), colors):
        plt.plot(recall[i], precision[i], color=color, lw=2,
                 label='PR curve of class {0} (AP = {1:0.2f})'
                 ''.format(class_names[i], average_precision[i]))

    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend(loc="lower left")
    plt.savefig(os.path.join(results_dir, 'precision_recall_curves.png'))
    plt.close()
    print("Precision-Recall curves saved.")

def evaluate():
    results_dir = 'results'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    # Load data
    print("Loading data for evaluation...")
    _, X_test, _, y_test, _ = load_and_preprocess_data()
    
    # Load model and encoder
    print("Loading model and encoder...")
    try:
        model = tf.keras.models.load_model('models/multiclass_ids_model.keras')
        encoder = joblib.load('models/label_encoder.pkl')
    except Exception as e:
        print(f"Error loading model or encoder: {e}")
        print("Please run src/train.py first.")
        return

    # Load training history if available
    try:
        history = joblib.load('models/training_history.pkl')
        plot_training_history(history, results_dir)
    except:
        print("Training history not found. Skipping history plots.")

    # Predict
    print("Predicting...")
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    class_names = encoder.classes_
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(cm)
    
    # Classification Report
    print("\nClassification Report:")
    report_dict = classification_report(y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))
    
    # Save report to CSV
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(os.path.join(results_dir, 'report.csv'))
    print(f"Classification report saved to '{os.path.join(results_dir, 'report.csv')}'")
    
    # Plot Standard Confusion Matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(results_dir, 'confusion_matrix.png'))
    plt.close()
    print("Confusion matrix saved.")

    # Plot Normalized Confusion Matrix
    plot_normalized_confusion_matrix(y_true, y_pred, class_names, results_dir)

    # Plot ROC and PR Curves
    # y_test is already one-hot encoded from load_and_preprocess_data
    plot_roc_curves(y_test, y_pred_probs, class_names, results_dir)
    plot_precision_recall_curves(y_test, y_pred_probs, class_names, results_dir)

if __name__ == "__main__":
    evaluate()
