import os
import numpy as np
import joblib
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from data_preprocessing import load_and_preprocess_data
from model import build_multiclass_model

def train():
    # Load data
    print("Loading and preprocessing data...")
    X_train, X_test, y_train, y_test, encoder = load_and_preprocess_data()
    
    input_dim = X_train.shape[1]
    num_classes = y_train.shape[1]
    
    print(f"Input dimension: {input_dim}")
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {encoder.classes_}")
    
    # Build model
    print("Building model...")
    model = build_multiclass_model(input_dim, num_classes)
    model.summary()
    
    # Define Callbacks
    early_stopping = EarlyStopping(
        monitor='val_loss', 
        patience=3, 
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.5, 
        patience=2, 
        min_lr=0.00001,
        verbose=1
    )

    # Train model
    print("Training model...")
    history = model.fit(X_train, y_train, 
                        epochs=15, 
                        batch_size=32, 
                        validation_split=0.2,
                        callbacks=[early_stopping, reduce_lr],
                        verbose=1)
    
    # Save model and encoder
    if not os.path.exists('models'):
        os.makedirs('models')
        
    model.save('models/multiclass_ids_model.keras')
    joblib.dump(encoder, 'models/label_encoder.pkl')
    joblib.dump(history.history, 'models/training_history.pkl')
    
    print("Model, encoder, and training history saved to 'models/' directory.")
    
    # Basic evaluation on test set
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    train()
