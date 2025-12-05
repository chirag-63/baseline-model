import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.utils import to_categorical

import glob
import os

def map_attack_types(label):
    """
    Maps specific attack types to broader categories based on the new dataset.
    """
    label = str(label)
    if 'Benign' in label:
        return 'Benign'
    elif 'DDoS' in label:
        return 'DDoS'
    elif 'DoS' in label:
        return 'DoS'
    elif 'Mirai' in label:
        return 'Mirai'
    elif 'Recon' in label or 'VulnerabilityScan' in label:
        return 'Recon'
    elif 'XSS' in label or 'SqlInjection' in label or 'CommandInjection' in label or 'Uploading_Attack' in label or 'BrowserHijacking' in label or 'Backdoor_Malware' in label or 'DNS_Spoofing' in label:
        return 'Web'
    elif 'MITM' in label:
        return 'Spoofing'
    elif 'BruteForce' in label:
        return 'BruteForce'
    else:
        return 'Other'

def load_and_preprocess_data(data_dir='data'):
    """
    Loads data, maps labels, encodes them, and splits into train/test.
    """
    print(f"Loading data from {data_dir}...")
    csv_files = glob.glob(os.path.join(data_dir, '*.csv'))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    
    df_list = []
    for file in csv_files:
        print(f"Reading {file}...")
        df_list.append(pd.read_csv(file))
    
    df = pd.concat(df_list, ignore_index=True)
    print(f"Combined dataset shape: {df.shape}")

    df['attack_category'] = df['label'].apply(map_attack_types)
    
    print("Class distribution:")
    print(df['attack_category'].value_counts())

    X = df.drop(['label', 'attack_category'], axis=1)
    X = X.select_dtypes(include=[np.number])
    
    # Fill NaNs if any
    X = X.fillna(0)
    
    X = X.values
    y = df['attack_category'].values

    # Encode labels
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    y_categorical = to_categorical(y_encoded)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, encoder
