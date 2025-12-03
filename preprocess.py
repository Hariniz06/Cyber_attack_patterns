import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_preprocess(path):
    # Load CSV
    data = pd.read_csv(path, header=None)
    print("Original data shape:", data.shape)

    # The last column is the attack label
    data.columns = [f"col_{i}" for i in range(data.shape[1] - 1)] + ["label"]

    # Encode categorical features
    label_encoders = {}
    for col in data.select_dtypes(include=['object']).columns:
        if col != 'label':  # Skip the label column
            le = LabelEncoder()
            data[col] = le.fit_transform(data[col])
            label_encoders[col] = le

    # Encode attack labels
    label_encoder = LabelEncoder()
    data['label'] = label_encoder.fit_transform(data['label'])

    # Scale numeric features
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data.drop('label', axis=1))

    print("✅ Preprocessing complete.")
    return scaled_data, data['label']
