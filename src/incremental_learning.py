import pandas as pd
from sklearn.model_selection import train_test_split
from src.data_preprocessing import Preprocessor
from tensorflow.keras.models import load_model
import argparse
import os
import numpy as np

def incremental_learning(mode, model_path, tokenizer_path, label_encoder_path, epochs, batch_size, use_custom_dataset):
    # Load pre-trained model and preprocessor
    model = load_model(model_path)
    preprocessor = Preprocessor()
    preprocessor.load_tokenizer(tokenizer_path)
    preprocessor.load_label_encoder(label_encoder_path)

    # Load new data (D2)
    df_malicious = preprocessor.load_data("datasets/LMD-2023EoRS.csv", "Malicious")
    if use_custom_dataset:
        # Use the private 'normal.csv' as the normal data for D2
        df_normal = preprocessor.load_data("datasets/normal.csv", "Normal")
    else:
        # As a fallback, we'll use the LMD-2022 Normal data. 
        # In a real scenario, you might want to specify another file.
        df_normal = preprocessor.load_data("datasets/LMD-202 Normal.csv", "Normal")

    df = pd.concat([df_normal, df_malicious], ignore_index=True)
    df = preprocessor.select_features(df)
    df = preprocessor.concatenate_text_features(df)

    # Transform data
    X_new = preprocessor.transform_texts(df['combined_text'])
    y_new = preprocessor.transform_labels(df['Label'])

    if mode == 'rehearsal':
        # Load a sample of the original training data (D1)
        df_d1_normal = preprocessor.load_data("datasets/LMD-202 Normal.csv", "Normal")
        df_d1_malicious = preprocessor.load_data("datasets/LMD-EoHT.csv", "Malicious")
        df_d1 = pd.concat([df_d1_normal, df_d1_malicious], ignore_index=True)
        df_d1 = preprocessor.select_features(df_d1)
        df_d1 = preprocessor.concatenate_text_features(df_d1)
        X_d1 = preprocessor.transform_texts(df_d1['combined_text'])
        y_d1 = preprocessor.transform_labels(df_d1['Label'])
        
        # Combine new data with a 5% sample of the original data
        sample_indices = np.random.choice(len(X_d1), size=int(0.05 * len(X_d1)), replace=False)
        X_rehearsal = np.concatenate([X_new, X_d1[sample_indices]])
        y_rehearsal = np.concatenate([y_new, y_d1[sample_indices]])
        X_train, y_train = X_rehearsal, y_rehearsal
    else: # finetune
        X_train, y_train = X_new, y_new

    # Retrain model
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.1)

    # Save updated model
    model_name = os.path.basename(model_path).split('.')[0]
    model.save(f"models/{model_name}_{mode}.h5")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["finetune", "rehearsal"])
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--label_encoder_path", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--use_custom_dataset", action="store_true")
    args = parser.parse_args()
    incremental_learning(args.mode, args.model_path, args.tokenizer_path, args.label_encoder_path, args.epochs, args.batch_size, args.use_custom_dataset)
