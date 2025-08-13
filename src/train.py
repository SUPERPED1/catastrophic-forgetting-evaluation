import pandas as pd
from sklearn.model_selection import train_test_split
from src.data_preprocessing import Preprocessor
from src.models import build_v1, build_v2, build_v3, build_v4
import argparse
import os

def train(model_version, epochs, batch_size):
    # Load and preprocess data
    preprocessor = Preprocessor()
    df_normal = preprocessor.load_data("datasets/LMD-202 Normal.csv", "Normal")
    df_malicious = preprocessor.load_data("datasets/LMD-EoHT.csv", "Malicious")
    df = pd.concat([df_normal, df_malicious], ignore_index=True)
    df = preprocessor.select_features(df)
    df = preprocessor.concatenate_text_features(df)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['combined_text'], df['Label'], test_size=0.2, random_state=42, stratify=df['Label']
    )

    # Fit tokenizer and label encoder
    preprocessor.fit_tokenizer(X_train)
    preprocessor.fit_label_encoder(y_train)

    # Transform data
    X_train_padded = preprocessor.transform_texts(X_train)
    X_test_padded = preprocessor.transform_texts(X_test)
    y_train_encoded = preprocessor.transform_labels(y_train)
    y_test_encoded = preprocessor.transform_labels(y_test)

    # Build model
    vocab_size = len(preprocessor.tokenizer.word_index) + 1
    num_classes = len(preprocessor.label_encoder.classes_)
    model_builders = {
        "V1": build_v1,
        "V2": build_v2,
        "V3": build_v3,
        "V4": build_v4,
    }
    model = model_builders[model_version](vocab_size, preprocessor.max_sequence_length, num_classes)

    # Train model
    model.fit(X_train_padded, y_train_encoded, epochs=epochs, batch_size=batch_size, validation_split=0.1)

    # Save model and preprocessor
    os.makedirs("models", exist_ok=True)
    model.save(f"models/{model_version}_initial.h5")
    preprocessor.save_tokenizer(f"models/{model_version}_tokenizer.json")
    preprocessor.save_label_encoder(f"models/{model_version}_label_encoder.joblib")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["V1", "V2", "V3", "V4"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    train(args.model, args.epochs, args.batch_size)
