import pandas as pd
from src.data_preprocessing import Preprocessor
from tensorflow.keras.models import load_model
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import argparse
import os

def evaluate(model_path, tokenizer_path, label_encoder_path, data_path):
    # Load model and preprocessor
    model = load_model(model_path)
    preprocessor = Preprocessor()
    preprocessor.load_tokenizer(tokenizer_path)
    preprocessor.load_label_encoder(label_encoder_path)

    # Load data
    # Infer label from filename
    filename = os.path.basename(data_path).lower()
    if 'normal' in filename:
        label = 'Normal'
    elif 'eoht' in filename or 'eors' in filename:
        label = 'Malicious'
    else:
        # Fallback, you may need to adjust this logic based on your file naming conventions
        label = 'Unknown' 

    df = pd.read_csv(data_path, low_memory=False, encoding='latin-1')
    df['Label'] = label
    df = preprocessor.select_features(df)
    df = preprocessor.concatenate_text_features(df)

    # Transform data
    X = preprocessor.transform_texts(df['combined_text'])
    y = preprocessor.transform_labels(df['Label'])

    # Evaluate model
    y_pred_probs = model.predict(X)
    y_pred = y_pred_probs.argmax(axis=1)

    print(f"Evaluation results for {model_path} on {data_path}")
    print("F1 Score (Weighted):", f1_score(y, y_pred, average='weighted'))
    print("Classification Report:")
    print(classification_report(y, y_pred, target_names=preprocessor.label_encoder.classes_))
    print("Confusion Matrix:")
    print(confusion_matrix(y, y_pred))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--tokenizer_path", type=str, required=True)
    parser.add_argument("--label_encoder_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    args = parser.parse_args()
    evaluate(args.model_path, args.tokenizer_path, args.label_encoder_path, args.data_path)
