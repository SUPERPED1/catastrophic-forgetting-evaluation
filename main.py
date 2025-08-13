import argparse
from src.train import train
from src.incremental_learning import incremental_learning
from src.evaluate import evaluate

def main():
    parser = argparse.ArgumentParser(description="Main script for the malware detection research project.")
    parser.add_argument("--mode", type=str, required=True, choices=["train", "finetune", "rehearsal", "evaluate"], help="Mode of operation.")
    parser.add_argument("--model", type=str, help="Model version to use (V1, V2, V3, V4). Required for 'train' mode.")
    parser.add_argument("--initial_model_path", type=str, help="Path to the initial model. Required for 'finetune' and 'rehearsal' modes.")
    parser.add_argument("--model_path", type=str, help="Path to the model to evaluate. Required for 'evaluate' mode.")
    parser.add_argument("--data_path", type=str, help="Path to the data for evaluation. Required for 'evaluate' mode.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of epochs for training.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training.")
    parser.add_argument("--use_custom_dataset", action="store_true", help="Use the custom dataset for incremental learning.")

    args = parser.parse_args()

    if args.mode == "train":
        if not args.model:
            parser.error("'train' mode requires the --model argument.")
        train(args.model, args.epochs, args.batch_size)

    elif args.mode in ["finetune", "rehearsal"]:
        if not args.initial_model_path:
            parser.error(f"'{args.mode}' mode requires the --initial_model_path argument.")
        model_name = args.initial_model_path.split('/')[-1].split('_')[0]
        tokenizer_path = f"models/{model_name}_tokenizer.json"
        label_encoder_path = f"models/{model_name}_label_encoder.joblib"
        incremental_learning(args.mode, args.initial_model_path, tokenizer_path, label_encoder_path, args.epochs, args.batch_size, args.use_custom_dataset)

    elif args.mode == "evaluate":
        if not args.model_path or not args.data_path:
            parser.error("'evaluate' mode requires the --model_path and --data_path arguments.")
        model_name = args.model_path.split('/')[-1].split('_')[0]
        tokenizer_path = f"models/{model_name}_tokenizer.json"
        label_encoder_path = f"models/{model_name}_label_encoder.joblib"
        evaluate(args.model_path, tokenizer_path, label_encoder_path, args.data_path)

if __name__ == "__main__":
    main()
