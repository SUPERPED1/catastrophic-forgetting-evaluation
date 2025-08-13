import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib
import json

class Preprocessor:
    def __init__(self, max_num_words=5000, max_sequence_length=256):
        self.max_num_words = max_num_words
        self.max_sequence_length = max_sequence_length
        self.tokenizer = Tokenizer(num_words=self.max_num_words, oov_token="<OOV>")
        self.label_encoder = LabelEncoder()

    def load_data(self, file_path, label):
        df = pd.read_csv(file_path, low_memory=False, encoding='latin-1')
        df['Label'] = label
        return df

    def select_features(self, df):
        features = [
            'Image', 'CommandLine', 'ParentImage', 'ParentCommandLine', 'TargetFilename',
            'TargetObject', 'PipeName', 'ImageLoaded', 'CallTrace', 'OriginalFileName',
            'SignatureStatus', 'User', 'IntegrityLevel', 'DestinationIp',
            'DestinationPortName', 'QueryName', 'SourceHostname', 'DestinationHostname'
        ]
        return df[features + ['Label']]

    def concatenate_text_features(self, df):
        text_features = [col for col in df.columns if col != 'Label']
        for col in text_features:
            df[col] = df[col].astype(str).fillna('')
        df['combined_text'] = df[text_features].agg(' '.join, axis=1)
        return df

    def fit_tokenizer(self, texts):
        self.tokenizer.fit_on_texts(texts)

    def transform_texts(self, texts):
        sequences = self.tokenizer.texts_to_sequences(texts)
        padded_sequences = pad_sequences(sequences, maxlen=self.max_sequence_length)
        return padded_sequences

    def fit_label_encoder(self, labels):
        self.label_encoder.fit(labels)

    def transform_labels(self, labels):
        return self.label_encoder.transform(labels)

    def save_tokenizer(self, path):
        tokenizer_json = self.tokenizer.to_json()
        with open(path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(tokenizer_json, ensure_ascii=False))

    def load_tokenizer(self, path):
        with open(path) as f:
            data = json.load(f)
            self.tokenizer = tokenizer_from_json(data)

    def save_label_encoder(self, path):
        joblib.dump(self.label_encoder, path)

    def load_label_encoder(self, path):
        self.label_encoder = joblib.load(path)
