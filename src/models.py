from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Embedding, Conv1D, MaxPooling1D, LSTM, Bidirectional,
    Attention, Concatenate, Flatten, Dense, Dropout, BatchNormalization
)
from tensorflow.keras.regularizers import l2

def build_v1(vocab_size, max_sequence_length, num_classes):
    """CNN-Only Model"""
    input_layer = Input(shape=(max_sequence_length,))
    embedding_layer = Embedding(input_dim=vocab_size, output_dim=128, mask_zero=True)(input_layer)
    x = Dropout(0.2)(embedding_layer)
    x = Conv1D(64, 5, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.3)(x)
    x = Conv1D(128, 5, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.3)(x)
    x = Flatten()(x)
    x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    output_layer = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=input_layer, outputs=output_layer)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def build_v2(vocab_size, max_sequence_length, num_classes):
    """CNN + 2 Bi-LSTM layers + Attention"""
    input_layer = Input(shape=(max_sequence_length,))
    embedding_layer = Embedding(input_dim=vocab_size, output_dim=128, mask_zero=True)(input_layer)
    x = Dropout(0.2)(embedding_layer)
    x = Conv1D(64, 5, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.3)(x)
    x = Conv1D(128, 5, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.3)(x)
    b1 = Bidirectional(LSTM(80, return_sequences=True, dropout=0.2))(x)
    b2 = Bidirectional(LSTM(80, return_sequences=True, dropout=0.2))(b1)
    a1 = Attention()([b2, b2])
    x = Flatten()(a1)
    x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    output_layer = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=input_layer, outputs=output_layer)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def build_v3(vocab_size, max_sequence_length, num_classes):
    """CNN + 1 Bi-LSTM layer + Attention"""
    input_layer = Input(shape=(max_sequence_length,))
    embedding_layer = Embedding(input_dim=vocab_size, output_dim=128, mask_zero=True)(input_layer)
    x = Dropout(0.2)(embedding_layer)
    x = Conv1D(64, 5, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.3)(x)
    x = Conv1D(128, 5, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.3)(x)
    b1 = Bidirectional(LSTM(80, return_sequences=True, dropout=0.2))(x)
    a1 = Attention()([b1, b1])
    x = Flatten()(a1)
    x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    output_layer = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=input_layer, outputs=output_layer)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

def build_v4(vocab_size, max_sequence_length, num_classes):
    """CNN + Parallel Bi-LSTM layers (No Attention)"""
    input_layer = Input(shape=(max_sequence_length,))
    embedding_layer = Embedding(input_dim=vocab_size, output_dim=128, mask_zero=True)(input_layer)
    x = Dropout(0.2)(embedding_layer)
    x = Conv1D(64, 5, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.3)(x)
    x = Conv1D(128, 5, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = MaxPooling1D(2)(x)
    x = Dropout(0.3)(x)
    b1 = Bidirectional(LSTM(80, return_sequences=False, dropout=0.2))(x)
    b2 = Bidirectional(LSTM(80, return_sequences=False, dropout=0.2))(x)
    x = Concatenate()([b1, b2])
    x = Dense(256, activation='relu', kernel_regularizer=l2(0.001))(x)
    x = BatchNormalization()(x)
    x = Dropout(0.5)(x)
    output_layer = Dense(num_classes, activation='softmax')(x)
    model = Model(inputs=input_layer, outputs=output_layer)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model
