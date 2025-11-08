import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers,models 
# Step 1: Load the Data
def load_data(directory='waveform_data'):
    data = []
    labels = []

    for filename in os.listdir(directory):
        if filename.endswith('.csv'):
            filepath = os.path.join(directory, filename)
            df = pd.read_csv(filepath)
            
            waveform = df['Voltage (V)'].values
            label = df['Label'].values[0] 

            data.append(waveform)
            labels.append(label)

    data = np.array(data)
    labels = np.array(labels)

    return data, labels


def preprocess_data(data, labels):
    le = LabelEncoder()
    labels = le.fit_transform(labels)
    data = data.reshape((data.shape[0], data.shape[1], 1))
    data = data / np.max(np.abs(data), axis=1, keepdims=True)

    return data, labels

def build_model(input_shape):
    model = models.Sequential([
        layers.Conv1D(32, 3, activation='relu', input_shape=input_shape),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 3, activation='relu'),
        layers.MaxPooling1D(2),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(3, activation='softmax') 
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model
def train_model(model,X_train,y_train,X_val,y_val):
    history=model.fit(X_train,y_train,epochs=10,validation_data=(X_val,y_val))
    return history


def evaluate_model(model,X_test,y_test):
    loss,accuracy=model.evaluate(X_test,y_test)
    print(f'Test Accuracy: {accuracy*100:.2f}%')


def main():
    data, labels = load_data()
    data, labels = preprocess_data(data, labels)
    X_train, X_test, y_train, y_test = train_test_split(
        data, labels, test_size=0.2, random_state=42
    )
    model = build_model(X_train.shape[1:])
    train_model(model, X_train, y_train, X_test, y_test)
    evaluate_model(model, X_test, y_test)

    print("Model summary:")
    model.summary()

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    tflite_filename = 'waveform-model.tflite'
    with open(tflite_filename, 'wb') as f:
        f.write(tflite_model)
    print(f"Wrote {tflite_filename}")


    label_filename = 'waveform-labels.txt'
    with open(label_filename, 'w') as f:
        f.write('0 Normal\n')
        f.write('1 Power Outage\n')
        f.write('2 Capped\n')
    print(f"Wrote {label_filename}")


if __name__ == "__main__":
    main()