import numpy as np
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers,models 




def load_data():
    sine_wave=pd.read_csv('waveform.csv')['Voltage (v)'].values
    zero_wave=pd.read_csv("power_outage.csv")['Voltage (v)'].values
    capped_wave=pd.read_csv('waveform-capped.csv')['Voltage (v)'].values


    return sine_wave,zero_wave, capped_wave


def preprocess_data(sin_wave,zero_wave,capped_wave):
    X=np.vstack((sin_wave,zero_wave,capped_wave))
    y=np.array(['sin_wave','zero_wave','capped_wave'])
    le=LabelEncoder()
    y=le.fit_transform(y)
    X=X.reshape((X.shape[0],X.shape[1],1))
    return X,y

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
    sine_wave, zero_wave, capped_wave = load_data()
    X, y = preprocess_data(sine_wave, zero_wave, capped_wave)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = build_model(X_train.shape[1:])
    train_model(model, X_train, y_train, X_test, y_test)
    evaluate_model(model, X_test, y_test)

if __name__ == "__main__":
    main()