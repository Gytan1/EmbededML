import tensorflow as tf
import numpy as np
import pathlib


x = np.array([0,1,2,3,4,5,6], dtype=float)
y = np.array([0,2,4,6,8,10,12], dtype=float)


model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1,)),
    tf.keras.layers.Dense(units=1)
])

model.compile(optimizer='sgd', loss='mean_squared_error')
model.fit(x, y, epochs=400, verbose=0)

print("Test prediction:", model.predict([20.0]))

saved_model_dir = "saved_model"
tf.saved_model.save(model, saved_model_dir)
print(f"model saved at {saved_model_dir}")

converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
tflite_model = converter.convert()

tflite_model_file = pathlib.Path("model.tflite")
tflite_model_file.write_bytes(tflite_model)
print(f"✅ TensorFlow Lite model saved as {tflite_model_file}")
