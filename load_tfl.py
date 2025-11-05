import tensorflow as tf
import numpy as np

interpreter = tf.lite.Interpreter(model_path="model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

interpreter.set_tensor(input_details[0]['index'], np.array([[20.0]], dtype=np.float32))
interpreter.invoke()

output = interpreter.get_tensor(output_details[0]['index'])
print("TFLite output:", output)
