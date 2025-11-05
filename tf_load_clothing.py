import tensorflow as tf
import numpy as np

import pathlib

print('TensorFlow Lite Load')

filename='model_clothing.tflite'
print('Reading model file:',filename)


interpreter=tf.lite.Interpreter(model_path=filename)
interpreter.allocate_tensors()

input_details=interpreter.get_input_details()
print('inputs details:',input_details)
output_details=interpreter.get_output_details()
print('output details:', output_details)


