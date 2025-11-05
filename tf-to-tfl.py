import os
import pathlib
import tensorflow as tf
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


x=np.array([0,1,2,3,4,5,5], dtype= float)
y=np.array([0,2,4,6,8,10,12], dtype=float)

# Define a layer
# -There are many different layer types
#       -Here we use a "Dense3 layer
#       -With One neuron
#       --And only one input
layer=Dense(units=1, input_shape=[1])
#Define layers using Sequential
# Only one layer here
model=Sequential([layer])
#Compile the model
# Optimize the model using sgd (stochastic gradiant descent)
#Use a loss function (mean_squared_error) to determine how far off
model.compile(optimizer= 'sgd', loss='mean_squared_error')
model.fit(x,y, epochs=400)
print(model.predict(np.array([20.0])))
print('what was learned :{}'.format(layer.get_weights()))
saved_model_dir='saved_model_dir'
tf.saved_model.save(model,saved_model_dir)
print('Saving the model here:', saved_model_dir)
tf.saved_model.save(model,saved_model_dir)
print('Convert model to TensorFlow Lite')
converter=tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS
,tf.lite.OpsSet.SELECT_TF_OPS]
tflite_model=converter.convert()

filename='model.tflite'
tflite_model_file=pathlib.Path(filename)
tflite_model_file.write_bytes(tflite_model)
print('File written:',filename)


