#!/usr/bin/env python3
import pathlib
import tensorflow as tf 
import numpy as np
class MyCallback(tf.keras.callbacks.Callback):
	def on_epoch_end(self,epoch,logs={}):
		if(logs.get('accuracy')>0.95):
			print('\nReached 95% accuracy')
			self.model.stop_training=True
callbacks=MyCallback()

data=tf.keras.datasets.fashion_mnist

(training_images,training_labels),(test_images,test_labels)=data.load_data()

training_images=training_images/255.0
test_images=test_images/255.0

model=tf.keras.Sequential(
	[
		tf.keras.layers.Flatten(input_shape=(28,28)),
		tf.keras.layers.Dense(128,activation=tf.nn.relu),
		tf.keras.layers.Dense(10,activation=tf.nn.softmax)
	]
)

model.compile(optimizer='adam',
loss='sparse_categorical_crossentropy',
metrics=['accuracy'])

model.fit(training_images,training_labels, epochs=50,callbacks=[callbacks])

model.evaluate(test_images,test_labels)

classifications=model.predict(test_images)
pred_class=np.argmax(classifications,axis=1)
print(pred_class[0])
print(test_labels[0])

print(pred_class[1])
print(test_labels[1])


saved_model_dir='saved_clothing_model_dir'
print('Saving the model here:',saved_model_dir)
tf.saved_model.save(model,saved_model_dir)


print('Convert model to Tensorflow Lite')
converter=tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
tflite_model=converter.convert()

filename='model_clothing.tflite'
tflite_model_file=pathlib.Path(filename)
tflite_model_file.write_bytes(tflite_model)
print('File Written:',filename)



