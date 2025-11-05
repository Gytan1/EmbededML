import numpy as np 
import cv2
import os
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import Conv2D,MaxPooling2D,Flatten,Dense,Dropout

from tensorflow.keras.optimizers import Adam


import tensorflow as tf 


data_dir="face"

img_width,img_height=64,64

def load_data(data_dir):
    x=[]
    y=[]

    label_dict={}
    current_label=0

    for subdir in os.listdir(data_dir):
        if os.path.isdir(os.path.join(data_dir,subdir)):
            for filename in os.listdir(os.path.join(data_dir,subdir)):
                img_path=os.path.join(data_dir,subdir,filename)
                img=cv2.imread(img_path)
                if img is not None:
                    img=cv2.resize(img,(img_width,img_height))
                    x.append(img)
                    if subdir not in label_dict:
                        label_dict[subdir]=current_label
                        current_label+=1
                    y.append(label_dict[subdir])

    x=np.array(x,dtype=np.float32)/255.0

    y=to_categorical(y)
    return x,y, label_dict


def build_model(input_shape, num_classes):

    model=Sequential([
        Conv2D(32,(3,3),input_shape=input_shape,activation='relu'),
        MaxPooling2D((2,2)),
        Conv2D(64,(3,3),activation='relu'),
        MaxPooling2D((2,2)),
        Flatten(),
        Dense(64,activation='relu'),
        Dropout(0.5),
        Dense(num_classes,activation='softmax')
    ])
    model.compile(optimizer=Adam(lr=0.0001),loss='categorical_crossentropy',metrics=['accuracy'])
    return model

def main():
    X,y,labels_dict=load_data(data_dir)
    X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=42)
    model=build_model((img_width,img_height,3),len(labels_dict))
    model.summary()

    model.fit(X_train,y_train,batch_size=32,epochs=20,validation_data=(X_test,y_test))

    converter=tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model=converter.convert()

    file="face_rec_model.tflite"
    with open(file, 'wb') as f:
        f.write(tflite_model)
    print(f'Wrote{file}')


    file="label.txt"

    with open(file,'w') as f:
        for labels,idx in labels_dict.items():
            f.write(f'{idx}{labels}\n')
    print(f'Wrote {file}')


if __name__=='__main__':
    main()







