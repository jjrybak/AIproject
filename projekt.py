import tensorflow as tf
import keras
import numpy as np
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, BatchNormalization
from keras.optimizers import Adam
import matplotlib.pyplot as plt

directory = "projekt/dane"

train, test = keras.utils.image_dataset_from_directory(
    directory,
    labels="inferred",
    label_mode="categorical",
    class_names=None,
    color_mode="rgb",
    batch_size=64, #BATCH SIZE CHANGES HERE
    image_size=(227, 227),
    shuffle=True,
    seed=6762137,
    validation_split=0.2,
    subset="both",
    interpolation="bilinear",
    follow_links=False,
    crop_to_aspect_ratio=False,
    #pad_to_aspect_ratio=False,
    #data_format=None,
    #format="tf",
    #verbose=True,
)

print("checkpoint 1")
gtrain = train.map(
    lambda image, label: (
        tf.cast(tf.image.rgb_to_grayscale(image), tf.float32) / 255.0,
        label
    )
)

print("checkpoint 2")
gtest = test.map(
    lambda image, label: (
        tf.cast(tf.image.rgb_to_grayscale(image), tf.float32) / 255.0,
        label
    )
)
print("checkpoint 3")

##########################   model DNN   ###################
batch_size = 64
epochs = 7 #zmiana z 10

model = Sequential()
model.add(Flatten(input_shape=(227,227,1)))

model.add(Dense(256, activation='relu', ))
model.add(BatchNormalization())
model.add(Dropout(0.5))

model.add(Dense(64, activation='relu', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Dropout(0.4))

model.add(Dense(16, activation='relu', kernel_initializer='he_normal'))
model.add(BatchNormalization())
model.add(Dropout(0.4))

model.add(Dense(2, activation='softmax'))

model.compile(optimizer=Adam(learning_rate=0.000001),loss="categorical_crossentropy",metrics=['accuracy'])

historyDNN = model.fit(gtrain, batch_size=batch_size,epochs=epochs, verbose=1, validation_data=gtest)

model.summary()

plt.figure(0)
plt.plot(historyDNN.history['accuracy'], 'r')
plt.plot(historyDNN.history['val_accuracy'],'g')
plt.show()

plt.figure(1)
plt.plot(historyDNN.history['loss'], 'r')
plt.plot(historyDNN.history['val_loss'],'g')
plt.show()

score = model.evaluate(gtest,verbose=0)

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

y_true = np.concatenate([y for x, y in gtest], axis=0).argmax(axis=1)
y_pred = model.predict(gtest).argmax(axis=1)

cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=("Negative","Positive"))
disp.plot()
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.title('Confusion Matrix - DNN')
plt.show()


print("testloss:", score[0])
print("testacc: ",score[1])

print("end of DNN \n")

#############    model CNN    ############

batch_size2 = 64
epochs2 = 7 #zmiana z 10 

model2 = Sequential()

model2.add(Conv2D(filters=32, kernel_size=(3,3), input_shape=(227,227,1), activation="relu",padding='same'))
model2.add(BatchNormalization())

model2.add(Conv2D(filters=32, kernel_size=(3,3), input_shape=(227,227,1), activation="relu",padding='same'))
model2.add(BatchNormalization())

model2.add(MaxPooling2D(pool_size=(2,2)))
model2.add(Dropout(0.25))

model2.add(Conv2D(filters=64, kernel_size=(3,3), input_shape=(227,227,1), activation="relu",padding='same'))
model2.add(BatchNormalization())

model2.add(MaxPooling2D(pool_size=(2,2))) #dodane???
model2.add(Dropout(0.25))

model2.add(Conv2D(filters=64, kernel_size=(3,3), input_shape=(227,227,1), activation="relu",padding='same'))
model2.add(BatchNormalization())

model2.add(MaxPooling2D(pool_size=(2,2)))
model2.add(Dropout(0.25))

model2.add(Flatten())
model2.add(Dense(128, activation='relu'))
model2.add(Dropout(0.5))
model2.add(Dense(2,activation='softmax'))

model2.compile(optimizer=Adam(learning_rate=0.0001),loss="categorical_crossentropy",metrics=['accuracy'])

model2.summary()

historyCNN = model2.fit(gtrain,batch_size=batch_size2,epochs=epochs2, validation_data=gtest)

plt.figure(2)
plt.plot(historyCNN.history['accuracy'], 'r')
plt.plot(historyCNN.history['val_accuracy'],'g')
plt.show()

plt.figure(3)
plt.plot(historyCNN.history['loss'], 'r')
plt.plot(historyCNN.history['val_loss'],'g')
plt.show()

y_pred2 = model2.predict(gtest).argmax(axis=1)

cm2 = confusion_matrix(y_true, y_pred2)

disp2 = ConfusionMatrixDisplay(confusion_matrix=cm2, display_labels=("Negative","Positive"))
disp2.plot()
plt.ylabel('True Class')
plt.xlabel('Predicted Class')
plt.title('Confusion Matrix - CNN')
plt.show()

score = model2.evaluate(gtest,verbose=0)
print("testloss:", score[0])
print("testacc: ",score[1])
print("end of CNN")