import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
# load data

(X_train,Y_train),(X_test,Y_test)=mnist.load_data()

# normalize
X_train=X_train/255.0
X_test=X_test/255.0

# flatten
X_train = X_train.reshape(-1, 784)
X_test = X_test.reshape(-1, 784)

# model
model=Sequential([
    Dense(25,activation='relu'),
    Dense(15,activation='relu'),
    Dense(10,activation='linear'),
])

# compile
from tensorflow.keras.losses import SparseCategoricalCrossentropy
model.compile(loss=SparseCategoricalCrossentropy(from_logits=True),
              optimizer=tf.keras.optimizers.Adam(0.001),
              metrics=['accuracy'])

# train
model.fit(X_train,Y_train,epochs=10)

# evaluate
loss,acc=model.evaluate(X_test,Y_test)
print("test accuracy:",acc)


# predictions
logits=model(X_test)
probs=tf.nn.softmax(logits)
predictions = np.argmax(probs, axis=1)
print("predicted:",predictions[:10])
print("actual:",Y_test[:10])

# sanity check
accuracy = np.mean(predictions == Y_test)
print("Manual Accuracy:", accuracy)


# visualizer
sample=X_test[0].reshape(1,784)
logits=model(sample)
prob=tf.nn.softmax(logits)
pred=np.argmax(prob)

plt.imshow(X_test[0].reshape(28,28), cmap='gray')
plt.title(f"predicted :{pred}|Actual : {Y_test[0]}")
plt.axis('off')
plt.show()