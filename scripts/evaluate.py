import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

model = tf.keras.models.load_model("models/transfer_model.h5")

test_gen = ImageDataGenerator(rescale=1./255)

test_data = test_gen.flow_from_directory(
    "data/test",
    target_size=(224,224),
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

preds = model.predict(test_data)
y_pred = np.argmax(preds, axis=1)

print("Classification Report:")
print(classification_report(test_data.classes, y_pred, target_names=test_data.class_indices.keys()))

print("Confusion Matrix:")
print(confusion_matrix(test_data.classes, y_pred))
