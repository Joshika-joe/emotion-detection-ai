import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ---------------- SETTINGS ----------------
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_CLASSES = 7
# ------------------------------------------

# -------- DATA GENERATORS --------
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_generator = train_datagen.flow_from_directory(
    "train",
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

test_generator = test_datagen.flow_from_directory(
    "test",
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)
# -------------------------------------------

# -------- PRETRAINED BASE --------
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False
# ---------------------------------

# -------- CUSTOM HEAD --------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
output = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
# ------------------------------

# -------- COMPILE (STAGE 1) --------
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
# -----------------------------------

# -------- EARLY STOPPING STAGE 1 --------
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=3,
    restore_best_weights=True
)
# ----------------------------------------

print("🔥 Stage 1 Training Started...")

model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=10,
    callbacks=[early_stop],
    steps_per_epoch=len(train_generator),
    validation_steps=len(test_generator)
)

# =========================================
# 🔥 STAGE 2 — FINE TUNING (REAL BOOST)
# =========================================

base_model.trainable = True

# freeze early layers, train deeper ones
for layer in base_model.layers[:-80]:
    layer.trainable = False

# recompile with very small learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# separate early stopping for fine-tuning
early_stop_ft = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=2,
    restore_best_weights=True
)

print("🔥 Fine-tuning Started...")

model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=5,
    callbacks=[early_stop_ft],
    steps_per_epoch=len(train_generator),
    validation_steps=len(test_generator)
)

# -------- SAVE FINAL MODEL --------
model.save("emotion_model.h5")
print("🔥 Model saved as emotion_model.h5")
# ----------------------------------