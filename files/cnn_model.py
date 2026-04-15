"""
CNN model for blood cancer detection using ResNet-50 transfer learning.
Fine-tunes the last 20 layers of ResNet-50 on 224x224 blood cell images.
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30


def build_cnn(num_classes=2):
    """
    ResNet-50 transfer learning model.
    Freezes early layers; fine-tunes last 20.
    Adds custom classification head with Dropout.
    """
    base = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3)
    )

    # Freeze early layers — keep pre-trained low-level features
    for layer in base.layers[:-20]:
        layer.trainable = False

    # Custom classification head
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base.input, outputs=out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def get_generators(train_dir, val_dir):
    """Data augmentation pipeline. Only augments training data."""
    train_gen = ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.15,
        brightness_range=[0.8, 1.2]
    )
    val_gen = ImageDataGenerator(rescale=1. / 255)

    train_flow = train_gen.flow_from_directory(
        train_dir, target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE, class_mode='sparse',
        shuffle=True
    )
    val_flow = val_gen.flow_from_directory(
        val_dir, target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE, class_mode='sparse',
        shuffle=False
    )
    return train_flow, val_flow


def train_cnn(train_dir, val_dir, save_path='models/cnn_model.h5'):
    """
    Train CNN with:
    - EarlyStopping (patience=7)
    - ReduceLROnPlateau (halves LR every 3 stagnant epochs)
    - ModelCheckpoint (saves best val_accuracy)
    """
    model = build_cnn()
    model.summary()

    train_flow, val_flow = get_generators(train_dir, val_dir)

    callbacks = [
        EarlyStopping(patience=7, restore_best_weights=True,
                      monitor='val_accuracy', verbose=1),
        ReduceLROnPlateau(factor=0.5, patience=3,
                          min_lr=1e-7, verbose=1),
        ModelCheckpoint(save_path, save_best_only=True,
                        monitor='val_accuracy', verbose=1)
    ]

    history = model.fit(
        train_flow,
        epochs=EPOCHS,
        validation_data=val_flow,
        callbacks=callbacks,
        verbose=1
    )

    best_val_acc = max(history.history['val_accuracy'])
    print(f"\nBest val accuracy: {best_val_acc:.4f}")
    print(f"Model saved → {save_path}")
    return model, history


def predict(model_path, image_path):
    """Predict ALL vs HEM for a single image using trained CNN."""
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing import image as keras_image

    model = load_model(model_path)
    img = keras_image.load_img(image_path, target_size=IMAGE_SIZE)
    x = keras_image.img_to_array(img) / 255.0
    x = np.expand_dims(x, axis=0)

    probs = model.predict(x, verbose=0)[0]
    label = "ALL" if probs[1] > 0.5 else "HEM"
    return {
        "label": label,
        "confidence_ALL": round(float(probs[1]), 4),
        "confidence_HEM": round(float(probs[0]), 4)
    }


if __name__ == '__main__':
    # Expects data/train/ALL/ and data/train/HEM/ directories
    train_cnn('data/train', 'data/val')
