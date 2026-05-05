# simple_working_model.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os
import matplotlib.pyplot as plt

def create_simple_cnn():
    """Create a very simple but effective CNN"""
    print("🧠 CREATING SIMPLE CNN MODEL")
    
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(176, 176, 3)),
        
        # First conv block - VERY SIMPLE
        layers.Conv2D(16, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        # Second conv block  
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        # Third conv block
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        
        # Classifier
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(4, activation='softmax')
    ])
    
    # Simple optimizer
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_simple_model():
    """Train a simple model that will actually work"""
    print("🚀 TRAINING SIMPLE BUT EFFECTIVE MODEL")
    print("=" * 50)
    
    # Use the improved data path
    data_path = 'oasis_data/processed_improved'
    
    if not os.path.exists(data_path):
        print("❌ Improved data not found. Run regenerate_training_data.py first!")
        return
    
    # Simple data generator
    datagen = keras.preprocessing.image.ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,
        rotation_range=10,
        horizontal_flip=True
    )
    
    train_gen = datagen.flow_from_directory(
        data_path,
        target_size=(176, 176),
        batch_size=16,
        class_mode='categorical',
        subset='training',
        seed=42
    )
    
    val_gen = datagen.flow_from_directory(
        data_path,
        target_size=(176, 176),
        batch_size=16,
        class_mode='categorical', 
        subset='validation',
        seed=42
    )
    
    print(f"📊 Training samples: {train_gen.samples}")
    print(f"📊 Validation samples: {val_gen.samples}")
    
    # Create simple model
    model = create_simple_cnn()
    model.summary()
    
    # Simple training
    print("\n🎯 STARTING TRAINING...")
    history = model.fit(
        train_gen,
        epochs=20,
        validation_data=val_gen,
        verbose=1
    )
    
    # Save model
    model.save('simple_working_model.keras')
    print("💾 Model saved as 'simple_working_model.keras'")
    
    # Quick test
    print("\n🧪 TESTING MODEL...")
    test_predictions(model, val_gen)
    
    return history, model

def test_predictions(model, val_gen):
    """Test the model on validation data"""
    val_gen.reset()
    predictions = model.predict(val_gen, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    
    class_names = list(val_gen.class_indices.keys())
    
    print("📊 PREDICTION DISTRIBUTION:")
    for i, class_name in enumerate(class_names):
        count = np.sum(predicted_classes == i)
        print(f"  {class_name}: {count} predictions")
    
    # Check if model is learning
    if len(np.unique(predicted_classes)) > 1:
        print("✅ MODEL IS LEARNING - making varied predictions!")
    else:
        print("❌ MODEL STUCK - all predictions are the same")

if __name__ == "__main__":
    train_simple_model()