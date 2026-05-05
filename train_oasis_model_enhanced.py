# train_oasis_model_enhanced.py
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight
import json

class OASISModelTrainer:
    def __init__(self, data_path='oasis_data/processed'):
        self.data_path = data_path
        self.img_size = (176, 176)
        self.batch_size = 32
        self.epochs = 30
        self.num_classes = 4
        self.class_names = ['NonDemented', 'VeryMildDemented', 'MildDemented', 'ModerateDemented']
        
    def analyze_dataset(self):
        """Analyze the processed OASIS dataset"""
        print("📊 Analyzing OASIS Dataset")
        print("=" * 50)
        
        distribution = {}
        total_images = 0
        
        for category in self.class_names:
            category_path = os.path.join(self.data_path, category)
            if os.path.exists(category_path):
                images = [f for f in os.listdir(category_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
                count = len(images)
                distribution[category] = count
                total_images += count
                print(f"✅ {category}: {count} images")
            else:
                distribution[category] = 0
                print(f"❌ {category}: Directory not found")
        
        print(f"📈 TOTAL: {total_images} images")
        
        # Plot distribution
        plt.figure(figsize=(10, 6))
        plt.bar(distribution.keys(), distribution.values(), color=['green', 'orange', 'red', 'darkred'])
        plt.title('OASIS Dataset Distribution')
        plt.ylabel('Number of Images')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('dataset_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return distribution, total_images
    
    def create_advanced_data_generators(self):
        """Create advanced data generators with augmentation"""
        print("\n🔄 Creating data generators...")
        
        # Advanced augmentation for medical images
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=False,  # Usually not flipped vertically in brain MRI
            brightness_range=[0.9, 1.1],
            fill_mode='constant',
            cval=0.0
        )
        
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        train_generator = train_datagen.flow_from_directory(
            self.data_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            seed=42,
            shuffle=True
        )
        
        validation_generator = val_datagen.flow_from_directory(
            self.data_path,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            seed=42,
            shuffle=False
        )
        
        print(f"✅ Training samples: {train_generator.samples}")
        print(f"✅ Validation samples: {validation_generator.samples}")
        print(f"✅ Classes: {train_generator.class_indices}")
        
        return train_generator, validation_generator
    
    def compute_class_weights(self, train_generator):
        """Compute class weights for imbalanced data"""
        print("\n⚖️ Computing class weights...")
        
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(train_generator.classes),
            y=train_generator.classes
        )
        
        class_weight_dict = dict(enumerate(class_weights))
        
        print("Class weights:")
        for class_idx, weight in class_weight_dict.items():
            class_name = list(train_generator.class_indices.keys())[class_idx]
            print(f"  {class_name}: {weight:.2f}")
        
        return class_weight_dict
    
    def create_advanced_model(self):
        """Create an advanced model for OASIS data"""
        print("\n🧠 Creating advanced model architecture...")
        
        # Use EfficientNetB0 for better performance
        base_model = tf.keras.applications.EfficientNetB0(
            input_shape=(*self.img_size, 3),
            include_top=False,
            weights='imagenet',
            pooling='avg'
        )
        
        # Fine-tuning strategy
        base_model.trainable = False
        
        model = keras.Sequential([
            base_model,
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu', 
                        kernel_regularizer=keras.regularizers.l2(0.01)),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax',
                        name='alzheimer_output')
        ])
        
        # Custom optimizer with learning rate scheduling
        initial_learning_rate = 0.001
        lr_schedule = keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate,
            decay_steps=1000,
            decay_rate=0.9,
            staircase=True
        )
        
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
        
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', 
                    tf.keras.metrics.Precision(name='precision'),
                    tf.keras.metrics.Recall(name='recall'),
                    tf.keras.metrics.AUC(name='auc')]
        )
        
        return model
    
    def get_advanced_callbacks(self):
        """Get advanced callbacks for training"""
        callbacks = [
            # Early stopping
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model checkpoint
            tf.keras.callbacks.ModelCheckpoint(
                'oasis_best_model.keras',
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            ),
            
            # Learning rate reducer
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            
            # CSV logger
            tf.keras.callbacks.CSVLogger('oasis_training_log.csv'),
            
            # TensorBoard (optional)
            # tf.keras.callbacks.TensorBoard(log_dir='./logs'),
        ]
        
        return callbacks
    
    def train_model(self):
        """Main training function"""
        print("🚀 Starting OASIS Model Training")
        print("=" * 50)
        
        # Analyze dataset
        distribution, total_images = self.analyze_dataset()
        
        if total_images == 0:
            print("❌ No images found for training!")
            return None, None
        
        # Create data generators
        train_gen, val_gen = self.create_advanced_data_generators()
        
        # Compute class weights
        class_weights = self.compute_class_weights(train_gen)
        
        # Create model
        model = self.create_advanced_model()
        
        # Display model architecture
        print("\n📐 Model Architecture:")
        model.summary()
        
        # Train model
        print("\n🎯 Starting model training...")
        history = model.fit(
            train_gen,
            epochs=self.epochs,
            validation_data=val_gen,
            callbacks=self.get_advanced_callbacks(),
            class_weight=class_weights,
            verbose=1
        )
        
        # Save final model
        model.save('oasis_final_model.keras')
        print("💾 Final model saved as 'oasis_final_model.keras'")
        
        return history, model
    
    def evaluate_model(self, model, val_gen):
        """Comprehensive model evaluation"""
        print("\n📊 Evaluating model performance...")
        
        # Basic evaluation
        evaluation = model.evaluate(val_gen, verbose=0)
        
        metrics = ['Loss', 'Accuracy', 'Precision', 'Recall', 'AUC']
        for metric, value in zip(metrics, evaluation):
            print(f"✅ {metric}: {value:.4f}")
        
        # Predictions for detailed analysis
        val_gen.reset()
        predictions = model.predict(val_gen, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = val_gen.classes
        
        # Classification report
        from sklearn.metrics import classification_report, confusion_matrix
        import seaborn as sns
        
        class_names = list(val_gen.class_indices.keys())
        
        print("\n📈 Classification Report:")
        print(classification_report(true_classes, predicted_classes, 
                                  target_names=class_names))
        
        # Confusion matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return evaluation
    
    def plot_training_history(self, history):
        """Plot comprehensive training history"""
        print("\n📊 Plotting training history...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Train Accuracy')
        axes[0, 0].plot(history.history['val_accuracy'], label='Val Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].legend()
        
        # Loss
        axes[0, 1].plot(history.history['loss'], label='Train Loss')
        axes[0, 1].plot(history.history['val_loss'], label='Val Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].legend()
        
        # Precision
        axes[0, 2].plot(history.history['precision'], label='Train Precision')
        axes[0, 2].plot(history.history['val_precision'], label='Val Precision')
        axes[0, 2].set_title('Model Precision')
        axes[0, 2].set_ylabel('Precision')
        axes[0, 2].set_xlabel('Epoch')
        axes[0, 2].legend()
        
        # Recall
        axes[1, 0].plot(history.history['recall'], label='Train Recall')
        axes[1, 0].plot(history.history['val_recall'], label='Val Recall')
        axes[1, 0].set_title('Model Recall')
        axes[1, 0].set_ylabel('Recall')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].legend()
        
        # AUC
        axes[1, 1].plot(history.history['auc'], label='Train AUC')
        axes[1, 1].plot(history.history['val_auc'], label='Val AUC')
        axes[1, 1].set_title('Model AUC')
        axes[1, 1].set_ylabel('AUC')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].legend()
        
        # Learning rate (if available)
        if 'lr' in history.history:
            axes[1, 2].plot(history.history['lr'], label='Learning Rate')
            axes[1, 2].set_title('Learning Rate')
            axes[1, 2].set_ylabel('LR')
            axes[1, 2].set_xlabel('Epoch')
            axes[1, 2].legend()
        else:
            axes[1, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig('oasis_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_training_report(self, history, evaluation, distribution):
        """Save comprehensive training report"""
        report = {
            'dataset_info': {
                'total_images': sum(distribution.values()),
                'class_distribution': distribution,
                'training_time': len(history.history['accuracy'])
            },
            'final_metrics': {
                'loss': float(evaluation[0]),
                'accuracy': float(evaluation[1]),
                'precision': float(evaluation[2]),
                'recall': float(evaluation[3]),
                'auc': float(evaluation[4])
            },
            'best_epoch': {
                'val_accuracy': max(history.history['val_accuracy']),
                'val_loss': min(history.history['val_loss'])
            }
        }
        
        with open('training_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        print("💾 Training report saved as 'training_report.json'")

def main():
    """Main execution function"""
    trainer = OASISModelTrainer()
    
    # Train model
    history, model = trainer.train_model()
    
    if history is not None and model is not None:
        # Create data generator for evaluation
        _, val_gen = trainer.create_advanced_data_generators()
        
        # Evaluate model
        evaluation = trainer.evaluate_model(model, val_gen)
        
        # Plot history
        trainer.plot_training_history(history)
        
        # Save report
        distribution, _ = trainer.analyze_dataset()
        trainer.save_training_report(history, evaluation, distribution)
        
        print("\n🎉 OASIS MODEL TRAINING COMPLETED SUCCESSFULLY!")
        print("📁 Generated files:")
        print("   - oasis_best_model.keras (Best model)")
        print("   - oasis_final_model.keras (Final model)")
        print("   - oasis_training_history.png (Training plots)")
        print("   - confusion_matrix.png (Confusion matrix)")
        print("   - dataset_distribution.png (Data distribution)")
        print("   - training_report.json (Detailed report)")
        print("   - oasis_training_log.csv (Training log)")
    else:
        print("\n❌ Training failed!")

if __name__ == "__main__":
    main()