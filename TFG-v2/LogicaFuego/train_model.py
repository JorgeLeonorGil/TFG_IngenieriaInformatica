"""
ENTRENAMIENTO CNN - CLASIFICADOR DE TERRENO
============================================
Entrena una red neuronal convolucional ligera para clasificar
tipos de terreno en imágenes satelitales

Arquitectura:
- Input: 16x16x3 RGB
- Conv2D + MaxPool (×2)
- Dense layers
- Output: 8 clases (softmax)

Autor: TFG Drones
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt
from pathlib import Path
import json


class TerrainClassifierTrainer:
    """
    Entrenador de CNN para clasificación de terreno
    """
    
    def __init__(self, dataset_dir='dataset', input_size=16, num_classes=8):
        """
        Inicializar entrenador
        
        Args:
            dataset_dir: Directorio del dataset
            input_size: Tamaño de entrada (16x16)
            num_classes: Número de clases (8 tipos de terreno)
        """
        self.dataset_dir = Path(dataset_dir)
        self.input_size = input_size
        self.num_classes = num_classes
        
        self.model = None
        self.history = None
        
        # Nombres de clases
        self.class_names = [
            'agua', 'bosque_denso', 'bosque_claro', 'cortafuegos',
            'carretera', 'tierra', 'urbano', 'matorral'
        ]
        
        print("🧠 Entrenador de CNN inicializado")
        print(f"   Input: {input_size}x{input_size}x3")
        print(f"   Clases: {num_classes}")
    
    def create_model(self):
        """
        Crear arquitectura de la CNN
        
        Arquitectura ligera optimizada para velocidad
        """
        model = models.Sequential([
            # Input layer
            layers.Input(shape=(self.input_size, self.input_size, 3)),
            
            # Bloque 1: Conv + Pool
            layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Bloque 2: Conv + Pool
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            
            # Bloque 3: Conv
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            
            # Flatten
            layers.Flatten(),
            
            # Dense layers
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compilar
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        
        print("\n📐 ARQUITECTURA DEL MODELO:")
        print("="*60)
        model.summary()
        print("="*60)
        
        # Contar parámetros
        total_params = model.count_params()
        print(f"\n💾 Total parámetros: {total_params:,}")
        print(f"   Tamaño estimado: ~{total_params * 4 / 1024:.1f} KB")
        
        return model
    
    def prepare_data(self, validation_split=0.2, batch_size=32):
        """
        Preparar data generators
        
        Args:
            validation_split: % para validación
            batch_size: Tamaño del batch
        """
        print(f"\n📊 Preparando datos...")
        print(f"   Train/Val split: {int((1-validation_split)*100)}/{int(validation_split*100)}%")
        print(f"   Batch size: {batch_size}")
        
        # Data augmentation (para train)
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=validation_split,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            horizontal_flip=True,
            vertical_flip=True,
            fill_mode='nearest'
        )
        
        # Solo rescale para validación
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=validation_split
        )
        
        # Train generator
        self.train_generator = train_datagen.flow_from_directory(
            self.dataset_dir,
            target_size=(self.input_size, self.input_size),
            batch_size=batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        # Validation generator
        self.val_generator = val_datagen.flow_from_directory(
            self.dataset_dir,
            target_size=(self.input_size, self.input_size),
            batch_size=batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        print(f"\n✅ Datos preparados:")
        print(f"   Train samples: {self.train_generator.samples}")
        print(f"   Val samples: {self.val_generator.samples}")
        print(f"   Classes: {list(self.train_generator.class_indices.keys())}")
    
    def train(self, epochs=30, patience=5):
        """
        Entrenar el modelo
        
        Args:
            epochs: Número de épocas
            patience: Paciencia para early stopping
        """
        print(f"\n🏋️ Entrenando modelo...")
        print(f"   Épocas: {epochs}")
        print(f"   Early stopping patience: {patience}")
        
        # Callbacks
        callbacks = [
            # Early stopping
            EarlyStopping(
                monitor='val_accuracy',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model checkpoint
            ModelCheckpoint(
                'terrain_classifier_best.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Entrenar
        self.history = self.model.fit(
            self.train_generator,
            validation_data=self.val_generator,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\n✅ Entrenamiento completado!")
        
        # Evaluar
        self._evaluate()
    
    def _evaluate(self):
        """
        Evaluar modelo en validación
        """
        print("\n📊 Evaluando modelo...")
        
        # Evaluar
        val_loss, val_acc = self.model.evaluate(self.val_generator, verbose=0)
        
        print(f"\n🎯 RESULTADOS FINALES:")
        print("="*60)
        print(f"  Validation Loss    : {val_loss:.4f}")
        print(f"  Validation Accuracy: {val_acc*100:.2f}%")
        print("="*60)
    
    def plot_history(self, save_path='training_history.png'):
        """
        Plotear curvas de entrenamiento
        """
        if not self.history:
            print("⚠️  No hay historial de entrenamiento")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Accuracy
        ax1.plot(self.history.history['accuracy'], label='Train')
        ax1.plot(self.history.history['val_accuracy'], label='Validation')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Loss
        ax2.plot(self.history.history['loss'], label='Train')
        ax2.plot(self.history.history['val_loss'], label='Validation')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Gráficas guardadas: {save_path}")
        plt.close()
    
    def save_model(self, path='terrain_classifier.h5'):
        """
        Guardar modelo entrenado
        """
        self.model.save(path)
        print(f"💾 Modelo guardado: {path}")
        
        # Guardar también metadatos
        metadata = {
            'input_size': self.input_size,
            'num_classes': self.num_classes,
            'class_names': self.class_names,
            'accuracy': float(self.history.history['val_accuracy'][-1]) if self.history else 0
        }
        
        with open(path.replace('.h5', '_metadata.json'), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"📋 Metadatos guardados: {path.replace('.h5', '_metadata.json')}")


# ===== MAIN =====
if __name__ == "__main__":
    print("\n🧠 ENTRENAMIENTO CNN - TFG DRONES\n")
    
    # Crear trainer
    trainer = TerrainClassifierTrainer(
        dataset_dir='dataset',
        input_size=16,
        num_classes=8
    )
    
    # Crear modelo
    trainer.create_model()
    
    # Preparar datos
    trainer.prepare_data(validation_split=0.2, batch_size=32)
    
    # Entrenar
    trainer.train(epochs=30, patience=7)
    
    # Plotear resultados
    trainer.plot_history()
    
    # Guardar modelo
    trainer.save_model('terrain_classifier.h5')
    
    print("\n✅ ¡ENTRENAMIENTO COMPLETADO!")
    print("\n📚 Próximo paso:")
    print("   python predict.py [imagen.jpg]")
