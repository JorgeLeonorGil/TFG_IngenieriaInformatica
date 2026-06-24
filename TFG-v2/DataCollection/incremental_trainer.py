"""
INCREMENTAL TRAINER - RE-ENTRENAMIENTO AUTOMÁTICO
==================================================
Sistema de fine-tuning incremental que mejora el modelo
con cada batch de imágenes etiquetadas

Características:
- Carga modelo base
- Fine-tuning con nuevas muestras
- Versionado de modelos (v1, v2, v3...)
- Comparación de accuracy
- Dataset acumulativo

Autor: TFG Drones
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import json
from pathlib import Path
from datetime import datetime
import shutil


class IncrementalTrainer:
    """
    Entrenador incremental para CNN de terreno
    """
    
    def __init__(self, 
                 base_model_path='../LogicaFuego/terrain_classifier.h5',
                 labeled_dir='dataset_real/etiquetado',
                 models_dir='models_incremental'):
        """
        Inicializar entrenador
        
        Args:
            base_model_path: Modelo base inicial
            labeled_dir: Directorio con imágenes etiquetadas
            models_dir: Directorio para guardar versiones
        """
        self.base_model_path = Path(base_model_path)
        self.labeled_dir = Path(labeled_dir)
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        
        # Cargar modelo base
        if self.base_model_path.exists():
            print(f"📂 Cargando modelo base: {self.base_model_path}")
            self.model = tf.keras.models.load_model(str(self.base_model_path))
        else:
            raise FileNotFoundError(f"Modelo base no encontrado: {base_model_path}")
        
        # Historial de versiones
        self.version_history = self._load_version_history()
        
        print("🧠 Incremental Trainer inicializado")
        print(f"   Modelo base: {self.base_model_path.name}")
        print(f"   Versión actual: v{len(self.version_history)}")
    
    def _load_version_history(self):
        """
        Cargar historial de versiones
        """
        history_file = self.models_dir / 'version_history.json'
        
        if history_file.exists():
            with open(history_file, 'r') as f:
                return json.load(f)
        else:
            return []
    
    def _save_version_history(self):
        """
        Guardar historial de versiones
        """
        history_file = self.models_dir / 'version_history.json'
        
        with open(history_file, 'w') as f:
            json.dump(self.version_history, f, indent=2)
    
    def count_labeled_images(self):
        """
        Contar imágenes etiquetadas
        
        Returns:
            Número de imágenes con etiquetas
        """
        # Contar archivos _classes.npy
        class_files = list(self.labeled_dir.glob('*_classes.npy'))
        return len(class_files)
    
    def prepare_training_data(self, patch_size=16):
        """
        Preparar datos de entrenamiento desde imágenes etiquetadas
        
        Args:
            patch_size: Tamaño de parches (16x16)
            
        Returns:
            (X_train, y_train, X_val, y_val)
        """
        print("\n📊 Preparando datos de entrenamiento...")
        
        X_patches = []
        y_labels = []
        
        # Procesar cada imagen etiquetada
        class_files = sorted(list(self.labeled_dir.glob('*_classes.npy')))
        
        print(f"   Procesando {len(class_files)} imágenes etiquetadas...")
        
        for class_file in class_files:
            # Cargar máscara de clases
            class_mask = np.load(class_file)
            
            # Cargar imagen original
            img_file = class_file.parent / (class_file.stem.replace('_classes', '') + '.png')
            
            if not img_file.exists():
                continue
            
            from PIL import Image
            img = Image.open(img_file).convert('RGB')
            img_np = np.array(img)
            
            # Extraer parches
            patches, labels = self._extract_patches(img_np, class_mask, patch_size)
            
            X_patches.extend(patches)
            y_labels.extend(labels)
        
        print(f"   Total parches extraídos: {len(X_patches)}")
        
        # Convertir a arrays
        X = np.array(X_patches, dtype=np.float32) / 255.0
        y = np.array(y_labels, dtype=np.int32)
        
        # One-hot encoding
        y_onehot = tf.keras.utils.to_categorical(y, num_classes=8)
        
        # Split train/val (80/20)
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y_onehot, test_size=0.2, random_state=42
        )
        
        print(f"   Train: {len(X_train)} samples")
        print(f"   Val: {len(X_val)} samples")
        
        return X_train, y_train, X_val, y_val
    
    def _extract_patches(self, img, class_mask, patch_size):
        """
        Extraer parches de imagen y sus etiquetas
        """
        patches = []
        labels = []
        
        h, w = img.shape[:2]
        
        # Extraer parches cada N píxeles (con overlap)
        stride = patch_size // 2
        
        for y in range(0, h - patch_size, stride):
            for x in range(0, w - patch_size, stride):
                # Extraer parche de imagen
                patch = img[y:y+patch_size, x:x+patch_size]
                
                # Extraer parche de máscara
                mask_patch = class_mask[y:y+patch_size, x:x+patch_size]
                
                # Etiqueta = clase más común en el parche
                # (Ignorar clase 0 = sin etiquetar)
                mask_flat = mask_patch.flatten()
                mask_nonzero = mask_flat[mask_flat > 0]
                
                if len(mask_nonzero) > patch_size * patch_size * 0.3:  # 30% etiquetado mínimo
                    label = np.bincount(mask_nonzero).argmax()
                    
                    patches.append(patch)
                    labels.append(label)
        
        return patches, labels
    
    def train_incremental(self, epochs=10, patience=3):
        """
        Entrenar modelo incrementalmente
        
        Args:
            epochs: Épocas máximas
            patience: Paciencia para early stopping
        """
        print("\n🏋️ Iniciando entrenamiento incremental...")
        
        # Preparar datos
        X_train, y_train, X_val, y_val = self.prepare_training_data()
        
        if len(X_train) == 0:
            print("❌ No hay datos de entrenamiento")
            return None
        
        # Configurar entrenamiento
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),  # Learning rate bajo
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks
        version = len(self.version_history) + 1
        model_path = self.models_dir / f'terrain_classifier_v{version}.h5'
        
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                str(model_path),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Entrenar
        print(f"\n📚 Entrenando versión {version}...")
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluar
        val_loss, val_acc = self.model.evaluate(X_val, y_val, verbose=0)
        
        print(f"\n🎯 RESULTADOS v{version}:")
        print("="*60)
        print(f"  Validation Accuracy: {val_acc*100:.2f}%")
        print(f"  Validation Loss: {val_loss:.4f}")
        print("="*60)
        
        # Guardar en historial
        version_info = {
            'version': version,
            'timestamp': datetime.now().isoformat(),
            'num_images': self.count_labeled_images(),
            'num_samples': len(X_train) + len(X_val),
            'val_accuracy': float(val_acc),
            'val_loss': float(val_loss),
            'model_path': str(model_path)
        }
        
        self.version_history.append(version_info)
        self._save_version_history()
        
        # Copiar como modelo activo
        active_model = self.models_dir / 'terrain_classifier_active.h5'
        shutil.copy(model_path, active_model)
        
        print(f"\n💾 Modelo guardado:")
        print(f"   Versión: {model_path}")
        print(f"   Activo: {active_model}")
        
        return version_info
    
    def get_latest_model(self):
        """
        Obtener ruta del modelo más reciente
        """
        active_model = self.models_dir / 'terrain_classifier_active.h5'
        
        if active_model.exists():
            return active_model
        else:
            return self.base_model_path
    
    def compare_versions(self):
        """
        Comparar todas las versiones entrenadas
        """
        if not self.version_history:
            print("No hay versiones para comparar")
            return
        
        print("\n📊 COMPARACIÓN DE VERSIONES:")
        print("="*80)
        print(f"{'Ver':>4} | {'Imágenes':>9} | {'Muestras':>9} | {'Accuracy':>9} | {'Fecha':>16}")
        print("-"*80)
        
        for v in self.version_history:
            print(f"v{v['version']:>3} | {v['num_images']:>9} | "
                  f"{v['num_samples']:>9} | {v['val_accuracy']*100:>8.2f}% | "
                  f"{v['timestamp'][:16]}")
        
        print("="*80)
        
        # Mejora
        if len(self.version_history) > 1:
            first_acc = self.version_history[0]['val_accuracy']
            last_acc = self.version_history[-1]['val_accuracy']
            improvement = (last_acc - first_acc) * 100
            
            print(f"\n📈 Mejora total: {improvement:+.2f}%")


# ===== MAIN =====
if __name__ == "__main__":
    print("\n🧠 INCREMENTAL TRAINER - TFG DRONES\n")
    
    try:
        trainer = IncrementalTrainer(
            base_model_path='../LogicaFuego/terrain_classifier.h5',
            labeled_dir='dataset_real/etiquetado'
        )
        
        # Contar imágenes etiquetadas
        num_labeled = trainer.count_labeled_images()
        print(f"\n📊 Imágenes etiquetadas: {num_labeled}")
        
        if num_labeled < 5:
            print("⚠️  Necesitas al menos 5 imágenes etiquetadas para entrenar")
            print("   Usa label_tool_gui.py primero")
        else:
            # Entrenar
            result = trainer.train_incremental(epochs=20, patience=5)
            
            if result:
                print("\n✅ Entrenamiento completado!")
                
                # Comparar versiones
                trainer.compare_versions()
                
                print("\n📚 Siguiente paso:")
                print("   El modelo mejorado se usará automáticamente")
                print("   en las próximas 10 imágenes del label_tool_gui.py")
    
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
