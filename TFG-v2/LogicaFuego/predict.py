"""
PREDICTOR CNN - CLASIFICACIÓN DE TERRENO
=========================================
Usa la CNN entrenada para clasificar terreno en imágenes nuevas

Uso:
    python predict.py imagen.jpg

Autor: TFG Drones
"""

import numpy as np
import tensorflow as tf
import cv2
from pathlib import Path
import json
import sys


class TerrainPredictor:
    """
    Predictor de terreno usando CNN entrenada
    """
    
    def __init__(self, model_path='terrain_classifier.h5'):
        """
        Cargar modelo entrenado
        
        Args:
            model_path: Ruta al modelo .h5
        """
        # Cargar modelo
        self.model = tf.keras.models.load_model(model_path)
        
        # Cargar metadatos
        metadata_path = model_path.replace('.h5', '_metadata.json')
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        self.input_size = metadata['input_size']
        self.class_names = metadata['class_names']
        self.num_classes = metadata['num_classes']
        
        print(f"🧠 Modelo cargado: {model_path}")
        print(f"   Input: {self.input_size}x{self.input_size}")
        print(f"   Clases: {self.num_classes}")
        print(f"   Accuracy: {metadata.get('accuracy', 0)*100:.1f}%")
    
    def predict_patch(self, patch: np.ndarray) -> tuple:
        """
        Predecir tipo de terreno en un parche
        
        Args:
            patch: Imagen BGR (OpenCV) del parche
            
        Returns:
            (clase_id, clase_nombre, confianza)
        """
        # Resize si es necesario
        if patch.shape[:2] != (self.input_size, self.input_size):
            patch = cv2.resize(patch, (self.input_size, self.input_size))
        
        # Convertir BGR a RGB
        patch_rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
        
        # Normalizar
        patch_norm = patch_rgb.astype(np.float32) / 255.0
        
        # Añadir dimensión de batch
        patch_batch = np.expand_dims(patch_norm, axis=0)
        
        # Predecir
        predictions = self.model.predict(patch_batch, verbose=0)[0]
        
        # Clase con mayor probabilidad
        clase_id = np.argmax(predictions)
        clase_nombre = self.class_names[clase_id]
        confianza = predictions[clase_id]
        
        return clase_id, clase_nombre, confianza
    
    def analyze_image(self, image_path: str, grid_size: int = 50) -> np.ndarray:
        """
        Analizar imagen completa y generar grid de clasificación
        
        Args:
            image_path: Ruta a la imagen
            grid_size: Tamaño del grid (50x50)
            
        Returns:
            Grid de tipos de terreno (grid_size x grid_size)
        """
        print(f"\n🔬 Analizando imagen: {image_path}")
        
        # Cargar imagen
        imagen = cv2.imread(image_path)
        if imagen is None:
            raise ValueError(f"No se pudo cargar imagen: {image_path}")
        
        height, width = imagen.shape[:2]
        print(f"   Tamaño: {width}x{height}")
        print(f"   Grid: {grid_size}x{grid_size}")
        
        # Crear grid de salida
        grid = np.zeros((grid_size, grid_size), dtype=np.int8)
        
        # Tamaño de cada celda
        cell_height = height / grid_size
        cell_width = width / grid_size
        
        print(f"   Tamaño celda: {cell_width:.1f}x{cell_height:.1f} píxeles")
        print(f"\n📊 Clasificando...")
        
        # Clasificar cada celda
        for i in range(grid_size):
            for j in range(grid_size):
                # Extraer parche
                y_start = int(i * cell_height)
                y_end = int((i + 1) * cell_height)
                x_start = int(j * cell_width)
                x_end = int((j + 1) * cell_width)
                
                parche = imagen[y_start:y_end, x_start:x_end]
                
                # Predecir
                clase_id, _, _ = self.predict_patch(parche)
                grid[i, j] = clase_id
            
            # Progreso
            if (i + 1) % 10 == 0:
                print(f"   Progreso: {((i+1)/grid_size)*100:.0f}%")
        
        print("   Progreso: 100%")
        print("\n✅ Clasificación completada!")
        
        # Estadísticas
        self._mostrar_estadisticas(grid)
        
        return grid
    
    def _mostrar_estadisticas(self, grid: np.ndarray):
        """
        Mostrar estadísticas del grid clasificado
        """
        total = grid.size
        
        print("\n📊 ESTADÍSTICAS DEL TERRENO:")
        print("="*60)
        
        for clase_id, clase_nombre in enumerate(self.class_names):
            count = np.sum(grid == clase_id)
            if count > 0:
                porcentaje = (count / total) * 100
                print(f"  {clase_nombre:15} : {count:4} celdas ({porcentaje:5.1f}%)")
        
        print("="*60)
    
    def visualizar_grid(self, grid: np.ndarray, save_path='grid_clasificado.png'):
        """
        Visualizar grid clasificado con colores
        """
        import matplotlib.pyplot as plt
        
        # Colores para cada clase
        colores = [
            [0, 0.4, 0.8],      # Agua: azul
            [0.1, 0.5, 0.1],    # Bosque denso: verde oscuro
            [0.3, 0.7, 0.3],    # Bosque claro: verde medio
            [0.6, 0.9, 0.4],    # Cortafuegos: verde claro
            [0.4, 0.4, 0.4],    # Carretera: gris
            [0.6, 0.4, 0.2],    # Tierra: marrón
            [0.7, 0.7, 0.7],    # Urbano: gris claro
            [0.5, 0.8, 0.3]     # Matorral: verde amarillento
        ]
        
        # Crear imagen RGB del grid
        grid_rgb = np.zeros((grid.shape[0], grid.shape[1], 3))
        
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                grid_rgb[i, j] = colores[grid[i, j]]
        
        # Plotear
        plt.figure(figsize=(10, 10))
        plt.imshow(grid_rgb, interpolation='nearest')
        plt.title('Clasificación de Terreno')
        plt.axis('off')
        
        # Leyenda
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=colores[i], label=self.class_names[i])
            for i in range(len(self.class_names))
        ]
        plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 Visualización guardada: {save_path}")
        plt.close()


# ===== MAIN =====
if __name__ == "__main__":
    print("\n🔬 PREDICTOR CNN - TFG DRONES\n")
    
    # Verificar argumentos
    if len(sys.argv) < 2:
        print("Uso: python predict.py <imagen.jpg>")
        print("\nEjemplo:")
        print("  python predict.py mapa_galicia.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not Path(image_path).exists():
        print(f"❌ Error: No se encuentra la imagen: {image_path}")
        sys.exit(1)
    
    # Crear predictor
    predictor = TerrainPredictor('terrain_classifier.h5')
    
    # Analizar imagen
    grid = predictor.analyze_image(image_path, grid_size=50)
    
    # Visualizar
    predictor.visualizar_grid(grid, 'grid_clasificado.png')
    
    # Guardar grid
    np.save('grid_terreno.npy', grid)
    print(f"💾 Grid guardado: grid_terreno.npy")
    
    print("\n✅ ¡Análisis completado!")
