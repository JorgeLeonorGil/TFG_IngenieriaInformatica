"""
GENERADOR DE DATASET SINTÉTICO
===============================
Genera imágenes de entrenamiento para clasificar tipos de terreno

Tipos de terreno:
0. Agua (azul)
1. Bosque Denso (verde oscuro)
2. Bosque Claro (verde medio)
3. Cortafuegos (verde claro/amarillento)
4. Carretera (gris)
5. Tierra (marrón)
6. Urbano (gris claro/colores variados)
7. Matorral (verde claro)

Autor: TFG Drones
"""

import numpy as np
import cv2
import os
from pathlib import Path


class DatasetGenerator:
    """
    Generador de dataset sintético para clasificación de terreno
    """
    
    # Tipos de terreno
    TIPOS = {
        0: 'agua',
        1: 'bosque_denso',
        2: 'bosque_claro',
        3: 'cortafuegos',
        4: 'carretera',
        5: 'tierra',
        6: 'urbano',
        7: 'matorral'
    }
    
    # Colores base RGB para cada tipo (con variación)
    COLORES_BASE = {
        0: [(0, 100, 200), (20, 150, 255)],      # Agua: azul
        1: [(20, 80, 20), (40, 120, 40)],        # Bosque denso: verde oscuro
        2: [(50, 120, 50), (80, 160, 80)],       # Bosque claro: verde medio
        3: [(120, 180, 80), (150, 220, 110)],    # Cortafuegos: verde amarillento
        4: [(80, 80, 80), (120, 120, 120)],      # Carretera: gris oscuro
        5: [(100, 70, 40), (150, 110, 70)],      # Tierra: marrón
        6: [(150, 150, 150), (200, 200, 200)],   # Urbano: gris claro
        7: [(100, 150, 70), (130, 190, 100)]     # Matorral: verde claro
    }
    
    def __init__(self, output_dir='dataset', patch_size=16):
        """
        Inicializar generador
        
        Args:
            output_dir: Directorio de salida
            patch_size: Tamaño del parche (16x16 por defecto)
        """
        self.output_dir = Path(output_dir)
        self.patch_size = patch_size
        
        # Crear directorios
        self.output_dir.mkdir(exist_ok=True)
        for tipo in self.TIPOS.values():
            (self.output_dir / tipo).mkdir(exist_ok=True)
        
        print(f"🎨 Generador de dataset inicializado")
        print(f"   Tamaño parche: {patch_size}x{patch_size}")
        print(f"   Output: {output_dir}")
    
    def generar_parche(self, tipo: int, add_noise: bool = True, 
                       add_texture: bool = True) -> np.ndarray:
        """
        Generar un parche sintético de un tipo de terreno
        
        Args:
            tipo: Tipo de terreno (0-7)
            add_noise: Añadir ruido
            add_texture: Añadir textura
            
        Returns:
            Imagen RGB del parche
        """
        # Color base aleatorio dentro del rango
        color_min, color_max = self.COLORES_BASE[tipo]
        
        # Crear parche base
        parche = np.zeros((self.patch_size, self.patch_size, 3), dtype=np.uint8)
        
        # Llenar con color base + variación
        for i in range(self.patch_size):
            for j in range(self.patch_size):
                r = np.random.randint(color_min[0], color_max[0] + 1)
                g = np.random.randint(color_min[1], color_max[1] + 1)
                b = np.random.randint(color_min[2], color_max[2] + 1)
                parche[i, j] = [b, g, r]  # OpenCV usa BGR
        
        # Añadir textura (patrones)
        if add_texture:
            parche = self._add_texture(parche, tipo)
        
        # Añadir ruido
        if add_noise:
            noise = np.random.randint(-15, 15, parche.shape, dtype=np.int16)
            parche = np.clip(parche.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return parche
    
    def _add_texture(self, parche: np.ndarray, tipo: int) -> np.ndarray:
        """
        Añadir textura específica según tipo de terreno
        """
        h, w = parche.shape[:2]
        
        if tipo == 1 or tipo == 2:  # Bosques
            # Patrón de "follaje" (manchas oscuras)
            for _ in range(np.random.randint(3, 8)):
                x = np.random.randint(0, w)
                y = np.random.randint(0, h)
                radio = np.random.randint(1, 3)
                cv2.circle(parche, (x, y), radio, (0, 0, 0), -1)
        
        elif tipo == 4:  # Carretera
            # Líneas horizontales (marcas viales)
            if np.random.random() > 0.5:
                y = h // 2
                cv2.line(parche, (0, y), (w, y), (200, 200, 200), 1)
        
        elif tipo == 6:  # Urbano
            # Patrones rectangulares (edificios)
            for _ in range(np.random.randint(1, 3)):
                x1 = np.random.randint(0, w - 4)
                y1 = np.random.randint(0, h - 4)
                x2 = x1 + np.random.randint(2, 5)
                y2 = y1 + np.random.randint(2, 5)
                color = tuple(np.random.randint(100, 250, 3).tolist())
                cv2.rectangle(parche, (x1, y1), (x2, y2), color, -1)
        
        return parche
    
    def generar_dataset(self, samples_per_class: int = 200):
        """
        Generar dataset completo
        
        Args:
            samples_per_class: Número de muestras por clase
        """
        print(f"\n🎨 Generando dataset...")
        print(f"   {samples_per_class} muestras × {len(self.TIPOS)} clases = {samples_per_class * len(self.TIPOS)} total\n")
        
        total = 0
        
        for tipo_id, tipo_nombre in self.TIPOS.items():
            print(f"📸 Generando {tipo_nombre}...")
            
            for i in range(samples_per_class):
                # Generar parche
                parche = self.generar_parche(tipo_id)
                
                # Guardar
                filename = self.output_dir / tipo_nombre / f"{tipo_nombre}_{i:04d}.png"
                cv2.imwrite(str(filename), parche)
                
                total += 1
            
            print(f"   ✅ {samples_per_class} muestras de {tipo_nombre}")
        
        print(f"\n✅ Dataset generado: {total} imágenes")
        print(f"   Ubicación: {self.output_dir}")
        
        # Mostrar estadísticas
        self._mostrar_estadisticas()
    
    def _mostrar_estadisticas(self):
        """
        Mostrar estadísticas del dataset
        """
        print("\n📊 ESTADÍSTICAS:")
        print("="*60)
        
        total = 0
        for tipo_nombre in self.TIPOS.values():
            carpeta = self.output_dir / tipo_nombre
            num_files = len(list(carpeta.glob('*.png')))
            total += num_files
            print(f"  {tipo_nombre:15} : {num_files:4} imágenes")
        
        print("="*60)
        print(f"  TOTAL          : {total:4} imágenes")
        print(f"  Tamaño parche  : {self.patch_size}x{self.patch_size}")
        print("="*60)
    
    def visualizar_muestras(self, num_samples: int = 3):
        """
        Visualizar muestras de cada clase
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(len(self.TIPOS), num_samples, 
                                 figsize=(num_samples * 2, len(self.TIPOS) * 2))
        
        for tipo_id, tipo_nombre in self.TIPOS.items():
            for i in range(num_samples):
                parche = self.generar_parche(tipo_id)
                
                # Convertir BGR a RGB para matplotlib
                parche_rgb = cv2.cvtColor(parche, cv2.COLOR_BGR2RGB)
                
                ax = axes[tipo_id, i]
                ax.imshow(parche_rgb)
                ax.axis('off')
                
                if i == 0:
                    ax.set_ylabel(tipo_nombre, rotation=0, ha='right', va='center')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'muestras.png', dpi=150, bbox_inches='tight')
        print(f"📊 Visualización guardada: {self.output_dir / 'muestras.png'}")
        plt.close()


# ===== MAIN =====
if __name__ == "__main__":
    print("\n🧪 GENERADOR DE DATASET - TFG DRONES\n")
    
    # Crear generador
    generator = DatasetGenerator(
        output_dir='dataset',
        patch_size=16
    )
    
    # Generar dataset
    generator.generar_dataset(samples_per_class=250)
    
    # Visualizar muestras
    try:
        generator.visualizar_muestras(num_samples=5)
    except:
        print("⚠️  Matplotlib no disponible, saltando visualización")
    
    print("\n✅ ¡Listo! Dataset generado correctamente")
    print("   Ahora ejecuta: python train_model.py")
