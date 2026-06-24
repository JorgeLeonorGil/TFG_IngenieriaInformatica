"""
ANÁLISIS DE TERRENO - Clasificador Automático
==============================================
Analiza imágenes satelitales del IGN y clasifica tipos de terreno
para simulación realista de fuego

Detecta:
- Bosque denso (verde oscuro)
- Bosque claro / cortafuegos (verde claro)
- Carreteras (gris/negro)
- Tierra/suelo (marrón)
- Urbano (colores específicos)
- Agua (azul)

Autor: TFG Drones
"""

import numpy as np
from PIL import Image
from io import BytesIO
from urllib.request import urlopen, Request
import math
from typing import Tuple, Dict
import colorsys


class AnalizadorTerreno:
    """
    Analizador de terreno basado en imagen satelital
    
    Clasifica píxeles por color RGB en tipos de terreno
    """
    
    # Tipos de terreno
    AGUA = 0
    BOSQUE_DENSO = 1
    BOSQUE_CLARO = 2
    CORTAFUEGOS = 3
    CARRETERA = 4
    TIERRA = 5
    URBANO = 6
    MATORRAL = 7
    
    # Velocidades de propagación
    VELOCIDADES = {
        AGUA: 0.0,
        BOSQUE_DENSO: 0.9,
        BOSQUE_CLARO: 0.6,
        CORTAFUEGOS: 0.1,
        CARRETERA: 0.0,
        TIERRA: 0.3,
        URBANO: 0.0,
        MATORRAL: 0.7
    }
    
    # Nombres
    NOMBRES = {
        AGUA: 'Agua',
        BOSQUE_DENSO: 'Bosque Denso',
        BOSQUE_CLARO: 'Bosque Claro',
        CORTAFUEGOS: 'Cortafuegos',
        CARRETERA: 'Carretera',
        TIERRA: 'Tierra',
        URBANO: 'Urbano',
        MATORRAL: 'Matorral'
    }
    
    def __init__(self):
        print("🔬 Analizador de terreno inicializado")
    
    def clasificar_pixel(self, r: int, g: int, b: int) -> int:
        """
        Clasificar un pixel RGB en tipo de terreno
        
        Args:
            r, g, b: Valores RGB (0-255)
            
        Returns:
            Tipo de terreno (0-7)
        """
        # Normalizar
        r_norm = r / 255.0
        g_norm = g / 255.0
        b_norm = b / 255.0
        
        # Convertir a HSV para mejor análisis
        h, s, v = colorsys.rgb_to_hsv(r_norm, g_norm, b_norm)
        
        # AGUA (azul)
        if 0.5 < h < 0.7 and s > 0.3 and v > 0.2:
            return self.AGUA
        
        # CARRETERA (gris oscuro, baja saturación)
        if s < 0.15 and 0.2 < v < 0.5:
            return self.CARRETERA
        
        # URBANO (gris claro, baja saturación, alto brillo)
        if s < 0.2 and v > 0.5:
            return self.URBANO
        
        # TIERRA (marrón - tonos naranjas/amarillos oscuros)
        if 0.05 < h < 0.15 and s > 0.2 and 0.3 < v < 0.6:
            return self.TIERRA
        
        # VERDES (vegetación)
        if 0.2 < h < 0.5 and s > 0.15:
            # CORTAFUEGOS (verde amarillento claro)
            if 0.2 < h < 0.35 and v > 0.6:
                return self.CORTAFUEGOS
            
            # BOSQUE DENSO (verde oscuro)
            elif v < 0.4:
                return self.BOSQUE_DENSO
            
            # BOSQUE CLARO (verde medio)
            elif 0.4 < v < 0.6:
                return self.BOSQUE_CLARO
            
            # MATORRAL (verde claro tirando a amarillo)
            else:
                return self.MATORRAL
        
        # Por defecto: TIERRA
        return self.TIERRA
    
    def analizar_imagen(self, imagen: np.ndarray, grid_size: int = 50) -> np.ndarray:
        """
        Analizar imagen completa y generar grid de terreno
        
        Args:
            imagen: Array NumPy RGB de la imagen (height, width, 3)
            grid_size: Tamaño del grid de salida (NxN)
            
        Returns:
            Grid de tipos de terreno (grid_size x grid_size)
        """
        height, width = imagen.shape[:2]
        
        # Crear grid de salida
        grid = np.zeros((grid_size, grid_size), dtype=np.int8)
        
        # Tamaño de cada celda en píxeles
        cell_height = height / grid_size
        cell_width = width / grid_size
        
        print(f"🔬 Analizando imagen {width}x{height} → grid {grid_size}x{grid_size}")
        print(f"   Celda: {cell_width:.1f}x{cell_height:.1f} píxeles")
        
        # Analizar cada celda del grid
        for i in range(grid_size):
            for j in range(grid_size):
                # Bounds de la celda en píxeles
                y_start = int(i * cell_height)
                y_end = int((i + 1) * cell_height)
                x_start = int(j * cell_width)
                x_end = int((j + 1) * cell_width)
                
                # Extraer región
                region = imagen[y_start:y_end, x_start:x_end]
                
                # Clasificar por votación (píxel más común)
                tipo = self._clasificar_region(region)
                grid[i, j] = tipo
        
        # Estadísticas
        self._mostrar_estadisticas(grid)
        
        return grid
    
    def _clasificar_region(self, region: np.ndarray) -> int:
        """
        Clasificar región por votación de píxeles
        """
        votos = np.zeros(8, dtype=np.int32)
        
        # Submuestreo para velocidad (cada 4 píxeles)
        for i in range(0, region.shape[0], 4):
            for j in range(0, region.shape[1], 4):
                if i < region.shape[0] and j < region.shape[1]:
                    r, g, b = region[i, j]
                    tipo = self.clasificar_pixel(r, g, b)
                    votos[tipo] += 1
        
        # Tipo con más votos
        return int(np.argmax(votos))
    
    def _mostrar_estadisticas(self, grid: np.ndarray):
        """
        Mostrar estadísticas del terreno clasificado
        """
        total = grid.size
        
        print("\n📊 ESTADÍSTICAS DE TERRENO:")
        print("="*50)
        
        for tipo in range(8):
            count = np.sum(grid == tipo)
            if count > 0:
                porcentaje = (count / total) * 100
                nombre = self.NOMBRES[tipo]
                velocidad = self.VELOCIDADES[tipo]
                print(f"  {nombre:15} : {count:4} celdas ({porcentaje:5.1f}%) - vel: {velocidad}")
        
        print("="*50 + "\n")
    
    def descargar_tiles_zona(self, bounds: Dict, zoom: int = 14) -> np.ndarray:
        """
        Descargar tiles del IGN para una zona y crear mosaico
        
        Args:
            bounds: {north, south, east, west}
            zoom: Nivel de zoom (14 = detalle medio, más rápido)
            
        Returns:
            Imagen NumPy RGB del mosaico
        """
        print(f"📥 Descargando tiles de OpenStreetMap (zoom {zoom})...")
        
        # Convertir bounds a tiles
        center_lat = (bounds['north'] + bounds['south']) / 2
        center_lon = (bounds['east'] + bounds['west']) / 2
        
        # Calcular tile central
        center_x, center_y = self._lat_lon_to_tile(center_lat, center_lon, zoom)
        
        # Descargar solo 2x2 tiles (más rápido)
        tiles_x = 2
        tiles_y = 2
        tile_size = 256
        
        # Crear mosaico
        mosaic = np.zeros((tile_size * tiles_y, tile_size * tiles_x, 3), dtype=np.uint8)
        
        for i in range(tiles_y):
            for j in range(tiles_x):
                tile_x = center_x - tiles_x // 2 + j
                tile_y = center_y - tiles_y // 2 + i
                
                tile_img = self._descargar_tile(tile_x, tile_y, zoom)
                
                # Colocar en mosaico
                y_start = i * tile_size
                y_end = (i + 1) * tile_size
                x_start = j * tile_size
                x_end = (j + 1) * tile_size
                
                mosaic[y_start:y_end, x_start:x_end] = tile_img
        
        print(f"✅ Mosaico creado: {mosaic.shape[1]}x{mosaic.shape[0]} píxeles")
        
        return mosaic
    
    def _lat_lon_to_tile(self, lat: float, lon: float, zoom: int) -> Tuple[int, int]:
        """Convertir GPS a tile"""
        n = 2.0 ** zoom
        x = int((lon + 180.0) / 360.0 * n)
        lat_rad = math.radians(lat)
        y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
        return x, y
    
    def _descargar_tile(self, x: int, y: int, zoom: int) -> np.ndarray:
        """Descargar tile individual de OpenStreetMap (más fiable)"""
        # Usar OpenStreetMap en vez de IGN (más estable)
        # Formato: https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png
        servers = ['a', 'b', 'c']
        server = servers[x % 3]  # Rotar entre servidores
        url = f"https://{server}.tile.openstreetmap.org/{zoom}/{x}/{y}.png"
        
        try:
            req = Request(url, headers={
                'User-Agent': 'Mozilla/5.0 (TFG Drones Fire Simulation)'
            })
            with urlopen(req, timeout=30) as response:
                img_data = response.read()
                img = Image.open(BytesIO(img_data))
                
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                return np.array(img)
        except Exception as e:
            print(f"⚠️  Error descargando tile ({x},{y}): {e}")
            # Tile gris si falla
            return np.ones((256, 256, 3), dtype=np.uint8) * 128


# ===== TEST =====
if __name__ == "__main__":
    print("\n🧪 TEST - Analizador de Terreno\n")
    
    analizador = AnalizadorTerreno()
    
    # Test de clasificación de píxeles
    print("🎨 Test de clasificación de colores:")
    print("="*50)
    
    colores_test = [
        ((34, 139, 34), "Verde bosque"),
        ((144, 238, 144), "Verde claro"),
        ((128, 128, 128), "Gris carretera"),
        ((139, 90, 43), "Marrón tierra"),
        ((0, 0, 255), "Azul agua"),
    ]
    
    for (r, g, b), nombre in colores_test:
        tipo = analizador.clasificar_pixel(r, g, b)
        tipo_nombre = analizador.NOMBRES[tipo]
        print(f"  RGB({r:3},{g:3},{b:3}) {nombre:20} → {tipo_nombre}")
    
    print("\n✅ Test completado!")
