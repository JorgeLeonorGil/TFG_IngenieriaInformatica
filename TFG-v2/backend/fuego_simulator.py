"""
SIMULADOR DE FUEGO - Motor de Propagación
==========================================
Sistema de simulación realista de incendios forestales

Características:
- Grid dinámico según zona seleccionada
- Propagación con viento y terreno REALISTA
- Análisis de imagen satelital para terreno
- Mecánicas especiales (cortafuegos, salto de chispas)
- Intensidad variable
- Actualización en tiempo real

Autor: TFG Drones
"""

import numpy as np
import math
import time
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import json
from analisis_terreno import AnalizadorTerreno
from weather_service import WeatherService


class FuegoSimulator:
    """
    Simulador de propagación de incendios
    
    Física realista:
    - Propagación basada en viento
    - Terreno REAL analizado de imagen
    - Cortafuegos (propagación lenta)
    - Carreteras (salto de chispas)
    - Intensidad variable
    - Decaimiento natural
    """
    
    # Usar tipos del analizador
    AGUA = 0
    BOSQUE_DENSO = 1
    BOSQUE_CLARO = 2
    CORTAFUEGOS = 3
    CARRETERA = 4
    TIERRA = 5
    URBANO = 6
    MATORRAL = 7
    
    # Velocidades de propagación REALISTAS
    TERRENO_VELOCIDAD = {
        AGUA: 0.0,           # No quema
        BOSQUE_DENSO: 0.9,   # Muy rápido
        BOSQUE_CLARO: 0.6,   # Medio
        CORTAFUEGOS: 0.1,    # MUY lento (solo 10%)
        CARRETERA: 0.0,      # No quema (pero puede saltar chispa)
        TIERRA: 0.3,         # Lento
        URBANO: 0.0,         # No quema
        MATORRAL: 0.7        # Rápido
    }
    
    # Nombres para display
    TERRENO_NOMBRES = {
        AGUA: 'Agua',
        BOSQUE_DENSO: 'Bosque Denso',
        BOSQUE_CLARO: 'Bosque Claro',
        CORTAFUEGOS: 'Cortafuegos',
        CARRETERA: 'Carretera',
        TIERRA: 'Tierra',
        URBANO: 'Urbano',
        MATORRAL: 'Matorral'
    }
    
    # Probabilidades de salto de chispa (para carreteras)
    PROB_CHISPA_CARRETERA = 0.15  # 15% por frame
    DISTANCIA_CHISPA = 2          # Celdas que puede saltar
    
    # Probabilidad de parada en cortafuegos
    PROB_PARADA_CORTAFUEGOS = 0.3  # 30% de parar
    
    def __init__(self, zona_bounds: Dict, grid_resolution: int = 50, 
                 usar_analisis_real: bool = True):
        """
        Inicializar simulador
        
        Args:
            zona_bounds: Bounds de la zona {north, south, east, west}
            grid_resolution: Tamaño del grid (NxN)
            usar_analisis_real: Si True, analiza imagen real del mapa
        """
        self.bounds = zona_bounds
        self.resolution = grid_resolution
        self.usar_analisis_real = usar_analisis_real
        
        # Calcular dimensiones reales
        self._calcular_dimensiones()
        
        # Grids (NumPy para velocidad)
        self.terreno = np.zeros((grid_resolution, grid_resolution), dtype=np.int8)
        self.fuego = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)
        self.temperatura = np.ones((grid_resolution, grid_resolution), dtype=np.float32) * 20.0
        self.retardante = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)  # NUEVO: Grid de retardante
        
        # Parámetros ambientales
        self.viento_velocidad = 3.0      # m/s
        self.viento_direccion = 45.0     # grados (0=Norte)
        self.humedad = 30.0              # %
        self.temperatura_ambiente = 25.0 # °C
        
        # Estado
        self.activo = False
        self.frame = 0
        self.tiempo_inicio = None
        
        # Celdas con fuego activo (para optimización)
        self.celdas_activas = set()
        
        # Servicio meteorológico
        self.weather_service = WeatherService()
        
        # Analizador de terreno
        self.analizador = AnalizadorTerreno() if usar_analisis_real else None
        
        # Generar terreno
        if usar_analisis_real:
            print("🔬 Generando terreno con análisis REAL de imagen...")
            self._generar_terreno_real()
        else:
            print("🎲 Generando terreno procedural...")
            self._generar_terreno_procedural()
        
        # Estadísticas
        self.stats = {
            'area_quemada_km2': 0.0,
            'intensidad_max': 0.0,
            'temperatura_max': 20.0,
            'num_focos': 0
        }
        
        print(f"🔥 Simulador de fuego inicializado")
        print(f"   Grid: {grid_resolution}x{grid_resolution}")
        print(f"   Área real: {self.ancho_km:.2f} x {self.alto_km:.2f} km")
        print(f"   Resolución celda: {self.cell_size_km*1000:.1f} metros")
    
    def _calcular_dimensiones(self):
        """
        Calcular dimensiones reales de la zona en km
        """
        # Diferencias en grados
        lat_diff = self.bounds['north'] - self.bounds['south']
        lon_diff = self.bounds['east'] - self.bounds['west']
        
        # Conversión a km (aproximada para Galicia ~42°N)
        km_por_grado_lat = 111.0
        lat_promedio = (self.bounds['north'] + self.bounds['south']) / 2
        km_por_grado_lon = 111.0 * math.cos(math.radians(lat_promedio))
        
        self.alto_km = abs(lat_diff * km_por_grado_lat)
        self.ancho_km = abs(lon_diff * km_por_grado_lon)
        
        # Tamaño de cada celda en km
        self.cell_size_km = max(self.alto_km, self.ancho_km) / self.resolution
    
    def _generar_terreno_real(self):
        """
        Generar terreno analizando imagen REAL del mapa IGN
        """
        try:
            # Descargar tiles de la zona (zoom 14 = más rápido)
            imagen_mapa = self.analizador.descargar_tiles_zona(self.bounds, zoom=14)
            
            # Analizar y clasificar
            self.terreno = self.analizador.analizar_imagen(imagen_mapa, self.resolution)
            
            print(f"✅ Terreno REAL generado del mapa satelital")
            
        except Exception as e:
            print(f"❌ Error analizando imagen real: {e}")
            print("⚠️  Usando terreno procedural como fallback")
            self._generar_terreno_procedural()
    
    def _generar_terreno_procedural(self):
        """
        Generar terreno procedural (backup si falla análisis real)
        Simula terreno tipo Galicia
        """
        # Ruido pseudo-aleatorio
        for i in range(self.resolution):
            for j in range(self.resolution):
                x = i / self.resolution
                y = j / self.resolution
                
                # Patrón procedural
                noise = (math.sin(x * 10 + y * 7) + 
                        math.cos(x * 13 - y * 11) + 
                        math.sin(x * 5 + y * 17)) / 3.0
                
                # Asignar terreno con nuevos tipos
                if noise < -0.5:
                    self.terreno[i, j] = self.BOSQUE_DENSO
                elif noise < -0.1:
                    self.terreno[i, j] = self.MATORRAL
                elif noise < 0.3:
                    self.terreno[i, j] = self.BOSQUE_CLARO
                else:
                    self.terreno[i, j] = self.TIERRA
        
        # Añadir carreteras (líneas grises)
        num_carreteras = 2
        for _ in range(num_carreteras):
            if np.random.random() > 0.5:
                # Carretera horizontal
                y = np.random.randint(5, self.resolution - 5)
                self.terreno[y:y+2, :] = self.CARRETERA
            else:
                # Carretera vertical
                x = np.random.randint(5, self.resolution - 5)
                self.terreno[:, x:x+2] = self.CARRETERA
        
        # Añadir cortafuegos
        num_cortafuegos = 1
        for _ in range(num_cortafuegos):
            cx = np.random.randint(10, self.resolution - 10)
            cy = np.random.randint(10, self.resolution - 10)
            longitud = np.random.randint(10, 20)
            
            if np.random.random() > 0.5:
                # Horizontal
                self.terreno[cy, cx:cx+longitud] = self.CORTAFUEGOS
            else:
                # Vertical
                self.terreno[cy:cy+longitud, cx] = self.CORTAFUEGOS
        
        # Añadir núcleos urbanos
        num_urbanos = np.random.randint(1, 3)
        for _ in range(num_urbanos):
            cx = np.random.randint(3, self.resolution - 3)
            cy = np.random.randint(3, self.resolution - 3)
            radio = np.random.randint(1, 3)
            
            for i in range(max(0, cx - radio), min(self.resolution, cx + radio + 1)):
                for j in range(max(0, cy - radio), min(self.resolution, cy + radio + 1)):
                    if math.hypot(i - cx, j - cy) <= radio:
                        self.terreno[i, j] = self.URBANO
        
        print(f"🌲 Terreno procedural generado:")
        print(f"   Bosque denso: {np.sum(self.terreno == self.BOSQUE_DENSO)} celdas")
        print(f"   Matorral: {np.sum(self.terreno == self.MATORRAL)} celdas")
        print(f"   Carreteras: {np.sum(self.terreno == self.CARRETERA)} celdas")
        print(f"   Cortafuegos: {np.sum(self.terreno == self.CORTAFUEGOS)} celdas")
    
    def iniciar_fuego(self, lat: float, lon: float, intensidad: float = 100.0):
        """
        Iniciar fuego en coordenadas GPS
        
        Args:
            lat, lon: Coordenadas GPS
            intensidad: Intensidad inicial (0-255)
        """
        # Obtener datos meteorológicos actuales
        weather_data = self.weather_service.get_weather_data(lat, lon)
        
        # Actualizar parámetros ambientales
        self.temperatura_ambiente = weather_data['temperature']
        self.humedad = weather_data['humidity']
        self.viento_velocidad = weather_data['wind_speed'] / 3.6  # km/h a m/s
        self.viento_direccion = weather_data['wind_direction']
        
        print(f"\n🌡️ Condiciones meteorológicas:")
        print(f"   Temperatura: {self.temperatura_ambiente:.1f}°C")
        print(f"   Humedad: {self.humedad:.0f}%")
        print(f"   Viento: {weather_data['wind_speed']:.1f} km/h ({weather_data['wind_cardinal']})")
        
        # Convertir GPS a índices del grid
        i, j = self._gps_a_grid(lat, lon)
        
        if i is None or j is None:
            print(f"⚠️  Coordenadas fuera de zona: {lat}, {lon}")
            return False
        
        # Verificar que sea terreno inflamable
        # Si no lo es, buscar celda inflamable cercana
        if self.TERRENO_VELOCIDAD[self.terreno[i, j]] == 0:
            print(f"⚠️  Terreno no inflamable en ({i},{j}), buscando celda cercana...")
            
            # Buscar en radio 5
            found = False
            for radio in range(1, 6):
                for di in range(-radio, radio + 1):
                    for dj in range(-radio, radio + 1):
                        ni, nj = i + di, j + dj
                        
                        if 0 <= ni < self.resolution and 0 <= nj < self.resolution:
                            if self.TERRENO_VELOCIDAD[self.terreno[ni, nj]] > 0:
                                i, j = ni, nj
                                found = True
                                print(f"   ✅ Celda inflamable encontrada en ({i},{j})")
                                break
                    if found:
                        break
                if found:
                    break
            
            if not found:
                print(f"   ❌ No hay celdas inflamables cerca")
                return False
        
        # Iniciar fuego
        self.fuego[i, j] = intensidad
        self.temperatura[i, j] = 600.0
        self.celdas_activas.add((i, j))
        
        if not self.activo:
            self.activo = True
            self.tiempo_inicio = time.time()
        
        print(f"🔥 Fuego iniciado en ({i},{j}) - GPS: {lat:.4f}, {lon:.4f}")
        return True
    
    def _gps_a_grid(self, lat: float, lon: float) -> Tuple[Optional[int], Optional[int]]:
        """
        Convertir coordenadas GPS a índices del grid
        """
        # Verificar que esté dentro de bounds
        if not (self.bounds['south'] <= lat <= self.bounds['north'] and
                self.bounds['west'] <= lon <= self.bounds['east']):
            return None, None
        
        # Normalizar a [0, 1]
        lat_norm = (lat - self.bounds['south']) / (self.bounds['north'] - self.bounds['south'])
        lon_norm = (lon - self.bounds['west']) / (self.bounds['east'] - self.bounds['west'])
        
        # Convertir a índices (invertir lat porque crece hacia arriba)
        i = int((1 - lat_norm) * self.resolution)
        j = int(lon_norm * self.resolution)
        
        # Clamp
        i = max(0, min(self.resolution - 1, i))
        j = max(0, min(self.resolution - 1, j))
        
        return i, j
    
    def _grid_a_gps(self, i: int, j: int) -> Tuple[float, float]:
        """
        Convertir índices del grid a coordenadas GPS
        """
        # Normalizar
        lat_norm = 1 - (i / self.resolution)
        lon_norm = j / self.resolution
        
        # A GPS
        lat = self.bounds['south'] + lat_norm * (self.bounds['north'] - self.bounds['south'])
        lon = self.bounds['west'] + lon_norm * (self.bounds['east'] - self.bounds['west'])
        
        return lat, lon
    
    def actualizar(self):
        """
        Actualizar un frame de la simulación
        """
        if not self.activo or not self.celdas_activas:
            return
        
        self.frame += 1
        
        # Propagar fuego
        self._propagar_fuego()
        
        # Actualizar estadísticas
        self._actualizar_estadisticas()
    
    def _propagar_fuego(self):
        """
        Propagar fuego a celdas vecinas (con factores meteorológicos)
        """
        nuevas_celdas = set()
        celdas_apagadas = set()
        
        # Obtener factores meteorológicos
        weather_factors = self.weather_service.calculate_fire_factors()
        
        # Calcular dirección del viento
        viento_rad = weather_factors['wind_direction_rad']
        viento_x = math.sin(viento_rad)
        viento_y = math.cos(viento_rad)
        
        for (i, j) in list(self.celdas_activas):
            intensidad = self.fuego[i, j]
            
            # Fuego se apaga si muy bajo
            if intensidad < 1.0:
                self.fuego[i, j] = 0
                self.temperatura[i, j] = self.temperatura_ambiente
                celdas_apagadas.add((i, j))
                continue
            
            # Velocidad según terreno
            vel_terreno = self.TERRENO_VELOCIDAD[self.terreno[i, j]]
            
            if vel_terreno == 0:
                self.fuego[i, j] = 0
                self.temperatura[i, j] = self.temperatura_ambiente
                celdas_apagadas.add((i, j))
                continue
            
            # Aplicar TODOS los factores meteorológicos
            factor_combinado = weather_factors['combined_factor']
            
            # Incremento local (afectado por meteorología)
            incremento = vel_terreno * 2.0 * factor_combinado
            self.fuego[i, j] = min(255, self.fuego[i, j] + incremento)
            self.temperatura[i, j] = min(1200, self.temperatura[i, j] + incremento * 5)
            
            # Propagar a vecinos
            if intensidad > 20:
                self._propagar_a_vecinos(i, j, intensidad, vel_terreno, 
                                        factor_combinado, viento_x, viento_y, 
                                        nuevas_celdas)
        
        # Actualizar set de celdas activas
        self.celdas_activas -= celdas_apagadas
        self.celdas_activas |= nuevas_celdas
    
    def _propagar_a_vecinos(self, i, j, intensidad, vel_terreno, 
                           factor_humedad, viento_x, viento_y, nuevas_celdas):
        """
        Propagar a las 8 celdas vecinas
        """
        # 8 direcciones
        for di, dj in [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]:
            ni, nj = i + di, j + dj
            
            # Verificar límites
            if not (0 <= ni < self.resolution and 0 <= nj < self.resolution):
                continue
            
            # Tipo de terreno vecino
            tipo_vecino = self.terreno[ni, nj]
            vel_vecino = self.TERRENO_VELOCIDAD[tipo_vecino]
            
            # === MECÁNICA ESPECIAL: CARRETERA (salto de chispa) ===
            if tipo_vecino == self.CARRETERA:
                # Las carreteras NO se queman, pero puede saltar chispa al otro lado
                if np.random.random() < self.PROB_CHISPA_CARRETERA:
                    self._salto_chispa_carretera(ni, nj, di, dj, intensidad, nuevas_celdas)
                continue  # No propaga normalmente
            
            # === MECÁNICA ESPECIAL: CORTAFUEGOS (puede parar) ===
            if tipo_vecino == self.CORTAFUEGOS:
                # Probabilidad de que el cortafuegos pare el fuego
                if np.random.random() < self.PROB_PARADA_CORTAFUEGOS:
                    continue  # Fuego parado en cortafuegos
                # Si no para, propaga muy lento (vel = 0.1)
            
            # Terreno no inflamable
            if vel_vecino == 0:
                continue
            
            # ===  RETARDANTE BLOQUEA PROPAGACIÓN ===
            retardant_level = self.retardante[ni, nj]
            if retardant_level > 0:
                # El retardante reduce la probabilidad de ignición
                block_chance = min(0.95, retardant_level / 100.0)  # Hasta 95% de bloqueo
                
                if np.random.random() < block_chance:
                    # Retardante bloqueó la propagación
                    # Degradar retardante ligeramente por el calor
                    self.retardante[ni, nj] = max(0, self.retardante[ni, nj] - 2.0)
                    continue  # NO PROPAGA
                else:
                    # Retardante falló, pero se degrada más rápido
                    self.retardante[ni, nj] = max(0, self.retardante[ni, nj] - 10.0)
            
            # Factor distancia (diagonal = más lejos)
            factor_dist = 0.7 if abs(di) + abs(dj) == 2 else 1.0
            
            # Factor viento (direcciones favorables propagan más)
            if dj != 0 or di != 0:
                norm = math.sqrt(dj**2 + di**2)
                dir_x = dj / norm
                dir_y = -di / norm  # Invertir Y
                
                dot = dir_x * viento_x + dir_y * viento_y
                factor_viento = 1.0 + max(0, dot) * (self.viento_velocidad / 10.0)
            else:
                factor_viento = 1.0
            
            # Calcular propagación
            propagacion = (vel_vecino * vel_terreno * factor_dist * 
                          factor_humedad * factor_viento * intensidad * 0.04)
            
            if propagacion > 3.0:
                self.fuego[ni, nj] = max(self.fuego[ni, nj], min(255, propagacion))
                self.temperatura[ni, nj] = max(self.temperatura[ni, nj], propagacion * 4)
                nuevas_celdas.add((ni, nj))
    
    def _salto_chispa_carretera(self, i_carretera, j_carretera, di, dj, 
                                intensidad, nuevas_celdas):
        """
        Mecánica de salto de chispa por carretera
        
        La chispa salta de 1-3 celdas en la misma dirección
        """
        # Calcular hacia dónde salta (misma dirección)
        distancia_salto = np.random.randint(1, self.DISTANCIA_CHISPA + 1)
        
        # Posición al otro lado de la carretera
        ni = i_carretera + di * distancia_salto
        nj = j_carretera + dj * distancia_salto
        
        # Verificar límites
        if not (0 <= ni < self.resolution and 0 <= nj < self.resolution):
            return
        
        # Verificar que sea terreno inflamable
        tipo_destino = self.terreno[ni, nj]
        vel_destino = self.TERRENO_VELOCIDAD[tipo_destino]
        
        if vel_destino > 0:
            # Chispa inicia fuego al otro lado (intensidad reducida)
            intensidad_chispa = intensidad * 0.4  # 40% de la intensidad original
            
            self.fuego[ni, nj] = max(self.fuego[ni, nj], min(255, intensidad_chispa))
            self.temperatura[ni, nj] = max(self.temperatura[ni, nj], intensidad_chispa * 3)
            nuevas_celdas.add((ni, nj))
            
            print(f"✨ ¡Chispa saltó carretera! ({i_carretera},{j_carretera}) → ({ni},{nj})")
    
    def _actualizar_estadisticas(self):
        """
        Calcular estadísticas actuales
        """
        self.stats['num_focos'] = len(self.celdas_activas)
        self.stats['intensidad_max'] = float(np.max(self.fuego)) if self.celdas_activas else 0.0
        self.stats['temperatura_max'] = float(np.max(self.temperatura))
        self.stats['area_quemada_km2'] = float(len(self.celdas_activas) * (self.cell_size_km ** 2))
    
    def get_focos_fuego(self) -> List[Dict]:
        """
        Obtener lista de focos de fuego para enviar al frontend
        
        Returns:
            Lista de focos con GPS, intensidad, temperatura
        """
        focos = []
        
        for (i, j) in self.celdas_activas:
            intensidad = self.fuego[i, j]
            if intensidad > 0:
                lat, lon = self._grid_a_gps(i, j)
                
                focos.append({
                    'lat': float(lat),
                    'lon': float(lon),
                    'intensidad': float(intensidad),
                    'temperatura': float(self.temperatura[i, j]),
                    'grid_i': int(i),
                    'grid_j': int(j)
                })
        
        return focos
    
    def get_fire_polygon_organic(self) -> List[Dict]:
        """
        Generar polígono ORGÁNICO del fuego (bordes suaves, forma natural)
        
        Returns:
            Lista de puntos GPS del contorno suavizado
        """
        if not self.celdas_activas:
            return []
        
        # 1. Obtener TODOS los puntos del borde (no solo algunos)
        border_points = []
        
        for (i, j) in self.celdas_activas:
            # Verificar si es celda de borde (tiene vecino sin fuego)
            is_border = False
            for di, dj in [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (-1,1), (1,-1), (1,1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < self.resolution and 0 <= nj < self.resolution:
                    if self.fuego[ni, nj] < 10:
                        is_border = True
                        break
            
            if is_border:
                # Añadir con pequeña variación aleatoria para "dedos"
                noise_i = np.random.uniform(-0.3, 0.3)
                noise_j = np.random.uniform(-0.3, 0.3)
                border_points.append((i + noise_i, j + noise_j))
        
        if len(border_points) < 3:
            return []
        
        # 2. Calcular Convex Hull (pero con más puntos = más detalle)
        try:
            from scipy.spatial import ConvexHull
            points_array = np.array(border_points)
            hull = ConvexHull(points_array)
            hull_points = points_array[hull.vertices]
        except:
            # Fallback: usar todos los puntos de borde
            hull_points = np.array(border_points)
        
        # 3. SUAVIZAR MENOS (para mantener "dedos")
        smoothed_points = []
        n_points = len(hull_points)
        
        # Solo añadir puntos intermedios cada 2 puntos (menos suavizado)
        for idx in range(n_points):
            current = hull_points[idx]
            next_point = hull_points[(idx + 1) % n_points]
            
            # Punto actual
            smoothed_points.append(current)
            
            # Punto intermedio SOLO cada 2 puntos
            if idx % 2 == 0:
                mid_i = (current[0] + next_point[0]) / 2.0
                mid_j = (current[1] + next_point[1]) / 2.0
                smoothed_points.append([mid_i, mid_j])
        
        # 4. Convertir a GPS
        polygon_gps = []
        for (i, j) in smoothed_points:
            lat, lon = self._grid_a_gps(int(i), int(j))
            polygon_gps.append({'lat': float(lat), 'lon': float(lon)})
        
        return polygon_gps
    
    def get_estado(self) -> Dict:
        """
        Obtener estado completo del simulador
        """
        return {
            'activo': self.activo,
            'frame': self.frame,
            'tiempo_transcurrido': time.time() - self.tiempo_inicio if self.tiempo_inicio else 0,
            'estadisticas': self.stats,
            'parametros': {
                'viento_velocidad': self.viento_velocidad,
                'viento_direccion': self.viento_direccion,
                'humedad': self.humedad,
                'temperatura_ambiente': self.temperatura_ambiente
            },
            'focos': self.get_focos_fuego()
        }
    
    def pausar(self):
        """Pausar simulación"""
        self.activo = False
        print("⏸️  Simulación pausada")
    
    def reanudar(self):
        """Reanudar simulación"""
        self.activo = True
        print("▶️  Simulación reanudada")
    
    def aplicar_retardante(self, position: Tuple[int, int], radius: int = 2, amount: float = 100.0):
        """
        Aplicar retardante en una posición
        
        Args:
            position: (i, j) posición en el grid
            radius: Radio de aplicación
            amount: Cantidad de retardante (0-100)
        
        Returns:
            Número de celdas afectadas
        """
        i, j = position
        cells_affected = 0
        
        for di in range(-radius, radius + 1):
            for dj in range(-radius, radius + 1):
                ni, nj = i + di, j + dj
                
                if 0 <= ni < self.resolution and 0 <= nj < self.resolution:
                    # Distancia del centro
                    dist = math.sqrt(di**2 + dj**2)
                    
                    if dist <= radius:
                        # Efecto según distancia (más fuerte en centro)
                        effectiveness = 1.0 - (dist / radius) * 0.5
                        retardant_added = amount * effectiveness
                        
                        # Añadir retardante (acumulativo hasta 100)
                        self.retardante[ni, nj] = min(100.0, self.retardante[ni, nj] + retardant_added)
                        
                        # Reducir fuego existente
                        if self.fuego[ni, nj] > 0:
                            reduction = retardant_added * 0.8  # 80% efectividad inmediata
                            self.fuego[ni, nj] = max(0, self.fuego[ni, nj] - reduction)
                            
                            if self.fuego[ni, nj] < 1.0:
                                self.fuego[ni, nj] = 0
                                self.temperatura[ni, nj] = self.temperatura_ambiente
                                if (ni, nj) in self.celdas_activas:
                                    self.celdas_activas.remove((ni, nj))
                        
                        cells_affected += 1
        
        return cells_affected
    
    def reset(self):
        """Resetear simulación"""
        self.fuego.fill(0)
        self.temperatura.fill(self.temperatura_ambiente)
        self.celdas_activas.clear()
        self.activo = False
        self.frame = 0
        self.tiempo_inicio = None
        self.stats = {
            'area_quemada_km2': 0.0,
            'intensidad_max': 0.0,
            'temperatura_max': self.temperatura_ambiente,
            'num_focos': 0
        }
        print("🔄 Simulación reseteada")


# ===== TEST =====
if __name__ == "__main__":
    print("\n🧪 TEST - Simulador de Fuego\n")
    
    # Zona de prueba (Galicia)
    bounds = {
        'north': 42.61,
        'south': 42.59,
        'east': -8.92,
        'west': -8.95
    }
    
    sim = FuegoSimulator(bounds, grid_resolution=50)
    
    # Iniciar fuego en el centro
    lat_centro = (bounds['north'] + bounds['south']) / 2
    lon_centro = (bounds['east'] + bounds['west']) / 2
    
    sim.iniciar_fuego(lat_centro, lon_centro, 100.0)
    
    # Simular algunos frames
    print("\n🔥 Simulando propagación...\n")
    for frame in range(10):
        sim.actualizar()
        estado = sim.get_estado()
        print(f"Frame {frame}: {estado['estadisticas']['num_focos']} focos, "
              f"Intensidad max: {estado['estadisticas']['intensidad_max']:.1f}")
    
    print("\n✅ Test completado!")
