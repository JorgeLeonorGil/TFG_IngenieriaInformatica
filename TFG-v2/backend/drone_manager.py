"""
DRONE MANAGER - GESTIÓN DE FLOTA
=================================
Sistema de gestión de drones con escalado automático,
pathfinding y comportamiento inteligente

TIPOS DE DRONES:
- Recon: Pequeños, rápidos, solo monitorización (FPV estilo Ucrania)
- BabaYaga: Grande, pesado, bomba retardante (estilo Baba Yaga Ucrania)

Autor: TFG Drones
"""

import math
import time
from typing import List, Dict, Tuple, Optional
import numpy as np
from pathfinding import Pathfinding


class DroneRecon:
    """
    Dron RECON - Explorador pequeño y rápido (estilo FPV Ucrania)
    """
    
    # Estados
    STATE_IDLE = 'idle'
    STATE_PATROLLING = 'patrolling'
    STATE_INVESTIGATING = 'investigating'
    STATE_MONITORING = 'monitoring'
    STATE_REJOINING = 'rejoining'  # NUEVO: Volviendo a formación
    
    def __init__(self, drone_id: int, start_position: Tuple[int, int], 
                 grid_size: int = 50):
        """
        Inicializar dron recon
        """
        self.id = drone_id
        self.type = 'recon'
        self.position = start_position
        self.grid_size = grid_size
        
        # Estado
        self.state = self.STATE_IDLE
        
        # Características de recon
        self.speed = 0.5  # Velocidad: 0.5 celda/frame a 10 FPS = 5 celdas/seg (fluido)
        self.detection_radius = 3  # Detecta fuego en 3 celdas a la redonda
        
        # Navegación
        self.path = []
        self.target = None
        self.waypoint_index = 0
        self.waypoints_visited = 0  # Para patrulla coordinada
        
        # Detecciones
        self.fires_detected = 0
        self.last_detection = None
        
        # Stats
        self.distance_traveled = 0.0
        
        print(f"🔍 Dron Recon {self.id} creado en {start_position}")
    
    def set_path(self, path: List[Tuple[int, int]]):
        """Establecer ruta"""
        self.path = path
        self.waypoint_index = 0
        if path:
            self.target = path[-1]
    
    def move_along_path(self) -> bool:
        """
        Mover dron de forma FLUIDA con interpolación suave
        """
        if not self.path or self.waypoint_index >= len(self.path):
            return True
        
        target_pos = self.path[self.waypoint_index]
        current_pos = self.position
        
        # Calcular dirección hacia objetivo
        di = target_pos[0] - current_pos[0]
        dj = target_pos[1] - current_pos[1]
        distance = math.sqrt(di**2 + dj**2)
        
        if distance < 0.1:
            # Ya llegó - siguiente waypoint
            self.position = target_pos
            self.waypoint_index += 1
            return self.waypoint_index >= len(self.path)
        
        # Mover hacia objetivo con velocidad constante
        # TURBO: 2x velocidad si está volviendo a formación
        speed = self.speed * 2.0 if self.state == self.STATE_REJOINING else self.speed
        move_distance = min(speed, distance)
        
        if distance > 0:
            ratio = move_distance / distance
            new_i = current_pos[0] + di * ratio
            new_j = current_pos[1] + dj * ratio
            
            self.distance_traveled += move_distance
            self.position = (new_i, new_j)
        
        return False
    
    def detect_fire(self, fire_grid: np.ndarray) -> Optional[Dict]:
        """
        Detectar fuego cercano
        
        Returns:
            Dict con info del fuego o None
        """
        i, j = self.position
        # IMPORTANTE: Convertir a enteros (posición puede ser decimal)
        i, j = int(round(i)), int(round(j))
        
        max_intensity = 0
        fire_pos = None
        
        # Buscar en radio de detección
        for di in range(-self.detection_radius, self.detection_radius + 1):
            for dj in range(-self.detection_radius, self.detection_radius + 1):
                ni, nj = i + di, j + dj
                
                if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                    intensity = fire_grid[ni, nj]
                    
                    if intensity > max_intensity:
                        max_intensity = intensity
                        fire_pos = (ni, nj)
        
        # Si detectó fuego
        if max_intensity > 10:  # Umbral de detección
            self.fires_detected += 1
            detection = {
                'drone_id': self.id,
                'position': fire_pos,
                'intensity': float(max_intensity),
                'risk_level': self._calculate_risk(max_intensity)
            }
            self.last_detection = detection
            return detection
        
        return None
    
    def _calculate_risk(self, intensity: float) -> str:
        """Calcular nivel de riesgo"""
        if intensity < 50:
            return 'BAJO'
        elif intensity < 100:
            return 'MEDIO'
        elif intensity < 150:
            return 'ALTO'
        else:
            return 'CRÍTICO'
    
    def calculate_fire_perimeter(self, fire_grid: np.ndarray, fire_center: Tuple[int, int]) -> List[Tuple[int, int]]:
        """
        Calcular puntos del PERÍMETRO del fuego para contención
        
        Returns:
            Lista de posiciones alrededor del fuego (para bombardear)
        """
        perimeter_points = []
        visited = set()
        fire_cells = set()
        
        # Encontrar todas las celdas de fuego conectadas
        to_check = [fire_center]
        
        while to_check:
            pos = to_check.pop()
            if pos in visited:
                continue
            
            visited.add(pos)
            i, j = pos
            
            if not (0 <= i < self.grid_size and 0 <= j < self.grid_size):
                continue
            
            # Si hay fuego, añadir a conjunto
            if fire_grid[i, j] > 10:
                fire_cells.add(pos)
                
                # Añadir vecinos para explorar
                for di, dj in [(-1,0), (1,0), (0,-1), (0,1)]:
                    neighbor = (i + di, j + dj)
                    if neighbor not in visited:
                        to_check.append(neighbor)
        
        # Calcular perímetro: celdas SIN fuego adyacentes a fuego
        for (i, j) in fire_cells:
            for di in range(-2, 3):  # Radio 2 para perímetro
                for dj in range(-2, 3):
                    ni, nj = i + di, j + dj
                    
                    if not (0 <= ni < self.grid_size and 0 <= nj < self.grid_size):
                        continue
                    
                    # Si NO tiene fuego pero está cerca
                    if fire_grid[ni, nj] < 10 and (ni, nj) not in fire_cells:
                        # Distancia del fuego
                        dist = abs(di) + abs(dj)
                        if 1 <= dist <= 2:  # Perímetro inmediato
                            perimeter_points.append((ni, nj))
        
        # Eliminar duplicados y ordenar
        perimeter_points = list(set(perimeter_points))
        
        # Ordenar en sentido horario para bombardeo eficiente
        if perimeter_points and fire_center:
            center_i, center_j = fire_center
            
            def angle_from_center(point):
                import math
                pi, pj = point
                return math.atan2(pi - center_i, pj - center_j)
            
            perimeter_points.sort(key=angle_from_center)
        
        return perimeter_points[:12]  # Máximo 12 puntos (suficiente para contener)
    
    def get_state_data(self) -> Dict:
        """Obtener estado"""
        return {
            'id': self.id,
            'type': self.type,
            'position': list(self.position),
            'state': self.state,
            'speed': self.speed,
            'fires_detected': self.fires_detected,
            'distance_traveled': round(self.distance_traveled, 2),
            'has_path': len(self.path) > 0,
            'target': list(self.target) if self.target else None,
            'last_detection': self.last_detection
        }


class DroneBabaYaga:
    """
    Dron BABA YAGA - Bombardero pesado con retardante (estilo Baba Yaga Ucrania)
    """
    
    # Estados
    STATE_IDLE = 'idle'
    STATE_MOVING_TO_TARGET = 'moving_to_target'
    STATE_DROPPING_RETARDANT = 'dropping'
    STATE_RETURNING = 'returning'
    STATE_REFILLING = 'refilling'
    
    def __init__(self, drone_id: int, base_position: Tuple[int, int],
                 grid_size: int = 50):
        """
        Inicializar Baba Yaga
        """
        self.id = drone_id
        self.type = 'babayaga'
        self.position = base_position
        self.base_position = base_position
        self.grid_size = grid_size
        
        # Estado
        self.state = self.STATE_IDLE
        
        # Características Baba Yaga
        self.speed = 0.3  # Más lento que Recon (pesado) - 0.3 celdas/frame
        self.retardant_capacity = 50.0  # Litros
        self.retardant_level = 50.0
        self.drop_radius = 2  # Radio de efecto bomba
        
        # Navegación
        self.path = []
        self.target = None
        self.waypoint_index = 0
        
        # Stats
        self.drops_made = 0
        self.area_extinguished = 0.0
        self.distance_traveled = 0.0
        
        # Misión de contención
        self.bombardment_targets = []  # Lista de puntos del perímetro
        self.current_target_index = 0  # Índice actual
        
        print(f"💧 Dron BABA YAGA creado en base {base_position}")
    
    def set_path(self, path: List[Tuple[int, int]]):
        """Establecer ruta"""
        self.path = path
        self.waypoint_index = 0
        if path:
            self.target = path[-1]
    
    def move_along_path(self) -> bool:
        """
        Mover dron (LENTO - pesado) con interpolación suave
        """
        if not self.path or self.waypoint_index >= len(self.path):
            return True
        
        target_pos = self.path[self.waypoint_index]
        current_pos = self.position
        
        # Calcular dirección hacia objetivo
        di = target_pos[0] - current_pos[0]
        dj = target_pos[1] - current_pos[1]
        distance = math.sqrt(di**2 + dj**2)
        
        if distance < 0.1:
            # Ya llegó - siguiente waypoint
            self.position = target_pos
            self.waypoint_index += 1
            return self.waypoint_index >= len(self.path)
        
        # Mover hacia objetivo (más lento que Recon)
        move_distance = min(self.speed, distance)
        
        if distance > 0:
            ratio = move_distance / distance
            new_i = current_pos[0] + di * ratio
            new_j = current_pos[1] + dj * ratio
            
            self.distance_traveled += move_distance
            self.position = (new_i, new_j)
        
        return False
    
    def drop_retardant(self, fire_grid: np.ndarray, fuego_simulator=None) -> Dict:
        """
        Soltar bomba retardante
        
        Args:
            fire_grid: Grid de fuego (para reducción inmediata)
            fuego_simulator: Simulador (para aplicar retardante persistente)
        
        Returns:
            Info del área afectada
        """
        if self.retardant_level <= 0:
            return {'success': False, 'reason': 'No retardant'}
        
        i, j = self.position
        # IMPORTANTE: Convertir a enteros (posición puede ser decimal)
        i, j = int(round(i)), int(round(j))
        
        cells_affected = 0
        
        # Si tenemos el simulador, usar su función (MEJOR)
        if fuego_simulator:
            cells_affected = fuego_simulator.aplicar_retardante(
                position=(i, j),
                radius=self.drop_radius,
                amount=100.0  # Retardante al máximo
            )
        else:
            # Fallback: solo reducir fuego existente (sin bloqueo futuro)
            total_reduction = 0
            for di in range(-self.drop_radius, self.drop_radius + 1):
                for dj in range(-self.drop_radius, self.drop_radius + 1):
                    ni, nj = i + di, j + dj
                    
                    if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                        dist = math.sqrt(di**2 + dj**2)
                        
                        if dist <= self.drop_radius:
                            effectiveness = 1.0 - (dist / self.drop_radius) * 0.5
                            
                            if fire_grid[ni, nj] > 0:
                                reduction = fire_grid[ni, nj] * effectiveness
                                fire_grid[ni, nj] = max(0, fire_grid[ni, nj] - reduction)
                                total_reduction += reduction
                                cells_affected += 1
        
        # Consumir retardante (10L por bomba)
        self.retardant_level = max(0, self.retardant_level - 10.0)
        self.drops_made += 1
        self.area_extinguished += cells_affected
        
        return {
            'success': True,
            'cells_affected': cells_affected,
            'position': self.position
        }
    
    def refill(self):
        """Rellenar retardante en base"""
        self.retardant_level = self.retardant_capacity
    
    def get_state_data(self) -> Dict:
        """Obtener estado"""
        return {
            'id': self.id,
            'type': self.type,
            'position': list(self.position),
            'state': self.state,
            'speed': self.speed,
            'retardant_level': self.retardant_level,
            'retardant_capacity': self.retardant_capacity,
            'drops_made': self.drops_made,
            'area_extinguished': self.area_extinguished,
            'distance_traveled': round(self.distance_traveled, 2),
            'has_path': len(self.path) > 0,
            'target': list(self.target) if self.target else None
        }


class DroneManager:
    """
    Gestor de flota mixta: Recon + Baba Yaga
    """
    
    def __init__(self, zona_bounds: Dict, grid_size: int = 50):
        """
        Inicializar gestor de drones
        """
        self.bounds = zona_bounds
        self.grid_size = grid_size
        
        # Flotas separadas
        self.recon_drones: List[DroneRecon] = []
        self.babayaga: Optional[DroneBabaYaga] = None
        
        # Pathfinding
        self.pathfinder = Pathfinding(grid_size)
        
        # Detecciones activas
        self.active_detections = []
        
        # Tracking de focos ya alertados (para evitar spam)
        self.alerted_fires = set()  # Set de (i, j) ya alertados
        
        # Sistema de patrulla coordinada (inicializar vacío)
        self.patrol_waypoints = []
        self.column_waypoints = []  # NUEVO: Añadir aquí
        self.current_sweep_direction = 0
        
        # NUEVO: Sistema de sincronización
        self.sync_mode = True  # Todos esperan al más lento
        self.all_drones_ready = False
        
        # Crear flota PRIMERO
        self._create_drone_fleet()
        
        # DESPUÉS configurar patrón (necesita saber cuántos drones hay)
        self._setup_patrol_pattern()
        
        print(f"🚁 Drone Manager inicializado")
        print(f"   Zona: {zona_bounds}")
        print(f"   Flota Recon: {len(self.recon_drones)} drones")
        print(f"   Baba Yaga: {'Sí' if self.babayaga else 'No'}")
    
    def _create_drone_fleet(self):
        """
        Crear flota: múltiples Recon + 1 Baba Yaga
        """
        # Calcular área
        lat_diff = self.bounds['north'] - self.bounds['south']
        lon_diff = self.bounds['east'] - self.bounds['west']
        area_km2 = abs(lat_diff * lon_diff) * 111 * 111
        
        # RECON: 1 cada 0.8 km² (muchos)
        num_recon = max(4, int(area_km2 / 0.8))
        num_recon = min(num_recon, 8)  # Máximo 8
        
        print(f"📏 Área: {area_km2:.2f} km²")
        print(f"🔍 Creando {num_recon} drones RECON...")
        
        # Distribuir drones recon
        recon_positions = self._distribute_drones(num_recon)
        
        for i, pos in enumerate(recon_positions):
            drone = DroneRecon(i + 1, pos, self.grid_size)
            drone.state = DroneRecon.STATE_PATROLLING
            self.recon_drones.append(drone)
        
        # BABA YAGA: Solo 1, en el centro
        center_i = self.grid_size // 2
        center_j = self.grid_size // 2
        
        self.babayaga = DroneBabaYaga(99, (center_i, center_j), self.grid_size)
        
        print(f"💧 BABA YAGA creado en centro ({center_i}, {center_j})")
    
    def _distribute_drones(self, num_drones: int) -> List[Tuple[int, int]]:
        """
        Distribuir drones uniformemente EN SUS COLUMNAS DE PATRULLAJE
        Cada dron empieza en la parte inferior de su columna asignada
        """
        positions = []
        
        # Calcular posiciones de columnas
        margin = 2
        usable_width = self.grid_size - (2 * margin)
        column_width = usable_width / num_drones
        
        # Posición Y inicial: abajo del grid
        start_row = margin
        
        # Crear posiciones: 1 dron por columna
        for col_idx in range(num_drones):
            # Centro de la columna
            col_x = margin + int((col_idx + 0.5) * column_width)
            col_x = min(col_x, self.grid_size - margin - 1)
            
            # Posición inicial: abajo de su columna
            positions.append((start_row, col_x))
            print(f"🔍 Dron Recon {col_idx + 1} creado en ({start_row}, {col_x})")
        
        return positions
    
    def _setup_patrol_pattern(self):
        """
        Configurar patrón de barrido REALISTA por columnas
        
        Basado en capacidades reales:
        - Altura dron: 120m
        - Radio visión: 250m
        - Patrón: Columnas verticales de 500m de ancho
        - Cada dron patrulla 1 columna (abajo→arriba→abajo)
        """
        # NUEVO: Número de columnas = número de drones Recon
        num_drones = len(self.recon_drones)
        
        if num_drones == 0:
            return
        
        # Dividir grid en columnas iguales según número de drones
        margin = 2
        usable_width = self.grid_size - (2 * margin)
        column_width = usable_width / num_drones
        
        # Crear waypoints para TODAS las columnas
        self.column_waypoints = []
        
        for col_idx in range(num_drones):
            # Posición X de esta columna (centro)
            col_x = margin + int((col_idx + 0.5) * column_width)
            
            # Limitar al grid
            col_x = min(col_x, self.grid_size - margin - 1)
            
            # Waypoints de la columna: abajo → arriba
            column_path = [
                (margin, col_x),                        # Abajo
                (self.grid_size - margin - 1, col_x),  # Arriba
            ]
            
            self.column_waypoints.append({
                'column_index': col_idx,
                'path': column_path,
                'center_x': col_x
            })
        
        # Patrón viejo (fallback)
        self.patrol_waypoints = []
        for col in self.column_waypoints:
            self.patrol_waypoints.extend(col['path'])
        
        print(f"🗺️  Patrón REALISTA: {num_drones} columnas ({num_drones} drones)")
        print(f"   Ancho por columna: {column_width:.1f} celdas (~{column_width * 20:.0f}m)")
        print(f"   Radio visión: 250m | Cobertura: 100%")
    
    def update_fire_grid(self, fire_grid: np.ndarray):
        """Actualizar grid de fuego"""
        self.pathfinder.set_fire_grid(fire_grid)
    
    def update_drones(self, fire_grid: np.ndarray, fuego_simulator=None) -> Tuple[List[Dict], List[Dict]]:
        """
        Actualizar todos los drones
        
        Args:
            fire_grid: Grid de intensidad de fuego
            fuego_simulator: Instancia del simulador (para aplicar retardante)
        
        Returns:
            (estados_drones, alertas_nuevas)
        """
        new_alerts = []
        
        # ===== SINCRONIZACIÓN: ESPERAR A QUE TODOS LLEGUEN =====
        if self.sync_mode and not self.all_drones_ready:
            # Verificar si TODOS los drones llegaron a su primer waypoint
            if all(r.waypoints_visited >= 1 for r in self.recon_drones):
                print("✅ ¡TODOS LOS DRONES EN POSICIÓN! Iniciando patrulla sincronizada")
                self.all_drones_ready = True
        
        # ===== ACTUALIZAR RECON =====
        for recon in self.recon_drones:
            # PRIMERO: DETECTAR FUEGO (antes de moverse)
            detection = recon.detect_fire(fire_grid)
            
            if detection:
                fire_pos = tuple(detection['position'])
                
                print(f"🔍 DEBUG: Recon {recon.id} en {recon.position} detectó fuego en {fire_pos}, intensity={detection['intensity']:.1f}")
                
                # Solo alertar si NO ha sido alertado antes
                if fire_pos not in self.alerted_fires:
                    print(f"🚨 Recon {recon.id} detectó fuego NUEVO en {fire_pos}")
                    
                    # CAMBIAR ESTADO: Recon se queda MONITORIZANDO
                    recon.state = DroneRecon.STATE_MONITORING
                    recon.path = []  # 🛑 CANCELAR PATRULLA INMEDIATAMENTE
                    
                    # Calcular PERÍMETRO del fuego
                    perimeter_points = recon.calculate_fire_perimeter(fire_grid, fire_pos)
                    
                    print(f"🔍 Recon {recon.id} calculó {len(perimeter_points)} puntos de contención")
                    print(f"   Primeros 3 puntos: {perimeter_points[:3]}")
                    print(f"🛑 Recon {recon.id} DETENIDO para monitorizar")
                    
                    # Añadir info de perímetro a la detección
                    detection['perimeter'] = perimeter_points
                    detection['monitoring_drone'] = recon.id
                    
                    new_alerts.append(detection)
                    self.alerted_fires.add(fire_pos)
                    
                    # Enviar Baba Yaga con LISTA DE BOMBARDEO
                    if self.babayaga and self.babayaga.state == DroneBabaYaga.STATE_IDLE:
                        self._send_babayaga_containment(perimeter_points, recon.id)
                else:
                    # YA fue alertado por OTRO dron - IGNORAR
                    # Este dron sigue su patrulla normal
                    print(f"ℹ️  Recon {recon.id} detectó fuego ya monitoreado, continúa patrulla")
            
            # Si está monitorizando, NO moverse (orbitar en el futuro)
            if recon.state == DroneRecon.STATE_MONITORING:
                # Verificar si el fuego sigue activo
                if recon.last_detection:
                    last_fire_pos = tuple(recon.last_detection['position'])
                    i, j = last_fire_pos
                    
                    if 0 <= i < self.grid_size and 0 <= j < self.grid_size:
                        if fire_grid[i, j] < 10:
                            # Fuego apagado - REALINEARSE CON LA FORMACIÓN
                            print(f"✅ Recon {recon.id}: Fuego contenido, realineándose con formación")
                            recon.state = DroneRecon.STATE_REJOINING  # Estado especial
                            
                            # Calcular dónde DEBERÍA estar según su columna
                            column_idx = recon.id - 1
                            if column_idx < len(self.column_waypoints):
                                column = self.column_waypoints[column_idx]
                                column_path = column['path']
                                
                                # Determinar objetivo según waypoints_visited
                                if recon.waypoints_visited % 2 == 0:
                                    rejoin_target = column_path[1]  # Arriba
                                else:
                                    rejoin_target = column_path[0]  # Abajo
                                
                                # Ir RÁPIDO a esa posición
                                start_pos = (int(round(recon.position[0])), int(round(recon.position[1])))
                                path = self.pathfinder.find_path(start_pos, rejoin_target, avoid_fire=False)
                                
                                if path:
                                    recon.set_path(path)
                                    print(f"   🚀 Volviendo rápido a columna {column_idx} en {rejoin_target}")
                                else:
                                    # Sin ruta, asignar patrulla normal
                                    recon.state = DroneRecon.STATE_PATROLLING
                                    self._assign_patrol_recon(recon)
                            else:
                                recon.state = DroneRecon.STATE_PATROLLING
                                self._assign_patrol_recon(recon)
                        else:
                            # Fuego sigue activo - RECALCULAR PERÍMETRO cada 20 frames
                            if not hasattr(recon, 'frames_monitoring'):
                                recon.frames_monitoring = 0
                            recon.frames_monitoring += 1
                            
                            # Cada 20 frames (~4 segundos), recalcular perímetro
                            if recon.frames_monitoring % 20 == 0:
                                new_perimeter = recon.calculate_fire_perimeter(fire_grid, last_fire_pos)
                                
                                if len(new_perimeter) > 0:
                                    print(f"🔄 Recon {recon.id}: Perímetro recalculado ({len(new_perimeter)} puntos)")
                                    
                                    # Si Baba Yaga sigue en misión Y tiene retardante, actualizar objetivos
                                    if (self.babayaga and 
                                        self.babayaga.state == DroneBabaYaga.STATE_MOVING_TO_TARGET and
                                        self.babayaga.retardant_level > 10):  # Al menos 10L
                                        
                                        # Añadir nuevos puntos a la lista
                                        for point in new_perimeter:
                                            if point not in self.babayaga.bombardment_targets:
                                                self.babayaga.bombardment_targets.append(point)
                                        
                                        print(f"   💧 Baba Yaga: {len(self.babayaga.bombardment_targets)} objetivos actualizados")
                # NO moverse mientras monitoriza
                continue
            
            # SEGUNDO: Mover si NO está monitorizando
            if recon.path:
                # SINCRONIZACIÓN: Solo moverse si todos están listos
                if self.sync_mode and not self.all_drones_ready:
                    # Esperar... (no moverse todavía)
                    pass
                else:
                    # PRE-CALCULAR siguiente ruta cuando queden 3 pasos
                    if len(recon.path) - recon.waypoint_index <= 3:
                        if recon.state == DroneRecon.STATE_PATROLLING and not hasattr(recon, 'next_path_ready'):
                            # Calcular siguiente waypoint YA
                            recon.next_path_ready = True
                            # Esto prepara la siguiente ruta
                    
                    arrived = recon.move_along_path()
                    
                    if arrived:
                        if recon.state == DroneRecon.STATE_REJOINING:
                            # Llegó a formación - cambiar a patrulla normal
                            print(f"✅ Recon {recon.id}: Reincorporado a formación")
                            recon.state = DroneRecon.STATE_PATROLLING
                            self._assign_patrol_recon(recon)
                        elif recon.state == DroneRecon.STATE_PATROLLING:
                            # Asignar siguiente INMEDIATAMENTE
                            if hasattr(recon, 'next_path_ready'):
                                delattr(recon, 'next_path_ready')
                            self._assign_patrol_recon(recon)
            else:
                # Sin ruta, asignar patrulla
                if recon.state == DroneRecon.STATE_IDLE:
                    recon.state = DroneRecon.STATE_PATROLLING
                    self._assign_patrol_recon(recon)
                elif recon.state == DroneRecon.STATE_PATROLLING:
                    # En patrulla sin ruta - asignar siguiente
                    self._assign_patrol_recon(recon)
        
        # ===== ACTUALIZAR BABA YAGA =====
        if self.babayaga:
            if self.babayaga.path:
                arrived = self.babayaga.move_along_path()
                
                if arrived:
                    if self.babayaga.state == DroneBabaYaga.STATE_MOVING_TO_TARGET:
                        # Verificar retardante ANTES de bombardear
                        if self.babayaga.retardant_level <= 0:
                            print(f"⚠️  Baba Yaga llegó al objetivo pero SIN RETARDANTE")
                            print(f"   Suspendiendo misión, volviendo a base para recargar")
                            print(f"   Progreso: {self.babayaga.current_target_index}/{len(self.babayaga.bombardment_targets)} puntos")
                            
                            # NO BORRAR bombardment_targets
                            self.babayaga.state = DroneBabaYaga.STATE_RETURNING
                            
                            path = self.pathfinder.find_path(
                                self.babayaga.position,
                                self.babayaga.base_position,
                                avoid_fire=False
                            )
                            if path:
                                self.babayaga.set_path(path)
                        else:
                            # Llegó al punto del perímetro - VERIFICAR SI HAY FUEGO
                            target_pos = self.babayaga.bombardment_targets[self.babayaga.current_target_index]
                            ti, tj = target_pos
                            
                            # Verificar si hay fuego en un radio de 3 celdas
                            fire_nearby = False
                            for di in range(-3, 4):
                                for dj in range(-3, 4):
                                    ni, nj = ti + di, tj + dj
                                    if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                                        if fire_grid[ni, nj] > 10:
                                            fire_nearby = True
                                            break
                                if fire_nearby:
                                    break
                            
                            if not fire_nearby:
                                # Fuego ya apagado - ABORTAR MISIÓN
                                print(f"✅ Baba Yaga: Fuego ya extinguido, abortando misión")
                                self.babayaga.state = DroneBabaYaga.STATE_RETURNING
                                self.babayaga.bombardment_targets = []
                                self.babayaga.current_target_index = 0
                                
                                path = self.pathfinder.find_path(
                                    self.babayaga.position,
                                    self.babayaga.base_position,
                                    avoid_fire=False
                                )
                                if path:
                                    self.babayaga.set_path(path)
                            else:
                                # SÍ hay fuego - SOLTAR BOMBA
                                print(f"💧💥 Baba Yaga bombardeando punto {self.babayaga.current_target_index + 1}/{len(self.babayaga.bombardment_targets)}")
                                drop_result = self.babayaga.drop_retardant(fire_grid, fuego_simulator)
                            
                                if drop_result['success']:
                                    print(f"   ✅ Retardante aplicado ({drop_result['cells_affected']} celdas)")
                                    print(f"   💧 Retardante restante: {self.babayaga.retardant_level:.0f}/{self.babayaga.retardant_capacity}L")
                                    
                                    # Incrementar índice (punto completado)
                                    self.babayaga.current_target_index += 1
                                    
                                    # Verificar si se quedó sin retardante DESPUÉS de incrementar
                                    if self.babayaga.retardant_level <= 0:
                                        print(f"⚠️  Baba Yaga SIN RETARDANTE - Suspendiendo misión")
                                        print(f"   Progreso: {self.babayaga.current_target_index}/{len(self.babayaga.bombardment_targets)} puntos bombardeados")
                                        print(f"   Puntos pendientes: {len(self.babayaga.bombardment_targets) - self.babayaga.current_target_index}")
                                        
                                        # NO BORRAR bombardment_targets - solo marcar estado
                                        self.babayaga.state = DroneBabaYaga.STATE_RETURNING
                                        
                                        path = self.pathfinder.find_path(
                                            self.babayaga.position,
                                            self.babayaga.base_position,
                                            avoid_fire=False
                                        )
                                        if path:
                                            self.babayaga.set_path(path)
                                        # Salir - no continuar al siguiente punto
                                        
                                    elif self.babayaga.current_target_index < len(self.babayaga.bombardment_targets):
                                        # SÍ hay retardante Y hay más puntos - ir al siguiente
                                        next_target = self.babayaga.bombardment_targets[self.babayaga.current_target_index]
                                        
                                        path = self.pathfinder.find_path(
                                            self.babayaga.position,
                                            next_target,
                                            avoid_fire=True
                                        )
                                        
                                        if path:
                                            self.babayaga.set_path(path)
                                            self.babayaga.target = next_target
                                        else:
                                            # Sin ruta, saltar al siguiente
                                            self.babayaga.current_target_index += 1
                                    else:
                                        # CIRCUITO COMPLETADO - Volver a base
                                        print(f"✅ Baba Yaga: Contención completada, regresando a base")
                                        self.babayaga.state = DroneBabaYaga.STATE_RETURNING
                                        self.babayaga.bombardment_targets = []
                                        self.babayaga.current_target_index = 0
                                        
                                        path = self.pathfinder.find_path(
                                            self.babayaga.position,
                                            self.babayaga.base_position,
                                            avoid_fire=False
                                        )
                                        if path:
                                            self.babayaga.set_path(path)
                    
                    elif self.babayaga.state == DroneBabaYaga.STATE_RETURNING:
                        # Llegó a base - RELLENAR
                        print(f"💧 Baba Yaga repostando en base...")
                        self.babayaga.refill()
                        
                        # Verificar si hay misión pendiente
                        if (self.babayaga.bombardment_targets and 
                            self.babayaga.current_target_index < len(self.babayaga.bombardment_targets)):
                            
                            pending = len(self.babayaga.bombardment_targets) - self.babayaga.current_target_index
                            print(f"🔄 Baba Yaga: Reanudando misión ({pending} puntos pendientes)")
                            
                            # Ir al siguiente punto pendiente
                            next_target = self.babayaga.bombardment_targets[self.babayaga.current_target_index]
                            
                            path = self.pathfinder.find_path(
                                self.babayaga.position,
                                next_target,
                                avoid_fire=True
                            )
                            
                            if path:
                                self.babayaga.set_path(path)
                                self.babayaga.state = DroneBabaYaga.STATE_MOVING_TO_TARGET
                                self.babayaga.target = next_target
                                # NO borrar path - acaba de crearlo
                            else:
                                # Sin ruta, misión abortada
                                print(f"⚠️  No se pudo calcular ruta al punto pendiente")
                                self.babayaga.state = DroneBabaYaga.STATE_IDLE
                                self.babayaga.bombardment_targets = []
                                self.babayaga.current_target_index = 0
                                self.babayaga.path = []
                        else:
                            # No hay misión pendiente, idle
                            print(f"✅ Baba Yaga listo (sin misión pendiente)")
                            self.babayaga.state = DroneBabaYaga.STATE_IDLE
                            self.babayaga.bombardment_targets = []
                            self.babayaga.current_target_index = 0
                            self.babayaga.path = []
        
        # Recopilar estados
        drone_states = []
        
        for recon in self.recon_drones:
            drone_states.append(recon.get_state_data())
        
        if self.babayaga:
            drone_states.append(self.babayaga.get_state_data())
        
        return drone_states, new_alerts
    
    def _assign_patrol_recon(self, recon: DroneRecon):
        """
        Asignar columna vertical a cada dron
        
        Sistema REALISTA:
        - 1 dron por columna
        - Dron 0 → Columna 0, Dron 1 → Columna 1, etc.
        - Patrulla: abajo → arriba → abajo (loop)
        """
        if not self.column_waypoints:
            return
        
        # Cada dron tiene SU columna (sin módulo)
        # IMPORTANTE: IDs van de 1-8, columnas de 0-7
        column_idx = recon.id - 1  # Convertir ID a índice
        
        if column_idx >= len(self.column_waypoints):
            # Más drones que columnas - asignar a última columna
            column_idx = len(self.column_waypoints) - 1
        
        column = self.column_waypoints[column_idx]
        
        # Waypoints de su columna
        column_path = column['path']
        
        # Alternar dirección: abajo→arriba, arriba→abajo
        if recon.waypoints_visited % 2 == 0:
            # Ir arriba
            target = column_path[1]
        else:
            # Volver abajo
            target = column_path[0]
        
        # IMPORTANTE: Convertir posición decimal a enteros para pathfinding
        current_pos = recon.position
        start_pos = (int(round(current_pos[0])), int(round(current_pos[1])))
        
        # Calcular ruta con A*
        path = self.pathfinder.find_path(start_pos, target, avoid_fire=False)
        
        if path:
            recon.set_path(path)
            recon.waypoints_visited += 1
            direction = "⬆️ ARRIBA" if recon.waypoints_visited % 2 == 1 else "⬇️ ABAJO"
            print(f"🔍 Recon {recon.id} [Col {column_idx}] → {direction} {target}")
        else:
            # Sin ruta - evitar recursión infinita
            # Incrementar y esperar al siguiente frame
            recon.waypoints_visited += 1
            print(f"⚠️  Recon {recon.id}: Sin ruta a {target}, esperando siguiente frame")
    
    def _send_babayaga_containment(self, perimeter_points: List[Tuple[int, int]], monitoring_drone_id: int):
        """
        Enviar Baba Yaga a CIRCUITO de contención
        Bombardea el PERÍMETRO del fuego para evitar expansión
        """
        if not self.babayaga or self.babayaga.retardant_level <= 0:
            print(f"💧 Baba Yaga no disponible (retardante: {self.babayaga.retardant_level if self.babayaga else 0}L)")
            return
        
        if not perimeter_points:
            print(f"⚠️  No hay puntos de perímetro para bombardear")
            return
        
        print(f"💧🚁 Baba Yaga desplegado en MISIÓN DE CONTENCIÓN")
        print(f"   Posición actual Baba Yaga: {self.babayaga.position}")
        print(f"   Puntos de bombardeo: {len(perimeter_points)}")
        print(f"   Primer objetivo: {perimeter_points[0]}")
        print(f"   Dron coordinador: Recon {monitoring_drone_id}")
        
        # Guardar lista de bombardeo
        self.babayaga.bombardment_targets = perimeter_points.copy()
        self.babayaga.current_target_index = 0
        
        # Ir al primer punto
        first_target = perimeter_points[0]
        path = self.pathfinder.find_path(
            self.babayaga.position,
            first_target,
            avoid_fire=True  # Evitar atravesar fuego
        )
        
        if path:
            self.babayaga.set_path(path)
            self.babayaga.state = DroneBabaYaga.STATE_MOVING_TO_TARGET
            self.babayaga.target = first_target
        else:
            print(f"⚠️  Baba Yaga: No se pudo calcular ruta al perímetro")
    
    def _send_babayaga_to_fire(self, fire_position: Tuple[int, int]):
        """Enviar Baba Yaga a fuego detectado"""
        if not self.babayaga or self.babayaga.retardant_level <= 0:
            return
        
        print(f"💧🚁 Desplegando Baba Yaga a {fire_position}")
        
        path = self.pathfinder.find_path(
            self.babayaga.position,
            fire_position,
            avoid_fire=True
        )
        
        if path:
            smoothed = self.pathfinder.smooth_path(path)
            self.babayaga.set_path(smoothed)
            self.babayaga.state = DroneBabaYaga.STATE_MOVING_TO_TARGET
            print(f"   Ruta calculada: {len(smoothed)} waypoints")
        else:
            print(f"   ⚠️ No se encontró ruta")
    
    def get_fleet_stats(self) -> Dict:
        """Obtener estadísticas de la flota"""
        recon_detections = sum(r.fires_detected for r in self.recon_drones)
        
        stats = {
            'total_recon': len(self.recon_drones),
            'total_detections': recon_detections,
            'babayaga_drops': self.babayaga.drops_made if self.babayaga else 0,
            'babayaga_retardant': self.babayaga.retardant_level if self.babayaga else 0,
            'babayaga_state': self.babayaga.state if self.babayaga else 'none'
        }
        
        return stats


# ===== TEST =====
if __name__ == "__main__":
    print("\n🚁 TEST DRONE MANAGER - RECON + BABA YAGA\n")
    
    import numpy as np
    
    # Bounds de prueba
    bounds = {
        'north': 42.62,
        'south': 42.58,
        'east': -8.92,
        'west': -8.96
    }
    
    # Crear manager
    manager = DroneManager(bounds, grid_size=20)
    
    # Simular fuego
    fire_grid = np.zeros((20, 20))
    fire_grid[15, 15] = 150.0  # Fuego intenso
    
    manager.update_fire_grid(fire_grid)
    
    # Simular 20 steps
    for step in range(20):
        print(f"\n--- Step {step + 1} ---")
        states, alerts = manager.update_drones(fire_grid)
        
        # Mostrar alertas
        if alerts:
            for alert in alerts:
                print(f"🚨 ALERTA: Dron {alert['drone_id']} detectó fuego")
                print(f"   Posición: {alert['position']}")
                print(f"   Intensidad: {alert['intensity']}")
                print(f"   Riesgo: {alert['risk_level']}")
        
        # Mostrar Baba Yaga
        if manager.babayaga:
            print(f"💧 Baba Yaga: {manager.babayaga.state} @ {manager.babayaga.position}")
    
    # Stats
    stats = manager.get_fleet_stats()
    print(f"\n📊 Stats: {stats}")

