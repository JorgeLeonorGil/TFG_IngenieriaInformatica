"""
PATHFINDING - ALGORITMO A*
===========================
Implementación de A* para calcular rutas óptimas de drones
evitando zonas de fuego

Autor: TFG Drones
"""

import heapq
import math
from typing import List, Tuple, Optional, Set


class Node:
    """
    Nodo para el algoritmo A*
    """
    def __init__(self, position: Tuple[int, int], parent=None):
        self.position = position
        self.parent = parent
        
        self.g = 0  # Coste desde inicio
        self.h = 0  # Heurística hasta objetivo
        self.f = 0  # Coste total (g + h)
    
    def __eq__(self, other):
        return self.position == other.position
    
    def __lt__(self, other):
        return self.f < other.f
    
    def __hash__(self):
        return hash(self.position)


class Pathfinding:
    """
    Sistema de pathfinding con A*
    """
    
    def __init__(self, grid_size: int = 50):
        """
        Inicializar pathfinding
        
        Args:
            grid_size: Tamaño del grid (NxN)
        """
        self.grid_size = grid_size
        
        # Grid de obstáculos (fuego = obstáculo)
        self.obstacles = set()
        
        # Coste de atravesar fuego (muy alto)
        self.fire_cost = 100
        
        print(f"🧠 Pathfinding A* inicializado (grid {grid_size}x{grid_size})")
    
    def set_fire_grid(self, fire_grid):
        """
        Actualizar grid de fuego como obstáculos
        
        Args:
            fire_grid: Matriz NxN con intensidad de fuego
        """
        self.obstacles.clear()
        
        # Marcar celdas con fuego como obstáculos
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if fire_grid[i, j] > 10:  # Umbral de fuego
                    self.obstacles.add((i, j))
    
    def heuristic(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> float:
        """
        Heurística: Distancia euclidiana
        """
        dx = pos1[0] - pos2[0]
        dy = pos1[1] - pos2[1]
        return math.sqrt(dx * dx + dy * dy)
    
    def get_neighbors(self, position: Tuple[int, int]) -> List[Tuple[int, int]]:
        """
        Obtener vecinos válidos (8 direcciones)
        """
        i, j = position
        neighbors = []
        
        # 8 direcciones (incluye diagonales)
        directions = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1)
        ]
        
        for di, dj in directions:
            ni, nj = i + di, j + dj
            
            # Verificar límites
            if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                neighbors.append((ni, nj))
        
        return neighbors
    
    def find_path(self, start: Tuple[int, int], goal: Tuple[int, int],
                  avoid_fire: bool = True) -> Optional[List[Tuple[int, int]]]:
        """
        Encontrar ruta óptima de start a goal usando A*
        
        Args:
            start: Posición inicial (i, j)
            goal: Posición objetivo (i, j)
            avoid_fire: Si True, evita zonas de fuego
            
        Returns:
            Lista de posiciones [(i, j), ...] o None si no hay ruta
        """
        # Verificar que start y goal son válidos
        if not (0 <= start[0] < self.grid_size and 0 <= start[1] < self.grid_size):
            return None
        if not (0 <= goal[0] < self.grid_size and 0 <= goal[1] < self.grid_size):
            return None
        
        # Inicializar
        start_node = Node(start)
        goal_node = Node(goal)
        
        open_list = []
        heapq.heappush(open_list, start_node)
        
        closed_set = set()
        open_dict = {start: start_node}
        
        # A* loop
        while open_list:
            # Nodo con menor f
            current = heapq.heappop(open_list)
            
            if current.position in open_dict:
                del open_dict[current.position]
            
            closed_set.add(current.position)
            
            # ¿Llegamos al objetivo?
            if current.position == goal:
                path = []
                while current:
                    path.append(current.position)
                    current = current.parent
                return path[::-1]  # Invertir
            
            # Explorar vecinos
            for neighbor_pos in self.get_neighbors(current.position):
                # Si ya está cerrado, skip
                if neighbor_pos in closed_set:
                    continue
                
                # Calcular coste
                move_cost = 1.0
                
                # Diagonal cuesta más
                if neighbor_pos[0] != current.position[0] and neighbor_pos[1] != current.position[1]:
                    move_cost = 1.414  # √2
                
                # Si hay fuego, coste muy alto (pero no infinito)
                if avoid_fire and neighbor_pos in self.obstacles:
                    move_cost *= self.fire_cost
                
                g = current.g + move_cost
                h = self.heuristic(neighbor_pos, goal)
                f = g + h
                
                # ¿Ya está en open?
                if neighbor_pos in open_dict:
                    neighbor_node = open_dict[neighbor_pos]
                    if g < neighbor_node.g:
                        # Mejor ruta encontrada
                        neighbor_node.g = g
                        neighbor_node.f = f
                        neighbor_node.parent = current
                        heapq.heapify(open_list)
                else:
                    # Nuevo nodo
                    neighbor_node = Node(neighbor_pos, current)
                    neighbor_node.g = g
                    neighbor_node.h = h
                    neighbor_node.f = f
                    
                    heapq.heappush(open_list, neighbor_node)
                    open_dict[neighbor_pos] = neighbor_node
        
        # No hay ruta
        return None
    
    def smooth_path(self, path: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        Suavizar ruta eliminando puntos innecesarios
        
        Args:
            path: Ruta original
            
        Returns:
            Ruta suavizada
        """
        if len(path) <= 2:
            return path
        
        smoothed = [path[0]]
        
        i = 0
        while i < len(path) - 1:
            # Intentar línea directa al punto más lejano posible
            for j in range(len(path) - 1, i, -1):
                if self._has_line_of_sight(path[i], path[j]):
                    smoothed.append(path[j])
                    i = j
                    break
            else:
                i += 1
        
        return smoothed
    
    def _has_line_of_sight(self, p1: Tuple[int, int], p2: Tuple[int, int]) -> bool:
        """
        Verificar si hay línea de visión directa entre dos puntos
        (sin obstáculos en medio)
        """
        x0, y0 = p1
        x1, y1 = p2
        
        # Bresenham's line algorithm
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        
        err = dx - dy
        
        x, y = x0, y0
        
        while True:
            # Si hay obstáculo, no hay línea de visión
            if (x, y) in self.obstacles:
                return False
            
            if x == x1 and y == y1:
                break
            
            e2 = 2 * err
            
            if e2 > -dy:
                err -= dy
                x += sx
            
            if e2 < dx:
                err += dx
                y += sy
        
        return True


# ===== TEST =====
if __name__ == "__main__":
    print("\n🧠 TEST PATHFINDING A*\n")
    
    import numpy as np
    
    # Crear pathfinder
    pf = Pathfinding(grid_size=20)
    
    # Crear grid de fuego simulado
    fire_grid = np.zeros((20, 20))
    fire_grid[8:12, 8:12] = 100  # Obstáculo de fuego en el centro
    
    pf.set_fire_grid(fire_grid)
    
    # Buscar ruta
    start = (2, 2)
    goal = (17, 17)
    
    print(f"Buscando ruta de {start} a {goal}...")
    path = pf.find_path(start, goal)
    
    if path:
        print(f"✅ Ruta encontrada: {len(path)} pasos")
        print(f"   Inicio: {path[0]}")
        print(f"   Fin: {path[-1]}")
        
        # Suavizar
        smoothed = pf.smooth_path(path)
        print(f"   Suavizada: {len(smoothed)} waypoints")
    else:
        print("❌ No se encontró ruta")
