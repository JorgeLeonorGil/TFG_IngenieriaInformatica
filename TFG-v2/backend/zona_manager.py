"""
ZONA MANAGER - Gestión de Zonas de Patrullaje
==============================================
Procesa, valida y almacena zonas seleccionadas desde el frontend

Autor: TFG Drones
"""

import json
import os
from datetime import datetime
from typing import Dict, Optional, List
import config


class ZonaManager:
    """
    Gestor de zonas de patrullaje
    
    Funcionalidades:
    - Recibir zona del frontend
    - Validar datos
    - Calcular estadísticas
    - Guardar/cargar zona
    - Preparar para ML
    """
    
    def __init__(self):
        self.zona_actual = None
        self.historial_zonas = []
        
        # Cargar zona guardada si existe
        self._cargar_zona()
        
        print("✅ ZonaManager inicializado")
    
    def procesar_zona(self, zona_data: Dict) -> Dict:
        """
        Procesar zona recibida del frontend
        
        Args:
            zona_data: Datos de la zona desde JS
            
        Returns:
            Zona procesada con estadísticas
        """
        print(f"\n📍 Procesando nueva zona...")
        print(f"   Tipo: {zona_data.get('tipo', 'desconocido')}")
        print(f"   Área: {zona_data.get('area_km2', 0):.3f} km²")
        
        # Validar datos
        if not self._validar_zona(zona_data):
            raise ValueError("Datos de zona inválidos")
        
        # Añadir metadatos
        zona_procesada = {
            **zona_data,
            'timestamp': datetime.now().isoformat(),
            'id': self._generar_id_zona(),
            'estado': 'activa'
        }
        
        # Calcular estadísticas adicionales
        zona_procesada['estadisticas'] = self._calcular_estadisticas(zona_procesada)
        
        # Guardar como zona actual
        self.zona_actual = zona_procesada
        self.historial_zonas.append(zona_procesada)
        
        # Persistir
        self._guardar_zona()
        
        print(f"✅ Zona procesada y guardada (ID: {zona_procesada['id']})")
        
        return zona_procesada
    
    def _validar_zona(self, zona_data: Dict) -> bool:
        """
        Validar que los datos de zona sean correctos
        """
        # Campos obligatorios
        campos_requeridos = ['tipo', 'bounds', 'center', 'area_km2']
        
        for campo in campos_requeridos:
            if campo not in zona_data:
                print(f"❌ Falta campo requerido: {campo}")
                return False
        
        # Validar tipo
        if zona_data['tipo'] not in ['rectangulo', 'poligono']:
            print(f"❌ Tipo inválido: {zona_data['tipo']}")
            return False
        
        # Validar área mínima
        if zona_data['area_km2'] < 0.001:
            print(f"❌ Área muy pequeña: {zona_data['area_km2']} km²")
            return False
        
        # Validar bounds
        bounds = zona_data['bounds']
        if not all(k in bounds for k in ['north', 'south', 'east', 'west']):
            print("❌ Bounds incompletos")
            return False
        
        # Validar que las coordenadas tengan sentido
        if bounds['north'] <= bounds['south']:
            print("❌ North debe ser > South")
            return False
        
        if bounds['east'] <= bounds['west']:
            print("❌ East debe ser > West")
            return False
        
        print("✅ Zona validada correctamente")
        return True
    
    def _calcular_estadisticas(self, zona: Dict) -> Dict:
        """
        Calcular estadísticas de la zona
        """
        stats = {
            'perimetro_aprox_km': self._calcular_perimetro(zona),
            'forma': 'irregular' if zona['tipo'] == 'poligono' else 'rectangular',
            'num_puntos': len(zona.get('puntos', [])) if zona['tipo'] == 'poligono' else 4
        }
        
        # Clasificación por tamaño
        area = zona['area_km2']
        if area < 1:
            stats['clasificacion_tamaño'] = 'pequeña'
        elif area < 10:
            stats['clasificacion_tamaño'] = 'mediana'
        elif area < 50:
            stats['clasificacion_tamaño'] = 'grande'
        else:
            stats['clasificacion_tamaño'] = 'muy_grande'
        
        return stats
    
    def _calcular_perimetro(self, zona: Dict) -> float:
        """
        Calcular perímetro aproximado en km
        """
        if zona['tipo'] == 'rectangulo':
            # Perímetro de rectángulo
            ancho = zona.get('ancho_km', 0)
            alto = zona.get('alto_km', 0)
            return 2 * (ancho + alto)
        else:
            # Aproximación para polígono
            # Usar fórmula simple basada en área
            area = zona['area_km2']
            return 4 * (area ** 0.5)  # Aproximación
    
    def _generar_id_zona(self) -> str:
        """
        Generar ID único para la zona
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        return f"zona_{timestamp}"
    
    def _guardar_zona(self):
        """
        Guardar zona actual en archivo JSON
        """
        if self.zona_actual:
            try:
                with open(config.ZONA_FILE, 'w', encoding='utf-8') as f:
                    json.dump(self.zona_actual, f, indent=2, ensure_ascii=False)
                print(f"💾 Zona guardada en {config.ZONA_FILE}")
            except Exception as e:
                print(f"❌ Error guardando zona: {e}")
    
    def _cargar_zona(self):
        """
        Cargar zona guardada (si existe)
        """
        if os.path.exists(config.ZONA_FILE):
            try:
                with open(config.ZONA_FILE, 'r', encoding='utf-8') as f:
                    self.zona_actual = json.load(f)
                print(f"📂 Zona cargada desde archivo")
                print(f"   ID: {self.zona_actual.get('id', 'N/A')}")
                print(f"   Área: {self.zona_actual.get('area_km2', 0):.3f} km²")
            except Exception as e:
                print(f"⚠️  Error cargando zona: {e}")
    
    def get_zona_actual(self) -> Optional[Dict]:
        """
        Obtener zona actual
        """
        return self.zona_actual
    
    def limpiar_zona(self):
        """
        Limpiar zona actual
        """
        self.zona_actual = None
        if os.path.exists(config.ZONA_FILE):
            os.remove(config.ZONA_FILE)
        print("🗑️  Zona limpiada")
    
    def exportar_para_ml(self) -> Optional[Dict]:
        """
        Exportar zona en formato preparado para ML
        
        Returns:
            Datos listos para modelo de ML
        """
        if not self.zona_actual:
            return None
        
        # Formato para CNN de detección de terreno
        ml_data = {
            'bounds': self.zona_actual['bounds'],
            'center': self.zona_actual['center'],
            'area_km2': self.zona_actual['area_km2'],
            'grid_resolution': 50,  # Para futuro: resolución del grid
            'puntos': self.zona_actual.get('puntos', [])
        }
        
        print("🧠 Datos preparados para ML")
        return ml_data
    
    def get_estadisticas_completas(self) -> Dict:
        """
        Obtener todas las estadísticas
        """
        if not self.zona_actual:
            return {'mensaje': 'No hay zona definida'}
        
        return {
            'zona_actual': self.zona_actual,
            'num_zonas_historial': len(self.historial_zonas),
            'tiempo_desde_creacion': self._tiempo_desde_creacion()
        }
    
    def _tiempo_desde_creacion(self) -> str:
        """
        Calcular tiempo desde que se creó la zona
        """
        if not self.zona_actual or 'timestamp' not in self.zona_actual:
            return 'N/A'
        
        try:
            timestamp = datetime.fromisoformat(self.zona_actual['timestamp'])
            delta = datetime.now() - timestamp
            
            minutos = int(delta.total_seconds() / 60)
            if minutos < 60:
                return f"{minutos} minutos"
            else:
                horas = int(minutos / 60)
                return f"{horas} horas"
        except:
            return 'N/A'


# ===== TEST =====
if __name__ == "__main__":
    print("\n🧪 TEST - ZonaManager\n")
    
    manager = ZonaManager()
    
    # Zona de prueba
    zona_test = {
        'tipo': 'rectangulo',
        'bounds': {
            'north': 42.61,
            'south': 42.59,
            'east': -8.92,
            'west': -8.95
        },
        'center': {
            'lat': 42.60,
            'lon': -8.935
        },
        'area_km2': 5.234,
        'ancho_km': 2.1,
        'alto_km': 2.5
    }
    
    # Procesar
    resultado = manager.procesar_zona(zona_test)
    
    print("\n📊 Resultado:")
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    
    # Exportar para ML
    ml_data = manager.exportar_para_ml()
    print("\n🧠 Datos para ML:")
    print(json.dumps(ml_data, indent=2, ensure_ascii=False))
    
    print("\n✅ Test completado!")
