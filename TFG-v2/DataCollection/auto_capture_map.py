"""
AUTO-CAPTURE MAP - CAPTURA AUTOMÁTICA DE TERRENOS
==================================================
Captura screenshots automáticos de zonas aleatorias de Galicia
desde el mapa IGN para crear dataset real

Funcionalidades:
- Navega a coordenadas aleatorias de Galicia
- Captura screenshots del mapa
- Guarda metadata (lat, lon, zoom, timestamp)
- Control de navegador automatizado

Autor: TFG Drones
"""

import time
import json
import random
from datetime import datetime
from pathlib import Path
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from PIL import Image
import io


class MapAutoCapturer:
    """
    Capturador automático de imágenes del mapa
    """
    
    # Bounds de Galicia
    GALICIA_BOUNDS = {
        'north': 43.79,
        'south': 41.82,
        'east': -6.73,
        'west': -9.30
    }
    
    # Zooms útiles
    ZOOMS = [14, 15, 16, 17]
    
    def __init__(self, output_dir='dataset_real/sin_etiquetar', 
                 map_url='http://localhost:5000'):
        """
        Inicializar capturador
        
        Args:
            output_dir: Directorio de salida
            map_url: URL del mapa local
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.map_url = map_url
        self.driver = None
        
        # Metadata de capturas
        self.captures_metadata = []
        
        print("📸 Auto-Capturer inicializado")
        print(f"   Output: {self.output_dir}")
        print(f"   Mapa: {map_url}")
    
    def setup_browser(self, headless=False):
        """
        Configurar navegador Chrome
        
        Args:
            headless: Si True, navegador invisible
        """
        print("\n🌐 Configurando navegador...")
        
        options = webdriver.ChromeOptions()
        
        if headless:
            options.add_argument('--headless')
        
        options.add_argument('--window-size=1920,1080')
        options.add_argument('--disable-gpu')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        
        self.driver = webdriver.Chrome(options=options)
        
        print("✅ Navegador configurado")
    
    def load_map(self):
        """
        Cargar el mapa
        """
        print(f"\n🗺️ Cargando mapa: {self.map_url}")
        
        self.driver.get(self.map_url)
        
        # Esperar a que cargue el mapa
        try:
            WebDriverWait(self.driver, 10).until(
                EC.presence_of_element_located((By.ID, "map"))
            )
            print("✅ Mapa cargado")
            
            # Esperar un poco más para tiles
            time.sleep(3)
            
        except Exception as e:
            print(f"❌ Error cargando mapa: {e}")
            raise
    
    def navigate_to_random_location(self):
        """
        Navegar a una ubicación aleatoria de Galicia
        
        Returns:
            (lat, lon, zoom)
        """
        # Generar coordenadas aleatorias dentro de Galicia
        lat = random.uniform(self.GALICIA_BOUNDS['south'], 
                           self.GALICIA_BOUNDS['north'])
        lon = random.uniform(self.GALICIA_BOUNDS['west'], 
                           self.GALICIA_BOUNDS['east'])
        zoom = random.choice(self.ZOOMS)
        
        print(f"\n📍 Navegando a: {lat:.4f}, {lon:.4f} (zoom {zoom})")
        
        # Ejecutar JavaScript para mover el mapa
        script = f"""
        if (window.mapaAPI) {{
            window.mapaAPI.setCenter({lat}, {lon}, {zoom});
        }}
        """
        
        self.driver.execute_script(script)
        
        # Esperar a que carguen los tiles
        time.sleep(2)
        
        return lat, lon, zoom
    
    def capture_screenshot(self, filename_prefix='capture'):
        """
        Capturar screenshot del mapa
        
        Args:
            filename_prefix: Prefijo del archivo
            
        Returns:
            Path del archivo guardado
        """
        # Generar nombre único
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{filename_prefix}_{timestamp}.png"
        filepath = self.output_dir / filename
        
        # Capturar pantalla completa
        screenshot = self.driver.get_screenshot_as_png()
        
        # Guardar
        with open(filepath, 'wb') as f:
            f.write(screenshot)
        
        print(f"📸 Screenshot guardado: {filename}")
        
        return filepath
    
    def capture_map_element(self, filename_prefix='map'):
        """
        Capturar solo el elemento del mapa (sin UI)
        
        Args:
            filename_prefix: Prefijo del archivo
            
        Returns:
            Path del archivo guardado
        """
        try:
            # Encontrar elemento del mapa
            map_element = self.driver.find_element(By.ID, "map")
            
            # Capturar solo ese elemento
            screenshot = map_element.screenshot_as_png
            
            # Generar nombre
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{filename_prefix}_{timestamp}.png"
            filepath = self.output_dir / filename
            
            # Guardar
            with open(filepath, 'wb') as f:
                f.write(screenshot)
            
            print(f"🗺️ Mapa capturado: {filename}")
            
            return filepath
            
        except Exception as e:
            print(f"⚠️ Error capturando mapa, usando screenshot completo: {e}")
            return self.capture_screenshot(filename_prefix)
    
    def auto_capture_batch(self, num_captures=50, delay=3):
        """
        Capturar batch automático de imágenes
        
        Args:
            num_captures: Número de capturas
            delay: Delay entre capturas (segundos)
        """
        print(f"\n🚀 Iniciando captura automática de {num_captures} imágenes")
        print(f"   Delay: {delay}s entre capturas")
        print("="*60)
        
        for i in range(num_captures):
            print(f"\n📸 Captura {i+1}/{num_captures}")
            
            try:
                # Navegar a ubicación aleatoria
                lat, lon, zoom = self.navigate_to_random_location()
                
                # Capturar
                filepath = self.capture_map_element(f'galicia_{i+1:03d}')
                
                # Guardar metadata
                metadata = {
                    'filename': filepath.name,
                    'lat': lat,
                    'lon': lon,
                    'zoom': zoom,
                    'timestamp': datetime.now().isoformat(),
                    'index': i + 1
                }
                self.captures_metadata.append(metadata)
                
                print(f"✅ Captura {i+1} completada")
                
                # Esperar antes de siguiente
                if i < num_captures - 1:
                    time.sleep(delay)
                
            except Exception as e:
                print(f"❌ Error en captura {i+1}: {e}")
                continue
        
        print("\n" + "="*60)
        print(f"✅ Batch completado: {len(self.captures_metadata)} imágenes capturadas")
        
        # Guardar metadata
        self.save_metadata()
    
    def save_metadata(self):
        """
        Guardar metadata de todas las capturas
        """
        metadata_file = self.output_dir / 'captures_metadata.json'
        
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.captures_metadata, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Metadata guardada: {metadata_file}")
    
    def close(self):
        """
        Cerrar navegador
        """
        if self.driver:
            self.driver.quit()
            print("\n🔒 Navegador cerrado")


# ===== MAIN =====
if __name__ == "__main__":
    print("\n📸 AUTO-CAPTURE MAP - TFG DRONES\n")
    
    # Configuración
    NUM_CAPTURES = 100  # Número de imágenes a capturar
    DELAY = 2           # Segundos entre capturas
    HEADLESS = False    # Ver navegador (False) o invisible (True)
    
    print("⚙️ CONFIGURACIÓN:")
    print(f"   Capturas: {NUM_CAPTURES}")
    print(f"   Delay: {DELAY}s")
    print(f"   Headless: {HEADLESS}")
    print("\n" + "="*60)
    
    # Crear capturador
    capturer = MapAutoCapturer(
        output_dir='dataset_real/sin_etiquetar',
        map_url='http://localhost:5000'
    )
    
    try:
        # Setup navegador
        capturer.setup_browser(headless=HEADLESS)
        
        # Cargar mapa
        capturer.load_map()
        
        # Capturar batch
        capturer.auto_capture_batch(
            num_captures=NUM_CAPTURES,
            delay=DELAY
        )
        
        print("\n✅ ¡PROCESO COMPLETADO!")
        print(f"   Imágenes: dataset_real/sin_etiquetar/")
        print(f"   Metadata: dataset_real/sin_etiquetar/captures_metadata.json")
        
    except KeyboardInterrupt:
        print("\n⚠️ Proceso interrumpido por el usuario")
        capturer.save_metadata()
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        
    finally:
        capturer.close()
    
    print("\n🎉 ¡Todo listo para etiquetar!")
    print("   Siguiente paso: python label_tool_gui.py")
