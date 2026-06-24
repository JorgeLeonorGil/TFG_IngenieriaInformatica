"""
WEATHER SERVICE - SERVICIO METEOROLÓGICO
=========================================
Obtiene datos meteorológicos reales de OpenWeatherMap
con opción de override manual para demos

Datos:
- Temperatura (°C)
- Humedad (%)
- Viento (dirección y velocidad km/h)
- Presión atmosférica
- Clima general

Autor: TFG Drones
"""

import os
import requests
from datetime import datetime, timedelta
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / '.env')


class WeatherService:
    """
    Servicio meteorológico con API real y modo manual
    """

    # Coordenadas por defecto (Pobra do Caramiñal, Galicia)
    DEFAULT_LAT = 42.6017
    DEFAULT_LON = -8.9342

    def __init__(self, api_key=None):
        """
        Inicializar servicio

        Args:
            api_key: API key de OpenWeatherMap (opcional, por defecto lee WEATHER_API_KEY del .env)
        """
        self.api_key = api_key or os.environ.get('WEATHER_API_KEY')
        
        # Datos actuales
        self.temperature = 20.0  # °C
        self.humidity = 50.0     # %
        self.wind_speed = 10.0   # km/h
        self.wind_direction = 45.0  # grados (0=N, 90=E, 180=S, 270=W)
        self.pressure = 1013.0   # hPa
        self.weather_desc = "Despejado"
        
        # Modo
        self.manual_mode = False  # False = API real, True = manual
        
        # Cache
        self.last_update = None
        self.update_interval = timedelta(minutes=10)
        
        print("🌡️ Weather Service inicializado")
        print(f"   Modo: {'Manual' if self.manual_mode else 'API Real'}")
    
    def get_weather_data(self, lat=None, lon=None, force_update=False):
        """
        Obtener datos meteorológicos
        
        Args:
            lat: Latitud (opcional, usa default)
            lon: Longitud (opcional, usa default)
            force_update: Forzar actualización
            
        Returns:
            Dict con datos meteorológicos
        """
        # Si es modo manual, devolver datos actuales
        if self.manual_mode:
            return self._get_current_data()
        
        # Si no ha pasado suficiente tiempo, usar cache
        if not force_update and self.last_update:
            if datetime.now() - self.last_update < self.update_interval:
                print("📦 Usando datos en cache")
                return self._get_current_data()
        
        # Actualizar desde API
        lat = lat or self.DEFAULT_LAT
        lon = lon or self.DEFAULT_LON
        
        try:
            self._fetch_from_api(lat, lon)
        except Exception as e:
            print(f"⚠️ Error obteniendo datos de API: {e}")
            print("   Usando valores por defecto")
        
        return self._get_current_data()
    
    def _fetch_from_api(self, lat, lon):
        """
        Obtener datos de OpenWeatherMap API
        """
        if not self.api_key or self.api_key == "TU_API_KEY_AQUI":
            print("⚠️ API Key no configurada, usando valores por defecto")
            return
        
        url = "https://api.openweathermap.org/data/2.5/weather"
        
        params = {
            'lat': lat,
            'lon': lon,
            'appid': self.api_key,
            'units': 'metric',  # Celsius
            'lang': 'es'
        }
        
        print(f"🌐 Consultando OpenWeatherMap ({lat:.4f}, {lon:.4f})...")
        
        response = requests.get(url, params=params, timeout=5)
        response.raise_for_status()
        
        data = response.json()
        
        # Extraer datos
        self.temperature = data['main']['temp']
        self.humidity = data['main']['humidity']
        self.pressure = data['main']['pressure']
        self.wind_speed = data['wind']['speed'] * 3.6  # m/s a km/h
        self.wind_direction = data['wind'].get('deg', 0)
        self.weather_desc = data['weather'][0]['description'].capitalize()
        
        self.last_update = datetime.now()
        
        print(f"✅ Datos actualizados:")
        print(f"   Temperatura: {self.temperature:.1f}°C")
        print(f"   Humedad: {self.humidity:.0f}%")
        print(f"   Viento: {self.wind_speed:.1f} km/h ({self._degrees_to_cardinal(self.wind_direction)})")
        print(f"   Clima: {self.weather_desc}")
    
    def _get_current_data(self):
        """
        Obtener datos actuales como diccionario
        """
        return {
            'temperature': self.temperature,
            'humidity': self.humidity,
            'wind_speed': self.wind_speed,
            'wind_direction': self.wind_direction,
            'wind_cardinal': self._degrees_to_cardinal(self.wind_direction),
            'pressure': self.pressure,
            'weather_description': self.weather_desc,
            'manual_mode': self.manual_mode,
            'last_update': self.last_update.isoformat() if self.last_update else None
        }
    
    def set_manual_data(self, temperature=None, humidity=None, 
                       wind_speed=None, wind_direction=None):
        """
        Establecer datos manualmente
        
        Args:
            temperature: Temperatura en °C
            humidity: Humedad relativa en %
            wind_speed: Velocidad del viento en km/h
            wind_direction: Dirección del viento en grados
        """
        self.manual_mode = True
        
        if temperature is not None:
            self.temperature = float(temperature)
        if humidity is not None:
            self.humidity = float(humidity)
        if wind_speed is not None:
            self.wind_speed = float(wind_speed)
        if wind_direction is not None:
            self.wind_direction = float(wind_direction)
        
        print("🔧 Modo manual activado:")
        print(f"   Temperatura: {self.temperature:.1f}°C")
        print(f"   Humedad: {self.humidity:.0f}%")
        print(f"   Viento: {self.wind_speed:.1f} km/h ({self._degrees_to_cardinal(self.wind_direction)})")
    
    def enable_api_mode(self):
        """
        Volver a modo API real
        """
        self.manual_mode = False
        self.last_update = None  # Forzar actualización
        print("🌐 Modo API activado")
    
    def _degrees_to_cardinal(self, degrees):
        """
        Convertir grados a dirección cardinal
        """
        directions = ['N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO']
        index = round(degrees / 45) % 8
        return directions[index]
    
    def calculate_fire_factors(self):
        """
        Calcular factores que afectan la propagación del fuego
        
        Returns:
            Dict con factores multiplicadores
        """
        # Factor temperatura (óptimo 20°C, aumenta con calor)
        # Rango: 0.7 (10°C) a 1.5 (40°C)
        temp_factor = 0.5 + (self.temperature - 10) * 0.025
        temp_factor = max(0.5, min(2.0, temp_factor))
        
        # Factor humedad (alta humedad reduce fuego)
        # Rango: 0.4 (100%) a 1.2 (0%)
        humidity_factor = 1.2 - (self.humidity / 100) * 0.8
        humidity_factor = max(0.3, min(1.2, humidity_factor))
        
        # Factor viento (más viento = más rápido)
        # Rango: 1.0 (0 km/h) a 2.0 (50+ km/h)
        wind_factor = 1.0 + min(self.wind_speed / 50, 1.0)
        
        # Factor combinado
        combined_factor = temp_factor * humidity_factor * wind_factor
        
        return {
            'temperature_factor': temp_factor,
            'humidity_factor': humidity_factor,
            'wind_factor': wind_factor,
            'combined_factor': combined_factor,
            'wind_direction_rad': self.wind_direction * 3.14159 / 180  # Para cálculos
        }


# ===== MAIN =====
if __name__ == "__main__":
    print("\n🌡️ WEATHER SERVICE - TFG DRONES\n")
    
    # Crear servicio
    weather = WeatherService()
    
    # Probar modo API
    print("\n📡 PROBANDO MODO API:")
    print("="*60)
    data = weather.get_weather_data()
    print(json.dumps(data, indent=2, ensure_ascii=False))
    
    # Probar modo manual
    print("\n🔧 PROBANDO MODO MANUAL:")
    print("="*60)
    weather.set_manual_data(
        temperature=35.0,
        humidity=25.0,
        wind_speed=30.0,
        wind_direction=90  # Este
    )
    data = weather.get_weather_data()
    print(json.dumps(data, indent=2, ensure_ascii=False))
    
    # Calcular factores de fuego
    print("\n🔥 FACTORES DE PROPAGACIÓN:")
    print("="*60)
    factors = weather.calculate_fire_factors()
    print(f"  Factor temperatura: {factors['temperature_factor']:.2f}x")
    print(f"  Factor humedad:     {factors['humidity_factor']:.2f}x")
    print(f"  Factor viento:      {factors['wind_factor']:.2f}x")
    print(f"  Factor COMBINADO:   {factors['combined_factor']:.2f}x")
    print("="*60)
    
    print("\n✅ Weather Service funcionando correctamente")
    print("\n📝 NOTA: Para usar API real:")
    print("   1. Registrate gratis en https://openweathermap.org/api")
    print("   2. Obtén tu API key")
    print("   3. Pon WEATHER_API_KEY=tu_key en backend/.env")
