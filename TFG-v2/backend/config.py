"""
CONFIGURACIÓN GLOBAL - BACKEND
==============================
Parámetros y configuración del servidor backend

Autor: TFG Drones
"""

import os
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, '.env'))

# ===== SERVIDOR =====
HOST = '127.0.0.1'
PORT = 5000
DEBUG = True

# ===== SECRETS (desde .env, nunca hardcodear) =====
SECRET_KEY = os.environ.get('SECRET_KEY')
WEATHER_API_KEY = os.environ.get('WEATHER_API_KEY')

if not SECRET_KEY:
    raise RuntimeError(
        "Falta SECRET_KEY. Copia backend/.env.example a backend/.env "
        "y rellena los valores."
    )

# ===== RUTAS =====
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), 'frontend')
DATA_DIR = os.path.join(BASE_DIR, 'data')

# Crear directorios si no existen
os.makedirs(DATA_DIR, exist_ok=True)

# ===== WEBSOCKET =====
WEBSOCKET_PING_INTERVAL = 20  # segundos
WEBSOCKET_PING_TIMEOUT = 10   # segundos

# ===== ZONA DE PATRULLAJE =====
ZONA_FILE = os.path.join(DATA_DIR, 'zona_actual.json')

# ===== COORDENADAS GALICIA =====
LAT_GALICIA = 42.6017  # Pobra do Caramiñal
LON_GALICIA = -8.9342

# ===== LOGGING =====
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# ===== CORS (si hace falta) =====
CORS_ORIGINS = ['http://localhost:5000', 'http://127.0.0.1:5000']

print("✅ Configuración cargada")
