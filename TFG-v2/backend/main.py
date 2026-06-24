"""
SERVIDOR PRINCIPAL - BACKEND
============================
Servidor Flask con WebSocket para comunicación tiempo real

Tecnologías:
- Flask: Servidor web
- Flask-SocketIO: WebSockets
- REST API endpoints

Autor: TFG Drones
"""

from flask import Flask, render_template, jsonify, request, send_from_directory
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import json
from datetime import datetime
import os
import eventlet
import numpy as np

# Monkey patch de eventlet (IMPORTANTE: debe ir antes de otros imports)
eventlet.monkey_patch()

# Importar módulos locales
import config
from zona_manager import ZonaManager
from websocket_handler import WebSocketHandler
from fuego_simulator import FuegoSimulator
from weather_service import WeatherService
from drone_manager import DroneManager, DroneRecon


# ===== INICIALIZAR APP =====

app = Flask(__name__, 
            static_folder=config.FRONTEND_DIR,
            template_folder=config.FRONTEND_DIR)

app.config['SECRET_KEY'] = config.SECRET_KEY

# CORS
CORS(app, resources={r"/*": {"origins": "*"}})

# SocketIO
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')

# Managers
zona_manager = ZonaManager()
fuego_sim = None  # Se creará cuando haya zona definida
weather_service = WeatherService(api_key=config.WEATHER_API_KEY)  # Servicio meteorológico
drone_manager = None  # Se creará cuando haya zona definida


print("\n" + "="*60)
print("🚀 SERVIDOR TFG DRONES - INICIANDO")
print("="*60)
print(f"📍 Host: {config.HOST}:{config.PORT}")
print(f"📁 Frontend: {config.FRONTEND_DIR}")
print(f"💾 Data: {config.DATA_DIR}")
print("="*60 + "\n")


# ===== RUTAS WEB =====

@app.route('/')
def index():
    """
    Servir página principal (mapa) SIN CACHÉ
    """
    response = send_from_directory(config.FRONTEND_DIR, 'mapa_web.html')
    
    # Headers anti-caché
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate, public, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    
    return response


@app.route('/health')
def health():
    """
    Health check del servidor
    """
    return jsonify({
        'status': 'ok',
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    })


# ===== API REST =====

@app.route('/api/zona/actual', methods=['GET'])
def get_zona_actual():
    """
    Obtener zona de patrullaje actual
    """
    zona = zona_manager.get_zona_actual()
    
    if zona:
        return jsonify({
            'success': True,
            'data': zona
        })
    else:
        return jsonify({
            'success': False,
            'mensaje': 'No hay zona definida'
        }), 404


@app.route('/api/zona/guardar', methods=['POST'])
def guardar_zona():
    """
    Guardar zona de patrullaje (método REST alternativo)
    """
    try:
        zona_data = request.json
        zona_procesada = zona_manager.procesar_zona(zona_data)
        
        # Notificar a clientes WebSocket
        socketio.emit('nueva_zona_activa', zona_procesada)
        
        return jsonify({
            'success': True,
            'mensaje': 'Zona guardada correctamente',
            'data': zona_procesada
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/zona/limpiar', methods=['DELETE'])
def limpiar_zona():
    """
    Limpiar zona actual
    """
    zona_manager.limpiar_zona()
    
    # Notificar a clientes WebSocket
    socketio.emit('zona_limpiada', {'mensaje': 'Zona limpiada'})
    
    return jsonify({
        'success': True,
        'mensaje': 'Zona limpiada'
    })


@app.route('/api/zona/ml', methods=['GET'])
def zona_para_ml():
    """
    Obtener zona en formato para ML
    """
    ml_data = zona_manager.exportar_para_ml()
    
    if ml_data:
        return jsonify({
            'success': True,
            'data': ml_data
        })
    else:
        return jsonify({
            'success': False,
            'mensaje': 'No hay zona para exportar'
        }), 404


@app.route('/api/estadisticas', methods=['GET'])
def estadisticas():
    """
    Obtener estadísticas generales
    """
    stats = zona_manager.get_estadisticas_completas()
    
    # Añadir stats del fuego si existe
    if fuego_sim:
        stats['fuego'] = fuego_sim.get_estado()
    
    return jsonify({
        'success': True,
        'data': stats
    })


# ===== API FUEGO =====

@app.route('/api/meteorologia', methods=['GET'])
def obtener_meteorologia():
    """
    Obtener datos meteorológicos actuales
    Query params: lat, lon (opcional)
    """
    try:
        # Obtener coordenadas de la query o usar zona actual
        lat = request.args.get('lat', type=float)
        lon = request.args.get('lon', type=float)
        
        # Si no hay coords, usar centro de zona actual
        if lat is None or lon is None:
            zona = zona_manager.get_zona_actual()
            if zona and 'bounds' in zona:
                bounds = zona['bounds']
                lat = (bounds['north'] + bounds['south']) / 2
                lon = (bounds['east'] + bounds['west']) / 2
        
        # Obtener datos
        weather_data = weather_service.get_weather_data(lat, lon)
        factors = weather_service.calculate_fire_factors()
        
        return jsonify({
            'success': True,
            'data': weather_data,
            'factors': factors
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/meteorologia/manual', methods=['POST'])
def establecer_meteorologia_manual():
    """
    Establecer datos meteorológicos manualmente
    Body: {"temperature": 35, "humidity": 25, "wind_speed": 30, "wind_direction": 90}
    """
    try:
        data = request.json
        
        weather_service.set_manual_data(
            temperature=data.get('temperature'),
            humidity=data.get('humidity'),
            wind_speed=data.get('wind_speed'),
            wind_direction=data.get('wind_direction')
        )
        
        # Obtener datos actualizados
        weather_data = weather_service.get_weather_data()
        factors = weather_service.calculate_fire_factors()
        
        return jsonify({
            'success': True,
            'mensaje': 'Meteorología manual establecida',
            'data': weather_data,
            'factors': factors
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/meteorologia/api', methods=['POST'])
def activar_meteorologia_api():
    """
    Volver a modo API real
    """
    try:
        weather_service.enable_api_mode()
        
        # Forzar actualización
        weather_data = weather_service.get_weather_data(force_update=True)
        factors = weather_service.calculate_fire_factors()
        
        return jsonify({
            'success': True,
            'mensaje': 'Modo API activado',
            'data': weather_data,
            'factors': factors
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# ===== API DRONES =====

@app.route('/api/drones', methods=['GET'])
def obtener_drones():
    """
    Obtener estado de todos los drones
    """
    if not drone_manager:
        return jsonify({
            'success': False,
            'error': 'No hay drones desplegados'
        }), 404
    
    return jsonify({
        'success': True,
        'drones': [d.get_state_data() for d in drone_manager.recon_drones] + 
                  ([drone_manager.babayaga.get_state_data()] if drone_manager.babayaga else []),
        'stats': drone_manager.get_fleet_stats()
    })


@app.route('/api/drones/<int:drone_id>', methods=['GET'])
def obtener_dron(drone_id):
    """
    Obtener estado de un dron específico
    """
    if not drone_manager:
        return jsonify({
            'success': False,
            'error': 'No hay drones desplegados'
        }), 404
    
    # Buscar dron
    all_drones = drone_manager.recon_drones + ([drone_manager.babayaga] if drone_manager.babayaga else [])
    for drone in all_drones:
        if drone.id == drone_id:
            return jsonify({
                'success': True,
                'drone': drone.get_state_data()
            })
    
    return jsonify({
        'success': False,
        'error': f'Dron {drone_id} no encontrado'
    }), 404


@app.route('/api/drones/stats', methods=['GET'])
def obtener_stats_drones():
    """
    Obtener estadísticas de la flota
    """
    if not drone_manager:
        return jsonify({
            'success': False,
            'error': 'No hay drones desplegados'
        }), 404
    
    return jsonify({
        'success': True,
        'stats': drone_manager.get_fleet_stats()
    })


@app.route('/api/fuego/iniciar', methods=['POST'])
def iniciar_fuego():
    """
    Iniciar fuego en coordenadas específicas
    Body: {"lat": 42.60, "lon": -8.93, "intensidad": 100}
    """
    global fuego_sim
    
    # Verificar que haya zona
    zona = zona_manager.get_zona_actual()
    if not zona:
        return jsonify({
            'success': False,
            'error': 'No hay zona definida. Define una zona primero.'
        }), 400
    
    # Verificar que haya simulador (debería estar creado al confirmar zona)
    if not fuego_sim:
        return jsonify({
            'success': False,
            'error': 'El terreno aún se está analizando. Espera unos segundos.'
        }), 400
    
    # Obtener coordenadas
    data = request.json
    lat = data.get('lat')
    lon = data.get('lon')
    intensidad = data.get('intensidad', 100.0)
    
    if lat is None or lon is None:
        return jsonify({
            'success': False,
            'error': 'Faltan coordenadas (lat, lon)'
        }), 400
    
    # Iniciar fuego
    exito = fuego_sim.iniciar_fuego(lat, lon, intensidad)
    
    if exito:
        # Notificar a clientes
        socketio.emit('fuego_iniciado', {
            'lat': lat,
            'lon': lon,
            'intensidad': intensidad
        })
        
        return jsonify({
            'success': True,
            'mensaje': 'Fuego iniciado'
        })
    else:
        return jsonify({
            'success': False,
            'error': 'No se pudo iniciar fuego (fuera de zona o terreno no inflamable)'
        }), 400


@app.route('/api/fuego/estado', methods=['GET'])
def estado_fuego():
    """
    Obtener estado actual del fuego
    """
    if not fuego_sim:
        return jsonify({
            'success': False,
            'mensaje': 'No hay simulación activa'
        }), 404
    
    estado = fuego_sim.get_estado()
    
    return jsonify({
        'success': True,
        'data': estado
    })


@app.route('/api/fuego/pausar', methods=['POST'])
def pausar_fuego():
    """
    Pausar simulación de fuego
    """
    if not fuego_sim:
        return jsonify({
            'success': False,
            'error': 'No hay simulación activa'
        }), 404
    
    fuego_sim.pausar()
    
    socketio.emit('fuego_pausado', {})
    
    return jsonify({
        'success': True,
        'mensaje': 'Simulación pausada'
    })


@app.route('/api/fuego/reanudar', methods=['POST'])
def reanudar_fuego():
    """
    Reanudar simulación de fuego
    """
    if not fuego_sim:
        return jsonify({
            'success': False,
            'error': 'No hay simulación activa'
        }), 404
    
    fuego_sim.reanudar()
    
    socketio.emit('fuego_reanudado', {})
    
    return jsonify({
        'success': True,
        'mensaje': 'Simulación reanudada'
    })


@app.route('/api/fuego/reset', methods=['POST'])
def reset_fuego():
    """
    Resetear simulación de fuego
    """
    global fuego_sim
    
    if fuego_sim:
        fuego_sim.reset()
        
        socketio.emit('fuego_reset', {})
        
        return jsonify({
            'success': True,
            'mensaje': 'Simulación reseteada'
        })
    else:
        return jsonify({
            'success': False,
            'error': 'No hay simulación activa'
        }), 404


# ===== WEBSOCKET EVENTS =====

@socketio.on('connect')
def handle_connect():
    """
    Cliente conectado vía WebSocket
    """
    print(f"🔌 Cliente WebSocket conectado: {request.sid}")
    
    # Enviar zona actual si existe
    zona_actual = zona_manager.get_zona_actual()
    if zona_actual:
        emit('zona_actual', {
            'data': zona_actual
        })
    
    emit('conexion_ok', {
        'mensaje': 'Conectado al servidor',
        'timestamp': datetime.now().isoformat()
    })


@socketio.on('disconnect')
def handle_disconnect():
    """
    Cliente desconectado
    """
    print(f"🔌 Cliente WebSocket desconectado: {request.sid}")


@socketio.on('zona_seleccionada')
def handle_zona_seleccionada(data):
    """
    Zona seleccionada (temporal, no confirmada aún)
    """
    print(f"📍 Zona temporal recibida de {request.sid}")
    zona_data = data.get('data', {})
    print(f"   Área: {zona_data.get('area_km2', 0):.3f} km²")
    
    emit('zona_recibida', {
        'mensaje': 'Zona temporal recibida'
    })


@socketio.on('zona_confirmada')
def handle_zona_confirmada(data):
    """
    Zona confirmada por el usuario
    """
    print(f"✅ Zona CONFIRMADA por {request.sid}")
    
    try:
        zona_data = data.get('data', {})
        zona_procesada = zona_manager.procesar_zona(zona_data)
        
        # ===== ACTUALIZAR METEOROLOGÍA =====
        print(f"🌡️ Actualizando datos meteorológicos...")
        
        # Obtener centro de la zona
        bounds = zona_procesada['bounds']
        lat = (bounds['north'] + bounds['south']) / 2
        lon = (bounds['east'] + bounds['west']) / 2
        
        # Actualizar meteorología
        weather_data = weather_service.get_weather_data(lat, lon, force_update=True)
        
        print(f"   Temperatura: {weather_data['temperature']:.1f}°C")
        print(f"   Humedad: {weather_data['humidity']:.0f}%")
        print(f"   Viento: {weather_data['wind_speed']:.1f} km/h ({weather_data['wind_cardinal']})")
        
        # Enviar datos meteorológicos al cliente
        socketio.emit('meteorologia_actualizada', {
            'data': weather_data,
            'factors': weather_service.calculate_fire_factors()
        })
        
        # Responder al que la confirmó
        emit('zona_confirmada_ok', {
            'mensaje': 'Zona guardada correctamente',
            'data': zona_procesada
        })
        
        # Broadcast a todos
        emit('nueva_zona_activa', {
            'data': zona_procesada
        })
        
        print(f"✅ Zona guardada y notificada a todos los clientes")
        
        # ===== INICIAR ANÁLISIS DE TERRENO =====
        print(f"🔬 Iniciando análisis de terreno...")
        
        # Notificar inicio de análisis
        socketio.emit('analisis_iniciado', {
            'mensaje': 'Analizando terreno de la zona...'
        })
        
        # Crear simulador con análisis real en background
        eventlet.spawn(analizar_terreno_async, zona_procesada)
    
    except Exception as e:
        print(f"❌ Error procesando zona: {e}")
        emit('error', {
            'mensaje': f'Error: {str(e)}'
        })


def analizar_terreno_async(zona_procesada):
    """
    Generar terreno de forma asíncrona
    """
    global fuego_sim
    
    try:
        # Paso 1: Iniciando
        socketio.emit('analisis_progreso', {
            'progreso': 25,
            'mensaje': 'Generando terreno...'
        })
        socketio.sleep(0.2)
        
        # Paso 2: Generando
        socketio.emit('analisis_progreso', {
            'progreso': 50,
            'mensaje': 'Creando bosques, carreteras y cortafuegos...'
        })
        
        # Crear simulador con terreno PROCEDURAL (más fiable)
        # Tiene TODO: bosques, carreteras, cortafuegos, urbano
        fuego_sim = FuegoSimulator(
            zona_procesada['bounds'], 
            grid_resolution=50, 
            usar_analisis_real=False  # Procedural = siempre funciona
        )
        
        # Paso 3: Clasificando
        socketio.emit('analisis_progreso', {
            'progreso': 75,
            'mensaje': 'Clasificando terreno...'
        })
        socketio.sleep(0.2)
        
        # Paso 4: Completado
        socketio.emit('analisis_progreso', {
            'progreso': 100,
            'mensaje': 'Finalizando...'
        })
        socketio.sleep(0.2)
        
        # ===== CREAR FLOTA DE DRONES =====
        global drone_manager
        print(f"🚁 Creando flota de drones...")
        
        drone_manager = DroneManager(
            zona_procesada['bounds'],
            grid_size=fuego_sim.resolution
        )
        
        # Asignar patrulla inicial a todos los Recon
        print(f"🚁 Iniciando patrulla de drones Recon...")
        for recon in drone_manager.recon_drones:
            recon.state = DroneRecon.STATE_PATROLLING
            drone_manager._assign_patrol_recon(recon)
        
        # Enviar drones al frontend
        initial_drones = []
        for recon in drone_manager.recon_drones:
            initial_drones.append(recon.get_state_data())
        if drone_manager.babayaga:
            initial_drones.append(drone_manager.babayaga.get_state_data())
        
        socketio.emit('drones_creados', {
            'drones': initial_drones,
            'stats': drone_manager.get_fleet_stats(),
            'simulation_bounds': fuego_sim.bounds,  # ← BOUNDS REALES
            'grid_size': fuego_sim.resolution
        })
        
        print(f"✅ {len(drone_manager.recon_drones)} Recon + 1 Baba Yaga creados y desplegados")
        
        # Finalizado
        socketio.emit('analisis_completado', {
            'mensaje': '¡Terreno generado y listo!',
            'estadisticas': {
                'grid_size': fuego_sim.resolution,
                'area_km2': fuego_sim.ancho_km * fuego_sim.alto_km,
                'tipo': 'procedural',
                'num_drones': len(drone_manager.recon_drones) + (1 if drone_manager.babayaga else 0)
            }
        })
        
        print(f"✅ Terreno generado completado!")
        
    except Exception as e:
        print(f"❌ Error generando terreno: {e}")
        
        socketio.emit('analisis_error', {
            'mensaje': 'Error generando terreno.',
            'error': str(e)
        })


@socketio.on('get_zona_actual')
def handle_get_zona_actual():
    """
    Solicitud de zona actual
    """
    zona = zona_manager.get_zona_actual()
    
    if zona:
        emit('zona_actual', {
            'data': zona
        })
    else:
        emit('sin_zona', {
            'mensaje': 'No hay zona definida'
        })


@socketio.on('limpiar_zona')
def handle_limpiar_zona():
    """
    Limpiar zona actual
    """
    zona_manager.limpiar_zona()
    
    emit('zona_limpiada', {
        'mensaje': 'Zona limpiada'
    })
    
    print("🗑️  Zona limpiada y notificado a clientes")


@socketio.on('ping')
def handle_ping():
    """
    Keep-alive ping
    """
    emit('pong', {
        'timestamp': datetime.now().isoformat()
    })


# ===== LOOP DE SIMULACIÓN DE FUEGO =====

def fuego_simulation_loop():
    """
    Loop que actualiza la simulación de fuego y envía updates a clientes
    """
    print("🔥 Thread de simulación de fuego iniciado")
    
    frame_counter = 0
    
    while True:
        # ===== ACTUALIZAR DRONES (SIEMPRE) =====
        drone_states = []
        alerts = []
        
        if drone_manager and fuego_sim:
            # Grid de fuego (puede ser todo ceros si no hay fuego)
            fire_grid = fuego_sim.fuego if fuego_sim.activo else np.zeros((fuego_sim.resolution, fuego_sim.resolution))
            
            # Actualizar grid de fuego para pathfinding
            drone_manager.update_fire_grid(fire_grid)
            
            # Actualizar drones (Recon patrulla, Baba Yaga ataca)
            # NUEVO: Pasar fuego_sim para aplicar retardante
            drone_states, alerts = drone_manager.update_drones(fire_grid, fuego_sim if fuego_sim.activo else None)
            
            # Si hay alertas nuevas, enviarlas
            if alerts:
                for alert in alerts:
                    # Convertir posición grid a lat/lng
                    bounds = fuego_sim.bounds
                    i, j = alert['position']
                    
                    print(f"🗺️  DEBUG Conversión: grid ({i},{j}) → GPS")
                    print(f"   Bounds: N={bounds['north']:.6f}, S={bounds['south']:.6f}")
                    print(f"   Bounds: E={bounds['east']:.6f}, W={bounds['west']:.6f}")
                    
                    # Normalizar (i invertida porque grid[0,0] = arriba-izquierda)
                    lat_norm = 1 - (i / fuego_sim.resolution)
                    lon_norm = j / fuego_sim.resolution
                    
                    print(f"   Normalizados: lat_norm={lat_norm:.4f}, lon_norm={lon_norm:.4f}")
                    
                    lat = bounds['south'] + lat_norm * (bounds['north'] - bounds['south'])
                    lon = bounds['west'] + lon_norm * (bounds['east'] - bounds['west'])
                    
                    print(f"   Resultado GPS: {lat:.6f}, {lon:.6f}")
                    
                    alert['lat'] = lat
                    alert['lon'] = lon
                    
                    # Convertir PERÍMETRO a GPS también
                    if 'perimeter' in alert:
                        perimeter_gps = []
                        for (pi, pj) in alert['perimeter']:
                            p_lat_norm = 1 - (pi / fuego_sim.resolution)
                            p_lon_norm = pj / fuego_sim.resolution
                            
                            p_lat = bounds['south'] + p_lat_norm * (bounds['north'] - bounds['south'])
                            p_lon = bounds['west'] + p_lon_norm * (bounds['east'] - bounds['west'])
                            
                            perimeter_gps.append({'lat': p_lat, 'lon': p_lon})
                        
                        alert['perimeter_gps'] = perimeter_gps
                        print(f"   📍 Perímetro: {len(perimeter_gps)} puntos GPS calculados")
                    
                    # Emitir alerta
                    socketio.emit('fire_alert', alert)
                    
                    print(f"🚨 ALERTA emitida: Dron {alert['drone_id']} detectó {alert['risk_level']} en ({lat:.5f}, {lon:.5f})")
        
        # ===== ACTUALIZAR FUEGO (SOLO SI ACTIVO) =====
        if fuego_sim and fuego_sim.activo:
            # Actualizar simulación
            fuego_sim.actualizar()
            
            frame_counter += 1
            
            # Obtener focos actuales
            focos = fuego_sim.get_focos_fuego()
            
            # Obtener polígono orgánico del fuego
            fire_polygon = fuego_sim.get_fire_polygon_organic()
            
            # Debug cada 10 frames
            if frame_counter % 10 == 0:
                print(f"🔥 Frame {fuego_sim.frame}: {len(focos)} focos activos")
            
            # Enviar update
            socketio.emit('fuego_update', {
                'focos': focos,
                'polygon': fire_polygon,  # NUEVO: Polígono orgánico
                'stats': fuego_sim.stats,
                'frame': fuego_sim.frame,
                'drones': drone_states,
                'has_fire': len(focos) > 0
            })
        else:
            # Sin fuego activo, solo enviar drones
            if drone_manager:
                socketio.emit('drones_only_update', {
                    'drones': drone_states
                })
        
        # Esperar antes del siguiente frame (~10 FPS para movimiento fluido)
        socketio.sleep(0.1)


# Iniciar thread de simulación con eventlet
eventlet.spawn(fuego_simulation_loop)


# ===== ERROR HANDLERS =====

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        'success': False,
        'error': 'Endpoint no encontrado'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        'success': False,
        'error': 'Error interno del servidor'
    }), 500


# ===== MAIN =====

def main():
    """
    Iniciar servidor
    """
    print("\n✅ Servidor listo!\n")
    print("="*60)
    print("🌐 ACCEDE AL MAPA:")
    print(f"   http://{config.HOST}:{config.PORT}")
    print("\n📡 WEBSOCKET:")
    print(f"   ws://{config.HOST}:{config.PORT}/socket.io/")
    print("\n📚 API REST:")
    print(f"   http://{config.HOST}:{config.PORT}/api/zona/actual")
    print(f"   http://{config.HOST}:{config.PORT}/api/estadisticas")
    print("="*60 + "\n")
    
    socketio.run(
        app,
        host=config.HOST,
        port=config.PORT,
        debug=config.DEBUG,
        allow_unsafe_werkzeug=True
    )


if __name__ == '__main__':
    main()
