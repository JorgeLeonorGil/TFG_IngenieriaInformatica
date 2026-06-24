"""
WEBSOCKET HANDLER - Comunicación Tiempo Real
============================================
Gestión de WebSockets entre frontend y backend

Autor: TFG Drones
"""

import json
import asyncio
from typing import Set, Dict, Any
from datetime import datetime
import config


class WebSocketHandler:
    """
    Manejador de conexiones WebSocket
    
    Funcionalidades:
    - Gestionar conexiones activas
    - Broadcast a todos los clientes
    - Enviar mensajes a cliente específico
    - Manejar eventos del frontend
    """
    
    def __init__(self, zona_manager):
        self.active_connections: Set = set()
        self.zona_manager = zona_manager
        print("✅ WebSocketHandler inicializado")
    
    async def connect(self, websocket):
        """
        Conectar nuevo cliente
        """
        self.active_connections.add(websocket)
        cliente_id = id(websocket)
        print(f"🔌 Cliente conectado: {cliente_id}")
        print(f"   Total clientes activos: {len(self.active_connections)}")
        
        # Enviar mensaje de bienvenida
        await self.send_personal_message(websocket, {
            'tipo': 'conexion',
            'mensaje': 'Conectado al servidor',
            'timestamp': datetime.now().isoformat()
        })
        
        # Si hay zona activa, enviarla al nuevo cliente
        zona_actual = self.zona_manager.get_zona_actual()
        if zona_actual:
            await self.send_personal_message(websocket, {
                'tipo': 'zona_actual',
                'data': zona_actual
            })
    
    def disconnect(self, websocket):
        """
        Desconectar cliente
        """
        self.active_connections.discard(websocket)
        cliente_id = id(websocket)
        print(f"🔌 Cliente desconectado: {cliente_id}")
        print(f"   Total clientes activos: {len(self.active_connections)}")
    
    async def send_personal_message(self, websocket, message: Dict):
        """
        Enviar mensaje a un cliente específico
        """
        try:
            await websocket.send(json.dumps(message, ensure_ascii=False))
        except Exception as e:
            print(f"❌ Error enviando mensaje personal: {e}")
    
    async def broadcast(self, message: Dict):
        """
        Enviar mensaje a todos los clientes conectados
        """
        if not self.active_connections:
            return
        
        mensaje_json = json.dumps(message, ensure_ascii=False)
        
        # Enviar a todos los clientes
        desconectados = set()
        for connection in self.active_connections:
            try:
                await connection.send(mensaje_json)
            except Exception as e:
                print(f"❌ Error en broadcast a cliente: {e}")
                desconectados.add(connection)
        
        # Limpiar conexiones muertas
        for connection in desconectados:
            self.disconnect(connection)
    
    async def handle_message(self, websocket, message: str):
        """
        Manejar mensaje recibido del cliente
        
        Args:
            websocket: Conexión del cliente
            message: Mensaje JSON como string
        """
        try:
            data = json.loads(message)
            tipo = data.get('tipo', 'unknown')
            
            print(f"\n📨 Mensaje recibido: {tipo}")
            
            # Routing de mensajes según tipo
            if tipo == 'zona_seleccionada':
                await self._handle_zona_seleccionada(websocket, data)
            
            elif tipo == 'zona_confirmada':
                await self._handle_zona_confirmada(websocket, data)
            
            elif tipo == 'ping':
                await self._handle_ping(websocket, data)
            
            elif tipo == 'get_zona_actual':
                await self._handle_get_zona_actual(websocket)
            
            elif tipo == 'limpiar_zona':
                await self._handle_limpiar_zona(websocket)
            
            else:
                print(f"⚠️  Tipo de mensaje desconocido: {tipo}")
                await self.send_personal_message(websocket, {
                    'tipo': 'error',
                    'mensaje': f'Tipo de mensaje desconocido: {tipo}'
                })
        
        except json.JSONDecodeError as e:
            print(f"❌ Error decodificando JSON: {e}")
            await self.send_personal_message(websocket, {
                'tipo': 'error',
                'mensaje': 'JSON inválido'
            })
        
        except Exception as e:
            print(f"❌ Error procesando mensaje: {e}")
            await self.send_personal_message(websocket, {
                'tipo': 'error',
                'mensaje': str(e)
            })
    
    async def _handle_zona_seleccionada(self, websocket, data):
        """
        Manejar zona seleccionada (temporal, aún no confirmada)
        """
        zona_data = data.get('data', {})
        print(f"   Área: {zona_data.get('area_km2', 0):.3f} km²")
        
        # Responder con confirmación
        await self.send_personal_message(websocket, {
            'tipo': 'zona_recibida',
            'mensaje': 'Zona temporal recibida'
        })
    
    async def _handle_zona_confirmada(self, websocket, data):
        """
        Manejar zona confirmada por el usuario
        """
        zona_data = data.get('data', {})
        
        try:
            # Procesar zona con el manager
            zona_procesada = self.zona_manager.procesar_zona(zona_data)
            
            # Responder al cliente que la confirmó
            await self.send_personal_message(websocket, {
                'tipo': 'zona_confirmada_ok',
                'mensaje': 'Zona guardada correctamente',
                'data': zona_procesada
            })
            
            # Broadcast a todos los clientes
            await self.broadcast({
                'tipo': 'nueva_zona_activa',
                'data': zona_procesada
            })
            
            print(f"✅ Zona confirmada y guardada")
        
        except Exception as e:
            print(f"❌ Error procesando zona: {e}")
            await self.send_personal_message(websocket, {
                'tipo': 'error',
                'mensaje': f'Error procesando zona: {str(e)}'
            })
    
    async def _handle_ping(self, websocket, data):
        """
        Responder a ping (keep-alive)
        """
        await self.send_personal_message(websocket, {
            'tipo': 'pong',
            'timestamp': datetime.now().isoformat()
        })
    
    async def _handle_get_zona_actual(self, websocket):
        """
        Enviar zona actual al cliente
        """
        zona_actual = self.zona_manager.get_zona_actual()
        
        if zona_actual:
            await self.send_personal_message(websocket, {
                'tipo': 'zona_actual',
                'data': zona_actual
            })
        else:
            await self.send_personal_message(websocket, {
                'tipo': 'sin_zona',
                'mensaje': 'No hay zona definida'
            })
    
    async def _handle_limpiar_zona(self, websocket):
        """
        Limpiar zona actual
        """
        self.zona_manager.limpiar_zona()
        
        # Notificar a todos
        await self.broadcast({
            'tipo': 'zona_limpiada',
            'mensaje': 'Zona de patrullaje limpiada'
        })
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Obtener estadísticas del handler
        """
        return {
            'clientes_conectados': len(self.active_connections),
            'zona_activa': self.zona_manager.get_zona_actual() is not None
        }


# ===== EJEMPLO DE USO =====
"""
Desde el cliente (JavaScript):

// Conectar
const ws = new WebSocket('ws://localhost:5000/ws');

// Enviar zona confirmada
ws.send(JSON.stringify({
    tipo: 'zona_confirmada',
    data: zonaData
}));

// Recibir confirmación
ws.onmessage = function(event) {
    const data = JSON.parse(event.data);
    if (data.tipo === 'zona_confirmada_ok') {
        console.log('Zona guardada!');
    }
};
"""
