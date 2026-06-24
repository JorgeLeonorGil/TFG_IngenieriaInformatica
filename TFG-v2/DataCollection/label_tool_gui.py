"""
LABEL TOOL GUI - ETIQUETADO MANUAL CON APRENDIZAJE EN TIEMPO REAL
===================================================================
Herramienta gráfica para etiquetar imágenes satelitales pintando
regiones con diferentes tipos de terreno

Características:
- Pincel para pintar zonas
- Colores por tipo de terreno
- Navegación entre imágenes
- Re-entrenamiento automático cada 10 imágenes
- Progreso visual

Autor: TFG Drones
"""

import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageDraw, ImageTk
import json
import numpy as np
from pathlib import Path
import cv2


class LabelToolGUI:
    """
    GUI para etiquetar imágenes de terreno
    """
    
    # Tipos de terreno y colores
    TERRAIN_TYPES = {
        'agua': (0, 100, 200),           # Azul
        'bosque_denso': (20, 80, 20),    # Verde oscuro
        'bosque_claro': (50, 120, 50),   # Verde medio
        'cortafuegos': (120, 180, 80),   # Verde claro
        'carretera': (80, 80, 80),       # Gris
        'tierra': (100, 70, 40),         # Marrón
        'urbano': (150, 150, 150),       # Gris claro
        'matorral': (100, 150, 70)       # Verde amarillento
    }
    
    def __init__(self, images_dir='dataset_real/sin_etiquetar',
                 output_dir='dataset_real/etiquetado'):
        """
        Inicializar GUI
        
        Args:
            images_dir: Directorio con imágenes sin etiquetar
            output_dir: Directorio de salida
        """
        self.images_dir = Path(images_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Cargar lista de imágenes
        self.image_files = sorted(list(self.images_dir.glob('*.png')) + 
                                  list(self.images_dir.glob('*.jpg')))
        
        if not self.image_files:
            raise ValueError(f"No hay imágenes en {images_dir}")
        
        self.current_index = 0
        self.current_image = None
        self.current_image_pil = None
        self.label_mask = None
        self.display_image = None
        
        # Modelo predictivo (si existe)
        self.predictor = None
        self._load_predictor()
        
        # Pincel
        self.brush_size = 10
        self.current_terrain = 'bosque_denso'
        self.is_drawing = False
        self.last_x = None
        self.last_y = None
        
        # Zoom y Pan
        self.zoom_level = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.is_panning = False
        self.pan_start_x = None
        self.pan_start_y = None
        
        # Contador de etiquetadas
        self.labeled_count = 0
        
        # Crear ventana
        self.root = tk.Tk()
        self.root.title("🎨 Label Tool - TFG Drones")
        self.root.geometry("1200x800")
        
        # Crear UI
        self._create_ui()
        
        # Cargar primera imagen
        self.load_image(0)
        
        print(f"🎨 Label Tool inicializado")
        print(f"   Imágenes: {len(self.image_files)}")
        print(f"   Output: {self.output_dir}")
    
    def _load_predictor(self):
        """
        Cargar modelo predictivo si existe
        """
        # Buscar modelo activo incremental
        active_model = Path('models_incremental/terrain_classifier_active.h5')
        
        if not active_model.exists():
            # Buscar modelo base
            active_model = Path('../LogicaFuego/terrain_classifier.h5')
        
        if active_model.exists():
            try:
                import tensorflow as tf
                self.predictor = tf.keras.models.load_model(str(active_model))
                print(f"🤖 Modelo predictivo cargado: {active_model.name}")
                print(f"   ¡Auto-predicción activada!")
            except Exception as e:
                print(f"⚠️  No se pudo cargar modelo: {e}")
                self.predictor = None
        else:
            print("ℹ️  No hay modelo entrenado, modo manual")
            self.predictor = None
    
    def _create_ui(self):
        """
        Crear interfaz de usuario
        """
        # Frame principal
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configurar grid
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # ===== HEADER =====
        header_frame = ttk.Frame(main_frame)
        header_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Título
        title = ttk.Label(header_frame, text="🎨 Herramienta de Etiquetado",
                         font=('Arial', 16, 'bold'))
        title.grid(row=0, column=0, columnspan=3)
        
        # Nombre archivo
        self.filename_label = ttk.Label(header_frame, text="",
                                       font=('Arial', 10))
        self.filename_label.grid(row=1, column=0, columnspan=3, pady=5)
        
        # ===== CANVAS PARA IMAGEN =====
        canvas_frame = ttk.Frame(main_frame)
        canvas_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.canvas = tk.Canvas(canvas_frame, bg='gray', 
                               width=800, height=600,
                               cursor='crosshair')
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # Bindings para pintar
        self.canvas.bind('<Button-1>', self.start_draw)
        self.canvas.bind('<B1-Motion>', self.draw)
        self.canvas.bind('<ButtonRelease-1>', self.stop_draw)
        
        # Bindings para pan (click derecho)
        self.canvas.bind('<Button-3>', self.start_pan)
        self.canvas.bind('<B3-Motion>', self.do_pan)
        self.canvas.bind('<ButtonRelease-3>', self.stop_pan)
        
        # Binding para zoom (rueda)
        self.canvas.bind('<MouseWheel>', self.zoom)  # Windows/Mac
        self.canvas.bind('<Button-4>', self.zoom)    # Linux scroll up
        self.canvas.bind('<Button-5>', self.zoom)    # Linux scroll down
        
        # ===== PANEL LATERAL =====
        side_panel = ttk.Frame(main_frame, padding="10")
        side_panel.grid(row=1, column=1, sticky=(tk.N, tk.S), padx=(10, 0))
        
        # Selector de terreno
        ttk.Label(side_panel, text="🌍 Tipo de Terreno:", 
                 font=('Arial', 11, 'bold')).pack(pady=(0, 5))
        
        self.terrain_var = tk.StringVar(value='bosque_denso')
        terrain_combo = ttk.Combobox(side_panel, textvariable=self.terrain_var,
                                    values=list(self.TERRAIN_TYPES.keys()),
                                    state='readonly', width=20)
        terrain_combo.pack(pady=(0, 20))
        terrain_combo.bind('<<ComboboxSelected>>', self.on_terrain_change)
        
        # Tamaño pincel
        ttk.Label(side_panel, text="🖌️ Tamaño Pincel:",
                 font=('Arial', 11, 'bold')).pack(pady=(0, 5))
        
        self.brush_size_var = tk.IntVar(value=10)
        brush_slider = ttk.Scale(side_panel, from_=5, to=50,
                                variable=self.brush_size_var,
                                orient=tk.HORIZONTAL,
                                command=self.on_brush_size_change)
        brush_slider.pack(fill=tk.X, pady=(0, 5))
        
        self.brush_size_label = ttk.Label(side_panel, text="10 px")
        self.brush_size_label.pack(pady=(0, 20))
        
        # Botones de control
        ttk.Label(side_panel, text="📋 Controles:",
                 font=('Arial', 11, 'bold')).pack(pady=(0, 5))
        
        btn_clear = ttk.Button(side_panel, text="🗑️ Limpiar Todo",
                              command=self.clear_mask)
        btn_clear.pack(fill=tk.X, pady=5)
        
        btn_reset_zoom = ttk.Button(side_panel, text="🔍 Reset Zoom",
                                    command=self.reset_zoom)
        btn_reset_zoom.pack(fill=tk.X, pady=5)
        
        self.zoom_label = ttk.Label(side_panel, text="Zoom: 100%",
                                    font=('Arial', 9))
        self.zoom_label.pack(pady=5)
        
        btn_save = ttk.Button(side_panel, text="💾 Guardar",
                             command=self.save_labels)
        btn_save.pack(fill=tk.X, pady=5)
        
        # Separador
        ttk.Separator(side_panel, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=20)
        
        # Leyenda de colores
        ttk.Label(side_panel, text="🎨 Leyenda:",
                 font=('Arial', 11, 'bold')).pack(pady=(0, 5))
        
        legend_frame = ttk.Frame(side_panel)
        legend_frame.pack(fill=tk.X)
        
        for i, (name, color) in enumerate(self.TERRAIN_TYPES.items()):
            color_hex = f'#{color[0]:02x}{color[1]:02x}{color[2]:02x}'
            
            item_frame = ttk.Frame(legend_frame)
            item_frame.pack(fill=tk.X, pady=2)
            
            color_box = tk.Canvas(item_frame, width=20, height=20,
                                 bg=color_hex, highlightthickness=1)
            color_box.pack(side=tk.LEFT, padx=(0, 5))
            
            ttk.Label(item_frame, text=name, font=('Arial', 9)).pack(side=tk.LEFT)
        
        # ===== BOTTOM BAR =====
        bottom_frame = ttk.Frame(main_frame)
        bottom_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Navegación
        nav_frame = ttk.Frame(bottom_frame)
        nav_frame.pack(side=tk.LEFT)
        
        self.btn_prev = ttk.Button(nav_frame, text="← Anterior",
                                   command=self.previous_image)
        self.btn_prev.pack(side=tk.LEFT, padx=5)
        
        self.btn_next = ttk.Button(nav_frame, text="Siguiente →",
                                   command=self.next_image)
        self.btn_next.pack(side=tk.LEFT, padx=5)
        
        # Progreso
        progress_frame = ttk.Frame(bottom_frame)
        progress_frame.pack(side=tk.RIGHT)
        
        self.progress_label = ttk.Label(progress_frame, text="0/0 (0%)",
                                       font=('Arial', 10))
        self.progress_label.pack(side=tk.RIGHT, padx=10)
        
        self.progress_bar = ttk.Progressbar(progress_frame, length=200,
                                           mode='determinate')
        self.progress_bar.pack(side=tk.RIGHT)
    
    def load_image(self, index):
        """
        Cargar imagen en el índice especificado
        """
        if not 0 <= index < len(self.image_files):
            return
        
        self.current_index = index
        image_path = self.image_files[index]
        
        # Cargar imagen
        self.current_image_pil = Image.open(image_path).convert('RGB')
        
        # Redimensionar si es muy grande
        max_size = 800
        if max(self.current_image_pil.size) > max_size:
            self.current_image_pil.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        
        # Crear máscara vacía (transparente)
        self.label_mask = Image.new('RGBA', self.current_image_pil.size, (0, 0, 0, 0))
        
        # Auto-predicción si hay modelo
        if self.predictor is not None:
            print(f"🤖 Auto-prediciendo imagen...")
            self._auto_predict_image()
        
        # Resetear zoom y pan
        self.zoom_level = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.zoom_label.config(text="Zoom: 100%")
        
        # Actualizar display
        self.update_display()
        
        # Actualizar UI
        self.filename_label.config(text=f"📁 {image_path.name}")
        self.update_progress()
        
        # Actualizar botones
        self.btn_prev.config(state=tk.NORMAL if index > 0 else tk.DISABLED)
        self.btn_next.config(state=tk.NORMAL if index < len(self.image_files) - 1 else tk.DISABLED)
    
    def update_display(self):
        """
        Actualizar imagen en canvas con zoom y pan
        """
        # Combinar imagen original con máscara
        display = self.current_image_pil.copy().convert('RGBA')
        display = Image.alpha_composite(display, self.label_mask)
        
        # Aplicar zoom
        if self.zoom_level != 1.0:
            new_size = (int(display.width * self.zoom_level),
                       int(display.height * self.zoom_level))
            display = display.resize(new_size, Image.Resampling.LANCZOS)
        
        # Convertir para Tkinter
        self.display_image = ImageTk.PhotoImage(display)
        
        # Actualizar canvas
        self.canvas.delete('all')
        self.canvas.create_image(self.pan_x, self.pan_y, 
                                anchor=tk.NW, image=self.display_image)
        
        # Actualizar tamaño del canvas
        self.canvas.config(scrollregion=self.canvas.bbox('all'))
    
    def start_draw(self, event):
        """
        Iniciar dibujo
        """
        self.is_drawing = True
        self.last_x = event.x
        self.last_y = event.y
        self.draw_point(event.x, event.y)
    
    def draw(self, event):
        """
        Dibujar mientras se mueve el ratón
        """
        if self.is_drawing:
            # Dibujar línea desde último punto
            if self.last_x is not None and self.last_y is not None:
                self.draw_line(self.last_x, self.last_y, event.x, event.y)
            
            self.last_x = event.x
            self.last_y = event.y
    
    def stop_draw(self, event):
        """
        Parar dibujo
        """
        self.is_drawing = False
        self.last_x = None
        self.last_y = None
    
    def draw_point(self, x, y):
        """
        Dibujar punto con el pincel
        """
        # Convertir coordenadas de canvas a imagen (considerando zoom y pan)
        img_x = int((x - self.pan_x) / self.zoom_level)
        img_y = int((y - self.pan_y) / self.zoom_level)
        
        # Verificar que esté dentro de la imagen
        if not (0 <= img_x < self.label_mask.width and 
                0 <= img_y < self.label_mask.height):
            return
        
        draw = ImageDraw.Draw(self.label_mask)
        
        # Color del terreno actual
        color = self.TERRAIN_TYPES[self.current_terrain]
        color_rgba = (*color, 128)  # Semi-transparente
        
        # Dibujar círculo (ajustar radio según zoom)
        r = int(self.brush_size / (2 * self.zoom_level))
        draw.ellipse([img_x-r, img_y-r, img_x+r, img_y+r], fill=color_rgba)
        
        # Actualizar display
        self.update_display()
    
    def draw_line(self, x1, y1, x2, y2):
        """
        Dibujar línea con el pincel
        """
        # Convertir coordenadas
        img_x1 = int((x1 - self.pan_x) / self.zoom_level)
        img_y1 = int((y1 - self.pan_y) / self.zoom_level)
        img_x2 = int((x2 - self.pan_x) / self.zoom_level)
        img_y2 = int((y2 - self.pan_y) / self.zoom_level)
        
        draw = ImageDraw.Draw(self.label_mask)
        
        color = self.TERRAIN_TYPES[self.current_terrain]
        color_rgba = (*color, 128)
        
        # Dibujar línea gruesa (ajustar grosor según zoom)
        width = max(1, int(self.brush_size / self.zoom_level))
        draw.line([img_x1, img_y1, img_x2, img_y2], fill=color_rgba, width=width)
        
        # Actualizar display
        self.update_display()
    
    def on_terrain_change(self, event=None):
        """
        Cambiar tipo de terreno
        """
        self.current_terrain = self.terrain_var.get()
        print(f"🌍 Terreno seleccionado: {self.current_terrain}")
    
    def on_brush_size_change(self, value):
        """
        Cambiar tamaño del pincel
        """
        self.brush_size = int(float(value))
        self.brush_size_label.config(text=f"{self.brush_size} px")
    
    def zoom(self, event):
        """
        Hacer zoom con la rueda del ratón
        """
        # Determinar dirección del zoom
        if event.num == 5 or event.delta < 0:  # Zoom out
            factor = 0.9
        else:  # Zoom in
            factor = 1.1
        
        # Aplicar zoom
        new_zoom = self.zoom_level * factor
        
        # Limitar zoom (0.5x a 5x)
        if 0.5 <= new_zoom <= 5.0:
            self.zoom_level = new_zoom
            
            # Actualizar label
            self.zoom_label.config(text=f"Zoom: {int(self.zoom_level * 100)}%")
            
            # Actualizar display
            self.update_display()
    
    def reset_zoom(self):
        """
        Resetear zoom y pan
        """
        self.zoom_level = 1.0
        self.pan_x = 0
        self.pan_y = 0
        self.zoom_label.config(text="Zoom: 100%")
        self.update_display()
    
    def start_pan(self, event):
        """
        Iniciar pan (click derecho)
        """
        self.is_panning = True
        self.pan_start_x = event.x
        self.pan_start_y = event.y
        self.canvas.config(cursor='fleur')  # Cursor de mover
    
    def do_pan(self, event):
        """
        Hacer pan mientras se arrastra
        """
        if self.is_panning:
            dx = event.x - self.pan_start_x
            dy = event.y - self.pan_start_y
            
            self.pan_x += dx
            self.pan_y += dy
            
            self.pan_start_x = event.x
            self.pan_start_y = event.y
            
            self.update_display()
    
    def stop_pan(self, event):
        """
        Parar pan
        """
        self.is_panning = False
        self.canvas.config(cursor='crosshair')
    
    def clear_mask(self):
        """
        Limpiar toda la máscara
        """
        if messagebox.askyesno("Confirmar", "¿Limpiar todas las etiquetas?"):
            self.label_mask = Image.new('RGBA', self.current_image_pil.size, (0, 0, 0, 0))
            self.update_display()
            print("🗑️ Máscara limpiada")
    
    def save_labels(self):
        """
        Guardar etiquetas de la imagen actual
        """
        image_name = self.image_files[self.current_index].stem
        
        # Guardar imagen original
        img_output = self.output_dir / f"{image_name}.png"
        self.current_image_pil.save(img_output)
        
        # Guardar máscara
        mask_output = self.output_dir / f"{image_name}_mask.png"
        self.label_mask.save(mask_output)
        
        # Crear máscara de clases (cada píxel = clase)
        class_mask = self.create_class_mask()
        class_output = self.output_dir / f"{image_name}_classes.npy"
        np.save(class_output, class_mask)
        
        # Guardar metadata
        metadata = {
            'original_file': self.image_files[self.current_index].name,
            'labeled': True,
            'timestamp': str(Path(img_output).stat().st_mtime)
        }
        
        meta_output = self.output_dir / f"{image_name}_meta.json"
        with open(meta_output, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"💾 Guardado: {image_name}")
        
        self.labeled_count += 1
        
        # Checkear si hay que re-entrenar
        if self.labeled_count % 10 == 0:
            self.trigger_retraining()
        
        messagebox.showinfo("Guardado", f"Etiquetas guardadas:\n{image_name}")
    
    def create_class_mask(self):
        """
        Crear máscara de clases desde la máscara de colores
        """
        # Convertir máscara a numpy
        mask_np = np.array(self.label_mask)
        
        # Crear máscara de clases
        h, w = mask_np.shape[:2]
        class_mask = np.zeros((h, w), dtype=np.uint8)
        
        # Asignar clase según color
        for class_id, (name, color) in enumerate(self.TERRAIN_TYPES.items()):
            # Buscar píxeles de este color
            matches = (mask_np[:, :, 0] == color[0]) & \
                     (mask_np[:, :, 1] == color[1]) & \
                     (mask_np[:, :, 2] == color[2])
            
            class_mask[matches] = class_id
        
        return class_mask
    
    def trigger_retraining(self):
        """
        Lanzar re-entrenamiento automático
        """
        response = messagebox.askyesno(
            "Re-entrenamiento",
            f"¡Has etiquetado {self.labeled_count} imágenes!\n\n"
            "¿Quieres re-entrenar el modelo ahora?\n"
            "(Tardará 2-3 minutos)"
        )
        
        if response:
            print(f"\n🧠 Iniciando re-entrenamiento...")
            
            # Ejecutar incremental_trainer
            import subprocess
            import sys
            
            try:
                result = subprocess.run(
                    [sys.executable, 'incremental_trainer.py'],
                    capture_output=True,
                    text=True,
                    timeout=300  # 5 minutos max
                )
                
                print(result.stdout)
                
                if result.returncode == 0:
                    # Recargar predictor
                    self._load_predictor()
                    messagebox.showinfo("Éxito", 
                        "¡Modelo re-entrenado!\n\n"
                        "Las próximas imágenes tendrán\n"
                        "auto-predicción mejorada 🎯")
                else:
                    messagebox.showerror("Error",
                        "Error en el re-entrenamiento.\n"
                        "Ver consola para detalles.")
            
            except subprocess.TimeoutExpired:
                messagebox.showwarning("Timeout",
                    "Re-entrenamiento tardando mucho.\n"
                    "Continúa en background...")
            
            except Exception as e:
                messagebox.showerror("Error", f"Error: {e}")
    
    def _auto_predict_image(self):
        """
        Auto-predecir clasificación de la imagen actual (OPTIMIZADO)
        """
        if self.predictor is None:
            return
        
        # Convertir imagen a numpy
        img_np = np.array(self.current_image_pil)
        
        # Tamaño de parche
        patch_size = 16
        stride = 16  # SIN overlap para mayor velocidad
        
        h, w = img_np.shape[:2]
        
        print(f"   Tamaño imagen: {w}x{h}")
        
        # Batch de parches para predicción rápida
        patches = []
        positions = []
        
        # Extraer todos los parches
        for y in range(0, h - patch_size + 1, stride):
            for x in range(0, w - patch_size + 1, stride):
                patch = img_np[y:y+patch_size, x:x+patch_size]
                patches.append(patch)
                positions.append((x, y))
        
        if not patches:
            print("⚠️  Imagen muy pequeña para auto-predicción")
            return
        
        print(f"   Prediciendo {len(patches)} parches...")
        
        # Normalizar todos los parches
        patches_array = np.array(patches, dtype=np.float32) / 255.0
        
        # Predecir en BATCH (mucho más rápido)
        predictions = self.predictor.predict(patches_array, batch_size=64, verbose=0)
        
        # Crear máscara de predicción
        draw = ImageDraw.Draw(self.label_mask)
        
        # Mapeo de clase ID a nombre
        class_names = list(self.TERRAIN_TYPES.keys())
        
        # Pintar predicciones
        for i, (pred, (x, y)) in enumerate(zip(predictions, positions)):
            clase_id = np.argmax(pred)
            confidence = pred[clase_id]
            
            # Solo usar predicciones confiables (>50%)
            if confidence > 0.5 and clase_id < len(class_names):
                terrain_name = class_names[clase_id]
                color = self.TERRAIN_TYPES[terrain_name]
                color_rgba = (*color, 80)  # Semi-transparente
                
                # Pintar rectángulo del parche
                draw.rectangle(
                    [x, y, x + patch_size, y + patch_size],
                    fill=color_rgba
                )
            
            # Mostrar progreso cada 100 parches
            if (i + 1) % 100 == 0:
                print(f"   Progreso: {i+1}/{len(patches)} parches")
        
        print(f"✅ Auto-predicción completada ({len(patches)} parches)")
    
    def previous_image(self):
        """
        Ir a imagen anterior
        """
        if self.current_index > 0:
            self.load_image(self.current_index - 1)
    
    def next_image(self):
        """
        Ir a siguiente imagen
        """
        if self.current_index < len(self.image_files) - 1:
            self.load_image(self.current_index + 1)
    
    def update_progress(self):
        """
        Actualizar barra de progreso
        """
        total = len(self.image_files)
        current = self.current_index + 1
        percentage = (current / total) * 100
        
        self.progress_bar['maximum'] = total
        self.progress_bar['value'] = current
        
        self.progress_label.config(text=f"{current}/{total} ({percentage:.0f}%)")
    
    def run(self):
        """
        Ejecutar GUI
        """
        self.root.mainloop()


# ===== MAIN =====
if __name__ == "__main__":
    print("\n🎨 LABEL TOOL GUI - TFG DRONES\n")
    
    try:
        app = LabelToolGUI(
            images_dir='dataset_real/sin_etiquetar',
            output_dir='dataset_real/etiquetado'
        )
        
        print("\n✅ GUI iniciada")
        print("\n📋 INSTRUCCIONES:")
        print("   🖱️ Click izquierdo + Arrastrar → Pintar")
        print("   🖱️ Click derecho + Arrastrar → Mover imagen (Pan)")
        print("   🖱️ Rueda del ratón → Zoom in/out")
        print("   🔍 Botón 'Reset Zoom' → Volver a 100%")
        print("   1. Selecciona tipo de terreno")
        print("   2. Ajusta tamaño del pincel")
        print("   3. Haz zoom si necesitas detalle")
        print("   4. Pinta sobre la imagen")
        print("   5. Guarda cuando termines")
        print("   6. Navega con ← →")
        print("\n🧠 Re-entrenamiento automático cada 10 imágenes")
        print("="*60 + "\n")
        
        app.run()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
