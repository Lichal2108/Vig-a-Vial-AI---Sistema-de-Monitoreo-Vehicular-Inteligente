# Importar librerías necesarias
from ultralytics import YOLO
from paddleocr import PaddleOCR
import cv2
import re
import time
import logging
from collections import deque
import numpy as np
import google.generativeai as genai
from datetime import datetime
import os
import json

# ========== CONFIGURACIÓN ==========
CONFIDENCE_THRESHOLD = 0.50
PADDING = 15
OCR_FRAME_INTERVAL = 5
VEHICLE_FRAME_INTERVAL = 15 
CAMERA_INDEX = 0
SHOW_FPS = True
TEXT_BUFFER_SIZE = 5
MIN_PLATE_WIDTH = 50
MIN_PLATE_HEIGHT = 20
BLUR_THRESHOLD = 50
USE_PREPROCESSING = False

# Configuración de Gemini API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyAA0Bd-Ppbk6GvTwbOPen4q_VuQs35AC5c")  # Configurar variable de entorno o aquí directamente
REPORT_INTERVAL = 30  # Generar reporte cada 30 segundos si hay detección
REPORTS_DIR = "reportes_vehiculares" 

# Silenciar logs de PaddleOCR
logging.getLogger("ppocr").setLevel(logging.ERROR)

# ========== FUNCIONES AUXILIARES ==========

def get_vehicle_type(frame, model_vehiculos):
    """Detecta el vehículo predominante usando YOLOv8n"""
    vehicle_classes = {2: "Auto", 3: "Moto", 5: "Bus", 7: "Camion"}
    
    results = model_vehiculos(frame, verbose=False)
    
    detected_type = "Desconocido"
    max_conf = 0.4 
    
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            
            if cls_id in vehicle_classes and conf > max_conf:
                max_conf = conf
                detected_type = vehicle_classes[cls_id]
                
    return detected_type

def validate_coordinates(x1, y1, x2, y2, img_shape):
    h, w = img_shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    return x1, y1, x2, y2

def detect_blur(image):
    if image is None or image.size == 0: return True, 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    val = cv2.Laplacian(gray, cv2.CV_64F).var()
    return val < BLUR_THRESHOLD, val

def extract_plate_text(ocr_result):
    """
    Función ROBUSTA para extraer texto.
    Soporta el formato nuevo de PaddleOCR v3 (Diccionario) y el viejo (Listas).
    """
    if not ocr_result: return ""
    
    combined_text = ""

    try:
        # CASO 1: Formato Nuevo (PaddleOCR v3 / predict) - Es una lista de diccionarios
        # Ejemplo: [{'rec_texts': ['ABC-123'], 'rec_scores': [...]}]
        if isinstance(ocr_result, list) and len(ocr_result) > 0 and isinstance(ocr_result[0], dict):
            data = ocr_result[0]
            if 'rec_texts' in data:
                # Unimos todos los textos encontrados
                raw_text = "".join(data['rec_texts'])
                combined_text = raw_text
        
        # CASO 2: Formato Viejo (PaddleOCR v2 / ocr) - Es una lista de listas
        # Ejemplo: [[[[x,y], [x,y]], ('ABC-123', 0.98)]]
        elif isinstance(ocr_result, list) and len(ocr_result) > 0 and isinstance(ocr_result[0], list):
             # Aplanamos la lista
             texts = [line[1][0] for line in ocr_result[0]]
             combined_text = "".join(texts)
             
    except Exception as e:
        print(f"Warning extrayendo texto: {e}")
        return ""

    # Limpieza Final: Solo mayúsculas y números
    return re.sub(r'[^A-Z0-9]', '', combined_text.upper())

def get_stable_text(text_buffer, min_occurrences=2):
    if not text_buffer: return ""
    counts = {}
    for t in text_buffer:
        if len(t) >= 3: counts[t] = counts.get(t, 0) + 1
    if not counts: return ""
    most_common = max(counts, key=counts.get)
    return most_common if counts[most_common] >= min_occurrences else ""

# ========== FUNCIONES DE RESTRICCIONES Y REPORTES ==========

def get_last_digit(plate_text):
    """Extrae el último dígito de la placa"""
    digits = re.findall(r'\d', plate_text)
    return int(digits[-1]) if digits else None

def check_traffic_restrictions(plate_text, vehicle_type, current_hour=None):
    """
    Verifica restricciones de tránsito de la Vía Expresa de Perú.
    Basado en el sistema de restricción vehicular por último dígito.
    """
    if not plate_text or len(plate_text) < 3:
        return None, None
    
    last_digit = get_last_digit(plate_text)
    if last_digit is None:
        return None, None
    
    # Obtener hora actual si no se proporciona
    if current_hour is None:
        current_hour = datetime.now().hour
    
    violation = None
    violation_type = None
    violations_list = []
    
    # REGLA 1: MOTOS PROHIBIDAS EN VÍA EXPRESA (SIEMPRE)
    if vehicle_type == "Moto":
        violation = True
        violations_list.append("Circulación de motocicletas prohibida en Vía Expresa")
    
    # REGLA 2: RESTRICCIÓN POR ÚLTIMO DÍGITO (Lunes-Viernes, 6:00-10:00 y 17:00-21:00)
    is_restricted_time = (6 <= current_hour < 10) or (17 <= current_hour < 21)
    weekday = datetime.now().weekday()  # 0=Lunes, 6=Domingo
    
    restricted_digits = {
        0: [1, 2],   # Lunes
        1: [3, 4],   # Martes
        2: [5, 6],   # Miércoles
        3: [7, 8],   # Jueves
        4: [9, 0],   # Viernes
        5: [],       # Sábado - sin restricción
        6: []        # Domingo - sin restricción
    }
    
    if weekday < 5 and is_restricted_time:  # Lunes a Viernes en horario restringido
        if last_digit in restricted_digits[weekday]:
            violation = True
            violations_list.append(f"Restricción vehicular por último dígito de placa ({last_digit})")
    
    # REGLA 3: CAMIONES - Solo permitidos en horarios específicos
    # Permitidos: 10:00-16:00 y 21:00-6:00 (día siguiente)
    # Prohibidos: 6:00-10:00 y 16:00-21:00
    if vehicle_type == "Camion":
        is_allowed_time = (10 <= current_hour < 16) or (current_hour >= 21) or (current_hour < 6)
        
        if not is_allowed_time:  # Está en horario prohibido
            violation = True
            violations_list.append("Circulación de camiones prohibida en horario de alta congestión (6:00-10:00 y 16:00-21:00)")
    
    # Combinar todas las infracciones detectadas
    if violations_list:
        violation_type = " | ".join(violations_list)
    
    return violation, violation_type

def generate_vehicle_report(plate_text, vehicle_type, violation, violation_type, gemini_model):
    """
    Genera un reporte vehicular detallado usando Gemini AI
    """
    # Validar que se detectó tanto la placa como el tipo de vehículo
    if not plate_text or len(plate_text) < 3:
        return None
    
    # Validar que el tipo de vehículo sea válido (no "Desconocido" ni "Escaneando...")
    if not vehicle_type or vehicle_type in ["Desconocido", "Escaneando..."]:
        return None
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Construir prompt para Gemini
    prompt = f"""Eres un experto en tránsito y regulaciones vehiculares de la Vía Expresa de Perú. 
Genera un reporte vehicular oficial y detallado basado en la siguiente información:

INFORMACIÓN DEL VEHÍCULO:
- Placa: {plate_text}
- Tipo de vehículo: {vehicle_type}
- Fecha y hora: {timestamp}
- Ubicación: Vía Expresa de Perú

INFRACCIÓN DETECTADA:
- ¿Hay infracción?: {'SÍ' if violation else 'NO'}
- Tipo de infracción: {violation_type if violation_type else 'Ninguna detectada'}

INSTRUCCIONES PARA EL REPORTE:
1. Si hay infracción, detalla claramente la infracción cometida según las regulaciones de la Vía Expresa de Perú
2. Especifica el artículo o norma que se está violando
3. Calcula la multa correspondiente según el reglamento de tránsito peruano (en soles)
4. Incluye información sobre puntos de penalización si aplica
5. Proporciona recomendaciones o advertencias
6. Si no hay infracción, indica que el vehículo circula correctamente

Formato del reporte:
- Título: "REPORTE VEHICULAR - VÍA EXPRESA DE PERÚ"
- Sección de datos del vehículo
- Sección de infracción (si aplica)
- Sección de multa y sanciones
- Sección de observaciones

Genera el reporte de manera profesional y oficial."""

    try:
        response = gemini_model.generate_content(prompt)
        report_text = response.text
        return report_text
    except Exception as e:
        print(f"Error generando reporte con Gemini: {e}")
        # Reporte básico de respaldo
        return generate_basic_report(plate_text, vehicle_type, violation, violation_type, timestamp)

def generate_basic_report(plate_text, vehicle_type, violation, violation_type, timestamp):
    """Genera un reporte básico si Gemini falla"""
    report = f"""
{'='*60}
REPORTE VEHICULAR - VÍA EXPRESA DE PERÚ
{'='*60}

DATOS DEL VEHÍCULO:
- Placa: {plate_text}
- Tipo: {vehicle_type}
- Fecha/Hora: {timestamp}
- Ubicación: Vía Expresa de Perú

ESTADO DE CIRCULACIÓN:
"""
    if violation:
        # Calcular multa según tipo de infracción
        fine_amount = 440.00
        penalty_points = 20
        article = "Art. 198"
        
        # Multa específica para motos (prohibidas)
        if vehicle_type == "Moto":
            fine_amount = 880.00
            penalty_points = 30
            article = "Art. 198 - Prohibición de motocicletas en Vía Expresa"
            violation_type = f"{violation_type} | Las motocicletas están PROHIBIDAS en la Vía Expresa en todo momento"
        
        # Multa específica para camiones fuera de horario
        elif vehicle_type == "Camion":
            fine_amount = 660.00
            penalty_points = 25
            article = "Art. 198 - Restricción de camiones en horas punta"
            violation_type = f"{violation_type} | Camiones solo permitidos entre 10:00-16:00 y 21:00-6:00"
        
        report += f"""
⚠️ INFRACCIÓN DETECTADA
- Tipo: {violation_type}
- Multa estimada: S/ {fine_amount:.2f} ({article} - Reglamento Nacional de Tránsito)
- Puntos de penalización: {penalty_points} puntos
"""
        
        if vehicle_type == "Moto":
            report += "- Observación: Las motocicletas están PROHIBIDAS en la Vía Expresa según normativa vigente\n"
        elif vehicle_type == "Camion":
            report += "- Observación: Los camiones solo pueden circular entre 10:00-16:00 y 21:00-6:00 horas\n"
        else:
            report += "- Observación: El vehículo circula en horario restringido según su placa\n"
    else:
        report += """
✅ SIN INFRACCIONES
- El vehículo circula correctamente según las restricciones vigentes de la Vía Expresa
"""
    report += f"\n{'='*60}\n"
    return report

def save_report(plate_text, report_text):
    """Guarda el reporte en un archivo"""
    if not os.path.exists(REPORTS_DIR):
        os.makedirs(REPORTS_DIR)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{REPORTS_DIR}/reporte_{plate_text}_{timestamp}.txt"
    
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report_text)
        return filename
    except Exception as e:
        print(f"Error guardando reporte: {e}")
        return None

# ========== INICIALIZACIÓN ==========
print("--- Inicializando SISTEMA VIGÍA VIAL AI ---")

print("1. Cargando Modelo de PLACAS (best.pt)...")
try:
    model_placas = YOLO("best.pt")
except Exception:
    print("❌ Error: No se encuentra 'best.pt'.")
    exit()

print("2. Cargando Modelo de VEHÍCULOS (yolov8n.pt)...")
model_vehiculos = YOLO("yolov8n.pt") 

print("3. Cargando OCR...")
# Configuración corregida para compatibilidad
ocr = PaddleOCR(use_angle_cls=True, lang='en') 

print("4. Inicializando Gemini AI...")
gemini_model = None
if GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        gemini_model = genai.GenerativeModel('gemini-pro')
        print("✅ Gemini AI configurado correctamente")
    except Exception as e:
        print(f"⚠️ Advertencia: No se pudo configurar Gemini AI: {e}")
        print("   El sistema funcionará con reportes básicos")
else:
    print("⚠️ Advertencia: GEMINI_API_KEY no configurada")
    print("   Configura la variable de entorno GEMINI_API_KEY o edita el código")
    print("   El sistema funcionará con reportes básicos")

print("✅ Modelos listos. Abriendo cámara...")
cap = cv2.VideoCapture(CAMERA_INDEX)

# Variables de estado
frame_count = 0
last_ocr_frame = -OCR_FRAME_INTERVAL
text_buffer = deque(maxlen=TEXT_BUFFER_SIZE)
current_text = ""
current_vehicle_type = "Escaneando..." 
fps_start = time.time()
fps_cnt = 0
fps = 0
last_report_time = {}
processed_plates = set()

# ========== LOOP PRINCIPAL ==========
while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    frame_count += 1
    fps_cnt += 1
    
    # Calcular FPS
    if time.time() - fps_start >= 1.0:
        fps = fps_cnt / (time.time() - fps_start)
        fps_cnt = 0
        fps_start = time.time()
    
    # --- PASO 1: Detectar Tipo de Vehículo ---
    if frame_count % VEHICLE_FRAME_INTERVAL == 0:
        current_vehicle_type = get_vehicle_type(frame, model_vehiculos)

    # --- PASO 2: Detectar Placa ---
    results = model_placas(frame, verbose=False)
    
    for result in results:
        for box in result.boxes:
            if int(box.cls[0]) == 0 and box.conf[0] > CONFIDENCE_THRESHOLD:
                # Coordenadas
                x1, y1, x2, y2 = validate_coordinates(*map(int, box.xyxy[0]), frame.shape)
                
                # --- PASO 3: OCR ---
                if (frame_count - last_ocr_frame) >= OCR_FRAME_INTERVAL:
                    crop = frame[max(0,y1-PADDING):min(frame.shape[0],y2+PADDING), 
                                 max(0,x1-PADDING):min(frame.shape[1],x2+PADDING)]
                    
                    if crop.size > 0:
                        is_blurry, _ = detect_blur(crop)
                        if not is_blurry:
                            try:
                                # CORRECCIÓN CRÍTICA: Usamos .predict() en vez de .ocr() y sin cls=True
                                # PaddleOCR espera BGR o RGB, mejor pasar RGB
                                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                                
                                # Llamada corregida
                                res_ocr = ocr.predict(crop_rgb)
                                
                                txt = extract_plate_text(res_ocr)
                                
                                if len(txt) >= 3:
                                    text_buffer.append(txt)
                                    stable = get_stable_text(text_buffer)
                                    if stable:
                                        current_text = stable
                                        print(f"👁 {current_vehicle_type} | Placa: {current_text}")
                                        
                                        # Verificar restricciones y generar reporte
                                        violation, violation_type = check_traffic_restrictions(
                                            current_text, current_vehicle_type
                                        )
                                        
                                        # Generar reporte si han pasado suficientes segundos desde el último
                                        current_time = time.time()
                                        if (current_text not in last_report_time or 
                                            current_time - last_report_time[current_text] >= REPORT_INTERVAL):
                                            
                                            print(f"\n📋 Generando reporte para placa: {current_text}")
                                            
                                            # Generar reporte con Gemini o básico
                                            if gemini_model:
                                                report = generate_vehicle_report(
                                                    current_text, current_vehicle_type, 
                                                    violation, violation_type, gemini_model
                                                )
                                            else:
                                                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                                report = generate_basic_report(
                                                    current_text, current_vehicle_type, 
                                                    violation, violation_type, timestamp
                                                )
                                            
                                            if report:
                                                # Guardar reporte
                                                filename = save_report(current_text, report)
                                                if filename:
                                                    print(f"✅ Reporte guardado: {filename}")
                                                
                                                # Mostrar reporte en consola
                                                print("\n" + "="*60)
                                                print("REPORTE GENERADO:")
                                                print("="*60)
                                                print(report)
                                                print("="*60 + "\n")
                                            
                                            last_report_time[current_text] = current_time
                                        
                                        # Mostrar estado de infracción en tiempo real
                                        if violation:
                                            print(f"⚠️ INFRACCIÓN DETECTADA: {violation_type}")
                                        
                                last_ocr_frame = frame_count
                            except Exception as e:
                                print(f"Error interno OCR: {e}")

                # --- PASO 4: DIBUJAR ---
                # Verificar si hay infracción para cambiar color
                violation, _ = check_traffic_restrictions(current_text, current_vehicle_type)
                color = (0, 0, 255) if violation else (0, 255, 0)  # Rojo si hay infracción, verde si no
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                label = f"{current_vehicle_type}: {current_text}" if current_text else f"{current_vehicle_type}..."
                if violation:
                    label += " [INFRACCIÓN]"
                
                t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0]
                cv2.rectangle(frame, (x1, y1 - 30), (x1 + t_size[0], y1), (0,0,0), -1)
                cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    if SHOW_FPS:
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Vigia Vial AI", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()