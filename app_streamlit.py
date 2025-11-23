"""
Sistema de Detección Vehicular con IA - Interfaz Web Streamlit
Interfaz moderna e interactiva para monitoreo vehicular en tiempo real
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
from collections import defaultdict, deque
import json
import joblib

# Importar funciones del módulo principal
# Nota: Importamos las funciones necesarias directamente
import sys
import importlib.util

# Cargar módulo sin ejecutar el código principal
spec = importlib.util.spec_from_file_location("PlacasVehiculos", "PlacasVehiculos.py")
placas_module = importlib.util.module_from_spec(spec)

# Importar funciones necesarias
from ultralytics import YOLO
from paddleocr import PaddleOCR
import google.generativeai as genai
import logging
import re
from datetime import datetime

# Definir constantes necesarias
CONFIDENCE_THRESHOLD = 0.50
PADDING = 15
OCR_FRAME_INTERVAL = 5
VEHICLE_FRAME_INTERVAL = 15
TEXT_BUFFER_SIZE = 5
BLUR_THRESHOLD = 50
REPORT_INTERVAL = 30
REPORTS_DIR = "reportes_vehiculares"

# Funciones auxiliares (copiadas del módulo principal)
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
    if not ocr_result: return ""
    combined_text = ""
    try:
        if isinstance(ocr_result, list) and len(ocr_result) > 0 and isinstance(ocr_result[0], dict):
            data = ocr_result[0]
            if 'rec_texts' in data:
                raw_text = "".join(data['rec_texts'])
                combined_text = raw_text
        elif isinstance(ocr_result, list) and len(ocr_result) > 0 and isinstance(ocr_result[0], list):
            texts = [line[1][0] for line in ocr_result[0]]
            combined_text = "".join(texts)
    except Exception as e:
        pass
    return re.sub(r'[^A-Z0-9]', '', combined_text.upper())

def get_stable_text(text_buffer, min_occurrences=2):
    if not text_buffer: return ""
    counts = {}
    for t in text_buffer:
        if len(t) >= 3: counts[t] = counts.get(t, 0) + 1
    if not counts: return ""
    most_common = max(counts, key=counts.get)
    return most_common if counts[most_common] >= min_occurrences else ""

def get_last_digit(plate_text):
    digits = re.findall(r'\d', plate_text)
    return int(digits[-1]) if digits else None

def check_traffic_restrictions(plate_text, vehicle_type, current_hour=None):
    """
    Verifica restricciones de tránsito de la Vía Expresa de Perú.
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
    # Validar que se detectó tanto la placa como el tipo de vehículo
    if not plate_text or len(plate_text) < 3:
        return None
    
    # Validar que el tipo de vehículo sea válido (no "Desconocido" ni "Escaneando...")
    if not vehicle_type or vehicle_type in ["Desconocido", "Escaneando..."]:
        return None
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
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

REGLAMENTOS ESPECÍFICOS DE LA VÍA EXPRESA DE PERÚ:
1. MOTOCICLETAS: Están PROHIBIDAS en la Vía Expresa en todo momento. Si se detecta una moto, debe aplicarse multa inmediatamente (S/ 880.00 aproximadamente).
2. CAMIONES: Solo pueden circular en horarios permitidos:
   - Entre las 10:00 y 16:00 horas (permitido)
   - Entre las 21:00 y 6:00 horas del día siguiente (permitido)
   - Prohibidos entre 6:00-10:00 y 16:00-21:00 (horas punta) - Multa: S/ 660.00 aproximadamente
3. RESTRICCIÓN POR ÚLTIMO DÍGITO: Aplica de lunes a viernes en horarios 6:00-10:00 y 17:00-21:00

INSTRUCCIONES PARA EL REPORTE:
1. Si hay infracción, detalla claramente la infracción cometida según las regulaciones de la Vía Expresa de Perú
2. Especifica el artículo o norma que se está violando
3. Calcula la multa correspondiente según el reglamento de tránsito peruano (en soles):
   - Motos: S/ 880.00 (prohibidas siempre)
   - Camiones fuera de horario: S/ 660.00
   - Restricción por dígito: S/ 440.00
4. Si es una moto, recalca que las motocicletas están PROHIBIDAS en la Vía Expresa en todo momento
5. Si es un camión fuera de horario, especifica los horarios permitidos para camiones (10:00-16:00 y 21:00-6:00)
6. Incluye información sobre puntos de penalización si aplica
7. Proporciona recomendaciones o advertencias
8. Si no hay infracción, indica que el vehículo circula correctamente

Formato del reporte:
- Título: "REPORTE VEHICULAR - VÍA EXPRESA DE PERÚ"
- Sección de datos del vehículo
- Sección de infracción (si aplica) con detalles específicos de la Vía Expresa
- Sección de multa y sanciones según reglamento peruano
- Sección de observaciones y recomendaciones

Genera el reporte de manera profesional y oficial."""
    try:
        response = gemini_model.generate_content(prompt)
        report_text = response.text
        return report_text
    except Exception as e:
        return generate_basic_report(plate_text, vehicle_type, violation, violation_type, timestamp)

def generate_basic_report(plate_text, vehicle_type, violation, violation_type, timestamp):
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
        report += f"""
⚠️ INFRACCIÓN DETECTADA
- Tipo: {violation_type}
- Multa estimada: S/ 440.00 (Art. 198 - Reglamento Nacional de Tránsito)
- Puntos de penalización: 20 puntos
- Observación: El vehículo circula en horario restringido según su placa
"""
    else:
        report += """
✅ SIN INFRACCIONES
- El vehículo circula correctamente según las restricciones vigentes
"""
    report += f"\n{'='*60}\n"
    return report

def save_report(plate_text, report_text):
    if not os.path.exists(REPORTS_DIR):
        os.makedirs(REPORTS_DIR)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{REPORTS_DIR}/reporte_{plate_text}_{timestamp}.txt"
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(report_text)
        return filename
    except Exception as e:
        return None

def parse_report_file(filepath):
    """Parsea un archivo de reporte y extrae información estructurada"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Extraer información del reporte
        plate = None
        vehicle_type = None
        timestamp_str = None
        violation = False
        violation_type = None
        fine_amount = 0.0
        points = 0
        
        # Extraer placa
        plate_match = re.search(r'Placa:\s*([A-Z0-9]+)', content)
        if plate_match:
            plate = plate_match.group(1)
        
        # Extraer tipo de vehículo
        type_match = re.search(r'Tipo:\s*([^\n]+)', content)
        if type_match:
            vehicle_type = type_match.group(1).strip()
        
        # Extraer fecha/hora
        date_match = re.search(r'Fecha/Hora:\s*([^\n]+)', content)
        if date_match:
            timestamp_str = date_match.group(1).strip()
        
        # Verificar si hay infracción
        if 'INFRACCIÓN DETECTADA' in content or '⚠️' in content or 'INFRACCI' in content.upper():
            violation = True
            
            # Buscar después de "INFRACCIÓN DETECTADA" o "ESTADO DE CIRCULACIÓN"
            infraction_section = ""
            if 'INFRACCIÓN DETECTADA' in content:
                parts = content.split('INFRACCIÓN DETECTADA')
                if len(parts) > 1:
                    infraction_section = parts[1]
            elif 'ESTADO DE CIRCULACIÓN' in content:
                parts = content.split('ESTADO DE CIRCULACIÓN')
                if len(parts) > 1:
                    infraction_section = parts[1]
            
            # Extraer tipo de infracción
            if infraction_section:
                violation_type_match = re.search(r'Tipo:\s*([^\n]+)', infraction_section)
                if violation_type_match:
                    violation_type = violation_type_match.group(1).strip()
                else:
                    # Buscar cualquier mención de infracción
                    violation_type_match = re.search(r'Circulación de ([^\n]+)', infraction_section)
                    if violation_type_match:
                        violation_type = violation_type_match.group(1).strip()
            
            # Extraer multa (buscar diferentes formatos)
            fine_match = re.search(r'Multa.*?S[/\s]*([0-9.]+)', content, re.IGNORECASE)
            if fine_match:
                fine_amount = float(fine_match.group(1))
            else:
                # Buscar en el formato "S/ 440.00"
                fine_match2 = re.search(r'S[/\s]*([0-9.]+)', content)
                if fine_match2:
                    fine_amount = float(fine_match2.group(1))
            
            # Extraer puntos
            points_match = re.search(r'(\d+)\s*puntos', content, re.IGNORECASE)
            if points_match:
                points = int(points_match.group(1))
        
        # Parsear fecha
        report_timestamp = None
        if timestamp_str:
            try:
                # Intentar diferentes formatos
                for fmt in ["%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%d/%m/%Y %H:%M:%S"]:
                    try:
                        report_timestamp = datetime.strptime(timestamp_str, fmt)
                        break
                    except:
                        continue
            except:
                pass
        
        return {
            'plate': plate,
            'vehicle_type': vehicle_type,
            'timestamp': report_timestamp or datetime.now(),
            'violation': violation,
            'violation_type': violation_type,
            'fine_amount': fine_amount,
            'points': points,
            'report_text': content,
            'filename': os.path.basename(filepath)
        }
    except Exception as e:
        return None

def load_existing_reports():
    """Carga todos los reportes existentes desde archivos"""
    reports = []
    if not os.path.exists(REPORTS_DIR):
        return reports
    
    try:
        # Buscar todos los archivos de reporte
        report_files = [f for f in os.listdir(REPORTS_DIR) if f.startswith('reporte_') and f.endswith('.txt')]
        
        for filename in report_files:
            filepath = os.path.join(REPORTS_DIR, filename)
            parsed_report = parse_report_file(filepath)
            if parsed_report:
                reports.append(parsed_report)
        
        # Ordenar por fecha (más recientes primero)
        reports.sort(key=lambda x: x['timestamp'], reverse=True)
        return reports
    except Exception as e:
        return []

# Configuración de página
st.set_page_config(
    page_title="Vigía Vial AI - Sistema de Monitoreo Vehicular",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Ocultar menú y footer de Streamlit
hide_streamlit_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}
    </style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)

# CSS personalizado para diseño moderno
custom_css = """
<style>
    /* Estilo general */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
    }
    
    /* Título principal */
    .main-title {
        background: linear-gradient(90deg, #FF6B6B, #4ECDC4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.5rem;
        font-weight: 900;
        text-align: center;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Subtítulo */
    .subtitle {
        text-align: center;
        color: #ffffff;
        font-size: 1.2rem;
        margin-bottom: 2rem;
        opacity: 0.9;
    }
    
    /* Tarjetas de métricas */
    .metric-card {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        padding: 1.5rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.18);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.15);
    }
    
    /* Indicador de estado */
    .status-indicator {
        display: inline-block;
        width: 12px;
        height: 12px;
        border-radius: 50%;
        margin-right: 8px;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    /* Alerta de infracción */
    .violation-alert {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        animation: shake 0.5s;
        box-shadow: 0 4px 15px rgba(255, 107, 107, 0.4);
    }
    
    @keyframes shake {
        0%, 100% { transform: translateX(0); }
        25% { transform: translateX(-5px); }
        75% { transform: translateX(5px); }
    }
    
    /* Tarjeta de vehículo detectado */
    .vehicle-card {
        background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%);
        color: #ffffff;
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        border-left: 4px solid #4ECDC4;
        transition: all 0.3s ease;
    }
    
    .vehicle-card strong {
        color: #4ECDC4;
        font-weight: 600;
    }
    
    .vehicle-card.violation {
        border-left-color: #ff6b6b;
        background: linear-gradient(135deg, #c0392b 0%, #e74c3c 100%);
    }
    
    .vehicle-card.violation strong {
        color: #ffffff;
    }
    
    /* Botones personalizados */
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
    }
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# Inicializar sesión state
if 'detections' not in st.session_state:
    st.session_state.detections = []
if 'reports' not in st.session_state:
    st.session_state.reports = []
if 'historical_reports_loaded' not in st.session_state:
    st.session_state.historical_reports_loaded = False
if 'stats' not in st.session_state:
    st.session_state.stats = {
        'total_vehicles': 0,
        'violations': 0,
        'total_fines': 0.0,
        'vehicles_by_type': defaultdict(int)
    }

# Cargar reportes históricos al inicio
if not st.session_state.historical_reports_loaded:
    with st.spinner("📚 Cargando reportes históricos..."):
        historical_reports = load_existing_reports()
        if historical_reports:
            # Agregar a la lista de reportes
            for hr in historical_reports:
                # Verificar si ya existe (evitar duplicados)
                if not any(r.get('filename') == hr['filename'] for r in st.session_state.reports):
                    st.session_state.reports.append({
                        'plate': hr['plate'],
                        'report': hr['report_text'],
                        'filename': hr['filename'],
                        'timestamp': hr['timestamp'],
                        'violation': hr['violation'],
                        'violation_type': hr['violation_type'],
                        'fine_amount': hr['fine_amount'],
                        'vehicle_type': hr['vehicle_type']
                    })
            
            # Actualizar estadísticas con datos históricos
            for hr in historical_reports:
                if hr['plate']:
                    st.session_state.stats['total_vehicles'] += 1
                    if hr['vehicle_type']:
                        st.session_state.stats['vehicles_by_type'][hr['vehicle_type']] += 1
                    if hr['violation']:
                        st.session_state.stats['violations'] += 1
                        st.session_state.stats['total_fines'] += hr['fine_amount']
            
            st.session_state.historical_reports_loaded = True
            if len(historical_reports) > 0:
                st.success(f"✅ Cargados {len(historical_reports)} reportes históricos")
if 'is_running' not in st.session_state:
    st.session_state.is_running = False
if 'current_frame' not in st.session_state:
    st.session_state.current_frame = None
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False
if 'accident_model_loaded' not in st.session_state:
    st.session_state.accident_model_loaded = False

# Función para cargar modelos
@st.cache_resource
def load_models():
    """Carga los modelos de detección"""
    try:
        model_placas = YOLO("best.pt")
        model_vehiculos = YOLO("yolov8n.pt")
        ocr = PaddleOCR(use_angle_cls=True, lang='en')
        
        # Configurar Gemini
        gemini_model = None
        gemini_key = os.getenv("GEMINI_API_KEY", "AIzaSyAA0Bd-Ppbk6GvTwbOPen4q_VuQs35AC5c")
        if gemini_key:
            try:
                genai.configure(api_key=gemini_key)
                gemini_model = genai.GenerativeModel('gemini-pro')
            except Exception as e:
                st.warning(f"Gemini no disponible: {e}")
        
        logging.getLogger("ppocr").setLevel(logging.ERROR)
        return model_placas, model_vehiculos, ocr, gemini_model
    except Exception as e:
        st.error(f"Error cargando modelos: {e}")
        return None, None, None, None

# Función para cargar modelo de predicción de accidentes
@st.cache_resource
def load_accident_model():
    """Carga el modelo de predicción de severidad de accidentes"""
    try:
        model_path = os.path.join("predicciónAccidente", "modelo_accidentes.joblib")
        if os.path.exists(model_path):
            import joblib
            modelo = joblib.load(model_path)
            return modelo
        else:
            return None
    except Exception as e:
        st.error(f"Error cargando modelo de accidentes: {e}")
        return None

# Cargar modelos
with st.spinner("🔄 Cargando modelos de IA..."):
    model_placas, model_vehiculos, ocr, gemini_model = load_models()
    if model_placas:
        st.session_state.models_loaded = True
    
    # Cargar modelo de predicción de accidentes
    accident_model = load_accident_model()
    if accident_model:
        st.session_state.accident_model_loaded = True
    else:
        st.session_state.accident_model_loaded = False

# Título principal
st.markdown('<h1 class="main-title">🚗 Vigía Vial AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Sistema Inteligente de Monitoreo Vehicular - Vía Expresa de Perú</p>', unsafe_allow_html=True)

# Sidebar - Configuración
with st.sidebar:
    st.header("⚙️ Configuración")
    
    # Selector de fuente de video
    video_source = st.radio(
        "Fuente de Video",
        ["Cámara Web", "Archivo de Video", "📷 Probar con Imagen"],
        help="Selecciona la fuente de video para el análisis o prueba con una imagen"
    )
    
    camera_index = 0
    uploaded_file = None
    uploaded_image = None
    
    if video_source == "Cámara Web":
        camera_index = st.number_input("Índice de Cámara", min_value=0, max_value=10, value=0)
    elif video_source == "Archivo de Video":
        uploaded_file = st.file_uploader("Subir Video", type=['mp4', 'avi', 'mov'])
    else:  # Probar con Imagen
        uploaded_image = st.file_uploader(
            "📷 Subir Imagen para Probar", 
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Sube una imagen para probar el reconocimiento de placas"
        )
    
    # Configuración de detección
    st.subheader("🔍 Parámetros de Detección")
    report_interval = st.slider("Intervalo de Reportes (seg)", 10, 60, 30, 5)
    
    # Botones de control
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("▶️ Iniciar", type="primary", use_container_width=True):
            if st.session_state.models_loaded:
                st.session_state.is_running = True
                st.rerun()
            else:
                st.error("⚠️ Los modelos no están cargados")
    
    with col2:
        if st.button("⏹️ Detener", use_container_width=True):
            st.session_state.is_running = False
            st.rerun()
    
    # Estadísticas rápidas
    st.markdown("---")
    st.subheader("📊 Estadísticas Rápidas")
    st.metric("Vehículos Detectados", st.session_state.stats['total_vehicles'])
    st.metric("Infracciones", st.session_state.stats['violations'])
    st.metric("Multas Acumuladas", f"S/ {st.session_state.stats['total_fines']:.2f}")

# Contenido principal
if not st.session_state.models_loaded:
    st.error("❌ No se pudieron cargar los modelos. Verifica que 'best.pt' esté disponible.")
else:
    # Procesar imagen subida si existe
    if video_source == "📷 Probar con Imagen" and uploaded_image is not None:
        st.header("🔍 Análisis de Imagen")
        
        # Leer imagen
        image = Image.open(uploaded_image)
        image_np = np.array(image)
        
        # Convertir a BGR para OpenCV
        if len(image_np.shape) == 3:
            if image_np.shape[2] == 4:  # RGBA
                image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
            else:  # RGB
                image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
        
        col_img1, col_img2 = st.columns(2)
        
        with col_img1:
            st.subheader("📷 Imagen Original")
            st.image(image, use_container_width=True)
        
        with col_img2:
            st.subheader("🔍 Resultados de Detección")
            
            # Procesar imagen
            with st.spinner("🔄 Analizando imagen..."):
                # Detectar tipo de vehículo
                vehicle_type = get_vehicle_type(image_bgr, model_vehiculos)
                
                # Detectar placas (usar umbral por defecto del código)
                results = model_placas(image_bgr, verbose=False, conf=CONFIDENCE_THRESHOLD)
            
            # Crear copia para dibujar
            result_image = image_bgr.copy()
            result_image_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
            
            detections_found = []
            
            for result in results:
                for box in result.boxes:
                    if int(box.cls[0]) == 0 and box.conf[0] > CONFIDENCE_THRESHOLD:
                        x1, y1, x2, y2 = validate_coordinates(*map(int, box.xyxy[0]), image_bgr.shape)
                        
                        # Extraer región de la placa
                        crop = image_bgr[max(0,y1-15):min(image_bgr.shape[0],y2+15), 
                                       max(0,x1-15):min(image_bgr.shape[1],x2+15)]
                        
                        plate_text = ""
                        if crop.size > 0:
                            try:
                                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                                res_ocr = ocr.predict(crop_rgb)
                                plate_text = extract_plate_text(res_ocr)
                            except Exception as e:
                                plate_text = ""
                        
                        # Verificar restricciones
                        violation, violation_type = check_traffic_restrictions(
                            plate_text, vehicle_type
                        )
                        
                        # Dibujar en imagen
                        color = (255, 0, 0) if violation else (0, 255, 0)
                        cv2.rectangle(result_image_rgb, (x1, y1), (x2, y2), color, 3)
                        
                        label = f"{vehicle_type}: {plate_text}" if plate_text else f"{vehicle_type}..."
                        if violation:
                            label += " [INFRACCIÓN]"
                        
                        # Fondo para texto
                        (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                        cv2.rectangle(result_image_rgb, (x1, y1 - text_height - 10), 
                                    (x1 + text_width, y1), (0, 0, 0), -1)
                        cv2.putText(result_image_rgb, label, (x1, y1 - 5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        
                        # Guardar detección
                        detections_found.append({
                            'plate': plate_text if plate_text else "No detectada",
                            'vehicle_type': vehicle_type,
                            'confidence': float(box.conf[0]),
                            'violation': violation,
                            'violation_type': violation_type,
                            'bbox': [x1, y1, x2, y2]
                        })
            
            # Mostrar imagen con detecciones
            st.image(result_image_rgb, use_container_width=True, channels="RGB")
            
            # Mostrar resultados
            if detections_found:
                st.success(f"✅ Se encontraron {len(detections_found)} placa(s)")
                
                for i, det in enumerate(detections_found, 1):
                    with st.expander(f"🔍 Detección {i} - {det['plate']}", expanded=True):
                        col_det1, col_det2 = st.columns(2)
                        
                        with col_det1:
                            st.write("**Información del Vehículo:**")
                            st.write(f"- **Placa:** {det['plate']}")
                            st.write(f"- **Tipo:** {det['vehicle_type']}")
                            st.write(f"- **Confianza:** {det['confidence']:.2%}")
                        
                        with col_det2:
                            st.write("**Estado:**")
                            if det['violation']:
                                st.error("⚠️ **INFRACCIÓN DETECTADA**")
                                st.write(f"- {det['violation_type']}")
                            else:
                                st.success("✅ Sin infracciones")
                        
                        # Validar detección
                        plate_valid = det['plate'] and len(det['plate']) >= 3 and det['plate'] != "No detectada"
                        vehicle_valid = det['vehicle_type'] and det['vehicle_type'] not in ["Desconocido", "Escaneando..."]
                        
                        if plate_valid and vehicle_valid:
                            # Agregar a detecciones
                            detection_data = {
                                'plate': det['plate'],
                                'vehicle_type': det['vehicle_type'],
                                'timestamp': datetime.now().strftime("%H:%M:%S"),
                                'violation': det['violation'],
                                'violation_type': det['violation_type'],
                                'confidence': det['confidence']
                            }
                            
                            # Agregar a la lista de detecciones si no existe
                            if det['plate'] not in [d.get('plate') for d in st.session_state.detections]:
                                st.session_state.detections.append(detection_data)
                                
                                # Actualizar estadísticas
                                st.session_state.stats['total_vehicles'] += 1
                                st.session_state.stats['vehicles_by_type'][det['vehicle_type']] += 1
                                
                                if det['violation']:
                                    st.session_state.stats['violations'] += 1
                                    # Calcular multa según tipo de vehículo
                                    if det['vehicle_type'] == "Moto":
                                        st.session_state.stats['total_fines'] += 880.0
                                    elif det['vehicle_type'] == "Camion":
                                        st.session_state.stats['total_fines'] += 660.0
                                    else:
                                        st.session_state.stats['total_fines'] += 440.0
                            
                            # Generar reporte automáticamente
                            with st.spinner("📄 Generando reporte automáticamente..."):
                                if gemini_model:
                                    report = generate_vehicle_report(
                                        det['plate'], det['vehicle_type'],
                                        det['violation'], det['violation_type'], gemini_model
                                    )
                                else:
                                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                    report = generate_basic_report(
                                        det['plate'], det['vehicle_type'],
                                        det['violation'], det['violation_type'], timestamp
                                    )
                                
                                if report:
                                    filename = save_report(det['plate'], report)
                                    
                                    # Verificar que el reporte no exista ya
                                    report_exists = any(r.get('plate') == det['plate'] and 
                                                       (datetime.now() - r.get('timestamp', datetime.now())).seconds < 5 
                                                       for r in st.session_state.reports)
                                    
                                    if not report_exists:
                                        st.session_state.reports.append({
                                            'plate': det['plate'],
                                            'report': report,
                                            'filename': filename,
                                            'timestamp': datetime.now()
                                        })
                                    
                                    st.success(f"✅ Reporte generado y guardado: {filename}")
                                    
                                    with st.expander("📄 Ver Reporte Generado", expanded=False):
                                        st.text_area("", report, height=300, key=f"report_text_{i}")
                        elif not plate_valid and not vehicle_valid:
                            st.warning("⚠️ No se puede generar reporte: Falta placa y tipo de vehículo")
                        elif not plate_valid:
                            st.warning("⚠️ No se puede generar reporte: Placa no detectada correctamente")
                        elif not vehicle_valid:
                            st.warning("⚠️ No se puede generar reporte: Tipo de vehículo no detectado")
            else:
                st.warning("⚠️ No se detectaron placas en la imagen")
                st.info("💡 **Sugerencias:**")
                st.write("- Asegúrate de que la imagen tenga buena calidad")
                st.write("- La placa debe estar visible y legible")
                st.write("- Verifica que la imagen contenga un vehículo con placa visible")
        
        st.markdown("---")
    
    # Layout principal
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📹 Vista en Tiempo Real")
        video_placeholder = st.empty()
        status_placeholder = st.empty()
    
    with col2:
        st.subheader("🚦 Estado del Sistema")
        
        # Indicador de estado
        if st.session_state.is_running:
            st.markdown(
                '<div class="status-indicator" style="background: #4ECDC4;"></div>'
                '<span style="color: white;">Sistema Activo</span>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<div class="status-indicator" style="background: #ff6b6b;"></div>'
                '<span style="color: white;">Sistema Detenido</span>',
                unsafe_allow_html=True
            )
        
        # Última detección
        if st.session_state.detections:
            last_detection = st.session_state.detections[-1]
            st.markdown("### Última Detección")
            
            violation_class = "violation" if last_detection.get('violation') else ""
            st.markdown(
                f"""
                <div class="vehicle-card {violation_class}">
                    <strong>Placa:</strong> {last_detection.get('plate', 'N/A')}<br>
                    <strong>Tipo:</strong> {last_detection.get('vehicle_type', 'N/A')}<br>
                    <strong>Hora:</strong> {last_detection.get('timestamp', 'N/A')}
                </div>
                """,
                unsafe_allow_html=True
            )
            
            if last_detection.get('violation'):
                st.markdown(
                    f"""
                    <div class="violation-alert">
                        ⚠️ <strong>INFRACCIÓN DETECTADA</strong><br>
                        {last_detection.get('violation_type', '')}
                    </div>
                    """,
                    unsafe_allow_html=True
                )
    
    # Procesamiento de video (solo si no está en modo imagen)
    if st.session_state.is_running and video_source != "📷 Probar con Imagen":
        cap = None
        try:
            if video_source == "Cámara Web":
                cap = cv2.VideoCapture(camera_index)
            elif uploaded_file:
                # Guardar archivo temporalmente
                tfile = open("temp_video.mp4", "wb")
                tfile.write(uploaded_file.read())
                tfile.close()
                cap = cv2.VideoCapture("temp_video.mp4")
            
            if cap and cap.isOpened():
                frame_count = 0
                text_buffer = deque(maxlen=5)
                last_ocr_frame = -5
                last_report_time = {}
                
                while st.session_state.is_running and cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame_count += 1
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Detectar tipo de vehículo
                    if frame_count % 15 == 0:
                        current_vehicle_type = get_vehicle_type(frame, model_vehiculos)
                    else:
                        current_vehicle_type = "Escaneando..."
                    
                    # Detectar placas (usar umbral por defecto del código)
                    results = model_placas(frame, verbose=False, conf=CONFIDENCE_THRESHOLD)
                    current_text = ""
                    
                    for result in results:
                        for box in result.boxes:
                            if int(box.cls[0]) == 0 and box.conf[0] > CONFIDENCE_THRESHOLD:
                                x1, y1, x2, y2 = validate_coordinates(*map(int, box.xyxy[0]), frame.shape)
                                
                                # OCR
                                if (frame_count - last_ocr_frame) >= 5:
                                    crop = frame[max(0,y1-15):min(frame.shape[0],y2+15), 
                                                 max(0,x1-15):min(frame.shape[1],x2+15)]
                                    
                                    if crop.size > 0:
                                        is_blurry, _ = detect_blur(crop)
                                        if not is_blurry:
                                            try:
                                                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                                                res_ocr = ocr.predict(crop_rgb)
                                                txt = extract_plate_text(res_ocr)
                                                
                                                if len(txt) >= 3:
                                                    text_buffer.append(txt)
                                                    stable = get_stable_text(text_buffer, 2)
                                                    if stable:
                                                        current_text = stable
                                                        last_ocr_frame = frame_count
                                                        
                                                        # Verificar restricciones
                                                        violation, violation_type = check_traffic_restrictions(
                                                            current_text, current_vehicle_type
                                                        )
                                                        
                                                        # Guardar detección
                                                        detection = {
                                                            'plate': current_text,
                                                            'vehicle_type': current_vehicle_type,
                                                            'timestamp': datetime.now().strftime("%H:%M:%S"),
                                                            'violation': violation,
                                                            'violation_type': violation_type,
                                                            'confidence': float(box.conf[0])
                                                        }
                                                        
                                                        if current_text not in [d.get('plate') for d in st.session_state.detections[-10:]]:
                                                            st.session_state.detections.append(detection)
                                                            
                                                            # Actualizar estadísticas
                                                            st.session_state.stats['total_vehicles'] += 1
                                                            st.session_state.stats['vehicles_by_type'][current_vehicle_type] += 1
                                                            
                                                            if violation:
                                                                st.session_state.stats['violations'] += 1
                                                                # Calcular multa según tipo de vehículo
                                                                if current_vehicle_type == "Moto":
                                                                    st.session_state.stats['total_fines'] += 880.0
                                                                elif current_vehicle_type == "Camion":
                                                                    st.session_state.stats['total_fines'] += 660.0
                                                                else:
                                                                    st.session_state.stats['total_fines'] += 440.0
                                                        
                                                        # Generar reporte solo si hay placa Y tipo de vehículo detectados
                                                        plate_valid = current_text and len(current_text) >= 3
                                                        vehicle_valid = current_vehicle_type and current_vehicle_type not in ["Desconocido", "Escaneando..."]
                                                        
                                                        if plate_valid and vehicle_valid:
                                                            current_time = time.time()
                                                            if (current_text not in last_report_time or 
                                                                current_time - last_report_time.get(current_text, 0) >= report_interval):
                                                                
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
                                                                    filename = save_report(current_text, report)
                                                                    st.session_state.reports.append({
                                                                        'plate': current_text,
                                                                        'report': report,
                                                                        'filename': filename,
                                                                        'timestamp': datetime.now()
                                                                    })
                                                                
                                                                last_report_time[current_text] = current_time
                                            except Exception as e:
                                                pass
                                
                                # Dibujar en frame
                                violation, _ = check_traffic_restrictions(current_text, current_vehicle_type)
                                color = (255, 0, 0) if violation else (0, 255, 0)
                                
                                cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), color, 3)
                                
                                label = f"{current_vehicle_type}: {current_text}" if current_text else f"{current_vehicle_type}..."
                                if violation:
                                    label += " [INFRACCIÓN]"
                                
                                # Fondo para texto
                                (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                                cv2.rectangle(frame_rgb, (x1, y1 - text_height - 10), 
                                            (x1 + text_width, y1), (0, 0, 0), -1)
                                cv2.putText(frame_rgb, label, (x1, y1 - 5), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                    # Mostrar frame
                    frame_resized = cv2.resize(frame_rgb, (800, 600))
                    video_placeholder.image(frame_resized, channels="RGB", use_container_width=True)
                    
                    # Actualizar estado
                    status_placeholder.info(f"🔄 Procesando... Frame: {frame_count} | FPS: ~30")
                    
                    time.sleep(0.03)  # Control de velocidad
                    
                cap.release()
            else:
                st.error("❌ No se pudo abrir la fuente de video")
        except Exception as e:
            st.error(f"Error: {e}")
            st.session_state.is_running = False
    
    # Tabs para diferentes vistas
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Estadísticas", "🚗 Detecciones", "📄 Reportes", "📈 Gráficos", "🚑 Predicción de Accidentes"])
    
    with tab1:
        # Estadísticas principales
        col1, col2, col3, col4 = st.columns(4)
        
        total_reports = len(st.session_state.reports)
        total_detections = len(st.session_state.detections)
        
        with col1:
            st.metric("Total Vehículos", st.session_state.stats['total_vehicles'], 
                     delta=f"{total_reports} reportes históricos")
        
        with col2:
            st.metric("Infracciones", st.session_state.stats['violations'],
                     delta=f"{st.session_state.stats['violations']} detectadas")
        
        with col3:
            st.metric("Multas Acumuladas", f"S/ {st.session_state.stats['total_fines']:.2f}",
                     delta=f"S/ {st.session_state.stats['total_fines']:.2f}")
        
        with col4:
            violation_rate = (st.session_state.stats['violations'] / st.session_state.stats['total_vehicles'] * 100) if st.session_state.stats['total_vehicles'] > 0 else 0
            st.metric("Tasa de Infracción", f"{violation_rate:.1f}%")
        
        st.markdown("---")
        
        # Análisis histórico
        if st.session_state.reports:
            st.subheader("📊 Análisis Histórico")
            
            # Crear DataFrame con todos los reportes
            reports_data = []
            for r in st.session_state.reports:
                reports_data.append({
                    'Placa': r.get('plate', 'N/A'),
                    'Tipo': r.get('vehicle_type', 'N/A'),
                    'Fecha': r.get('timestamp', datetime.now()),
                    'Infracción': 'Sí' if r.get('violation') else 'No',
                    'Multa': r.get('fine_amount', 0.0),
                    'Tipo Infracción': r.get('violation_type', 'N/A')
                })
            
            df_reports = pd.DataFrame(reports_data)
            
            # Gráficos de análisis
            col_anal1, col_anal2 = st.columns(2)
            
            with col_anal1:
                # Gráfico de infracciones por día
                if 'Fecha' in df_reports.columns:
                    df_reports['Fecha'] = pd.to_datetime(df_reports['Fecha'])
                    df_reports['Día'] = df_reports['Fecha'].dt.date
                    
                    daily_violations = df_reports[df_reports['Infracción'] == 'Sí'].groupby('Día').size()
                    
                    if len(daily_violations) > 0:
                        fig_daily = go.Figure(data=[
                            go.Bar(
                                x=daily_violations.index.astype(str),
                                y=daily_violations.values,
                                marker_color='#ff6b6b',
                                text=daily_violations.values,
                                textposition='auto'
                            )
                        ])
                        fig_daily.update_layout(
                            title="Infracciones por Día",
                            xaxis_title="Fecha",
                            yaxis_title="Cantidad de Infracciones",
                            height=300
                        )
                        st.plotly_chart(fig_daily, use_container_width=True)
            
            with col_anal2:
                # Distribución de multas
                violations_df = df_reports[df_reports['Infracción'] == 'Sí']
                if len(violations_df) > 0:
                    fig_fines = go.Figure(data=[
                        go.Bar(
                            x=violations_df['Tipo'],
                            y=violations_df['Multa'],
                            marker_color='#f39c12',
                            text=[f"S/ {x:.2f}" for x in violations_df['Multa']],
                            textposition='auto'
                        )
                    ])
                    fig_fines.update_layout(
                        title="Multas por Tipo de Vehículo",
                        xaxis_title="Tipo de Vehículo",
                        yaxis_title="Monto (S/)",
                        height=300
                    )
                    st.plotly_chart(fig_fines, use_container_width=True)
            
            st.markdown("---")
            
            # Tabla resumen de reportes
            st.subheader("📋 Resumen de Reportes Históricos")
            
            # Filtros
            col_filt1, col_filt2, col_filt3 = st.columns(3)
            with col_filt1:
                filter_type = st.selectbox("Filtrar por Tipo", ["Todos"] + list(df_reports['Tipo'].unique()))
            with col_filt2:
                filter_violation = st.selectbox("Filtrar por Infracción", ["Todos", "Con Infracción", "Sin Infracción"])
            with col_filt3:
                sort_by = st.selectbox("Ordenar por", ["Fecha (Reciente)", "Fecha (Antiguo)", "Multa (Mayor)", "Multa (Menor)"])
            
            # Aplicar filtros
            filtered_df = df_reports.copy()
            if filter_type != "Todos":
                filtered_df = filtered_df[filtered_df['Tipo'] == filter_type]
            if filter_violation == "Con Infracción":
                filtered_df = filtered_df[filtered_df['Infracción'] == 'Sí']
            elif filter_violation == "Sin Infracción":
                filtered_df = filtered_df[filtered_df['Infracción'] == 'No']
            
            # Ordenar
            if sort_by == "Fecha (Reciente)":
                filtered_df = filtered_df.sort_values('Fecha', ascending=False)
            elif sort_by == "Fecha (Antiguo)":
                filtered_df = filtered_df.sort_values('Fecha', ascending=True)
            elif sort_by == "Multa (Mayor)":
                filtered_df = filtered_df.sort_values('Multa', ascending=False)
            elif sort_by == "Multa (Menor)":
                filtered_df = filtered_df.sort_values('Multa', ascending=True)
            
            # Mostrar tabla
            display_df = filtered_df[['Placa', 'Tipo', 'Fecha', 'Infracción', 'Multa']].copy()
            display_df['Fecha'] = display_df['Fecha'].dt.strftime('%Y-%m-%d %H:%M:%S')
            display_df['Multa'] = display_df['Multa'].apply(lambda x: f"S/ {x:.2f}" if x > 0 else "S/ 0.00")
            
            st.dataframe(display_df, use_container_width=True, hide_index=True)
            
            # Estadísticas adicionales
            st.markdown("---")
            col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
            
            with col_stat1:
                total_plates = df_reports['Placa'].nunique()
                st.metric("Placas Únicas", total_plates)
            
            with col_stat2:
                avg_fine = violations_df['Multa'].mean() if len(violations_df) > 0 else 0
                st.metric("Multa Promedio", f"S/ {avg_fine:.2f}")
            
            with col_stat3:
                max_fine = violations_df['Multa'].max() if len(violations_df) > 0 else 0
                st.metric("Multa Máxima", f"S/ {max_fine:.2f}")
            
            with col_stat4:
                total_fines_historical = violations_df['Multa'].sum() if len(violations_df) > 0 else 0
                st.metric("Total Multas Históricas", f"S/ {total_fines_historical:.2f}")
        else:
            st.info("📊 No hay reportes históricos disponibles. Los reportes se cargarán automáticamente cuando se generen.")
    
    with tab2:
        if st.session_state.detections:
            df = pd.DataFrame(st.session_state.detections)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No hay detecciones aún. Inicia el sistema para comenzar.")
    
    with tab3:
        st.subheader("📄 Reportes Generados")
        
        if st.session_state.reports:
            # Filtros y búsqueda
            col_search1, col_search2 = st.columns([3, 1])
            with col_search1:
                search_plate = st.text_input("🔍 Buscar por placa", placeholder="Ej: ABC123")
            with col_search2:
                show_all = st.checkbox("Mostrar todos", value=False)
            
            # Filtrar reportes
            filtered_reports = st.session_state.reports
            if search_plate:
                filtered_reports = [r for r in filtered_reports if search_plate.upper() in r.get('plate', '').upper()]
            
            # Limitar cantidad si no está marcado "mostrar todos"
            display_reports = filtered_reports if show_all else filtered_reports[:20]
            
            st.caption(f"Mostrando {len(display_reports)} de {len(filtered_reports)} reportes")
            
            # Mostrar reportes
            for i, report_data in enumerate(reversed(display_reports)):
                violation_icon = "🚨" if report_data.get('violation') else "✅"
                violation_status = "INFRACCIÓN" if report_data.get('violation') else "SIN INFRACCIÓN"
                
                with st.expander(
                    f"{violation_icon} {report_data.get('plate', 'N/A')} - {report_data.get('timestamp', datetime.now()).strftime('%Y-%m-%d %H:%M:%S')} - {violation_status}",
                    expanded=False
                ):
                    col_rep1, col_rep2 = st.columns([2, 1])
                    
                    with col_rep1:
                        st.text_area("Contenido del Reporte", report_data.get('report', ''), height=300, key=f"report_{i}")
                    
                    with col_rep2:
                        st.write("**Información:**")
                        st.write(f"- **Placa:** {report_data.get('plate', 'N/A')}")
                        st.write(f"- **Tipo:** {report_data.get('vehicle_type', 'N/A')}")
                        st.write(f"- **Fecha:** {report_data.get('timestamp', datetime.now()).strftime('%Y-%m-%d %H:%M:%S')}")
                        if report_data.get('violation'):
                            st.write(f"- **Infracción:** {report_data.get('violation_type', 'N/A')}")
                            st.write(f"- **Multa:** S/ {report_data.get('fine_amount', 0.0):.2f}")
                        if report_data.get('filename'):
                            st.caption(f"📁 {report_data['filename']}")
            
            if not show_all and len(filtered_reports) > 20:
                st.info(f"💡 Hay {len(filtered_reports) - 20} reportes más. Marca 'Mostrar todos' para verlos.")
        else:
            st.info("📄 No hay reportes generados aún. Los reportes se generarán automáticamente cuando se detecten vehículos.")
    
    with tab4:
        if st.session_state.stats['total_vehicles'] > 0:
            # Gráfico de tipos de vehículos
            vehicle_types = dict(st.session_state.stats['vehicles_by_type'])
            if vehicle_types:
                fig1 = px.pie(
                    values=list(vehicle_types.values()),
                    names=list(vehicle_types.keys()),
                    title="Distribución por Tipo de Vehículo",
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                st.plotly_chart(fig1, use_container_width=True)
            
            # Gráfico de infracciones vs normales
            if st.session_state.detections:
                violations_count = sum(1 for d in st.session_state.detections if d.get('violation'))
                normal_count = len(st.session_state.detections) - violations_count
                
                fig2 = go.Figure(data=[
                    go.Bar(x=['Sin Infracción', 'Con Infracción'],
                          y=[normal_count, violations_count],
                          marker_color=['#4ECDC4', '#ff6b6b'],
                          text=[normal_count, violations_count],
                          textposition='auto')
                ])
                fig2.update_layout(title="Infracciones Detectadas", yaxis_title="Cantidad")
                st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Inicia el sistema para ver gráficos y estadísticas.")
    
    with tab5:
        st.markdown("### 🚑 Predicción de Severidad de Accidentes")
        st.markdown("---")
        
        if not st.session_state.accident_model_loaded:
            st.error("❌ El modelo de predicción de accidentes no está disponible. Verifica que 'predicciónAccidente/modelo_accidentes.joblib' exista.")
        else:
            st.info("💡 Ingresa los datos del accidente para predecir su severidad y obtener recomendaciones de acción.")
            
            # Diccionario de opciones (igual que en consola.py)
            OPCIONES = {
                "Age_band_of_driver": {
                    "18-30": 0,
                    "31-50": 1,
                    "Mayor de 50": 2,
                    "Menor de 18": 3,
                    "Desconocido": 4
                },
                "Type_of_vehicle": {
                    "Automóvil": 0,
                    "Bajaj/MotoTaxi": 1,
                    "Bus": 2,
                    "Camión": 3,
                    "Motocicleta": 4,
                    "Otro": 5
                },
                "Light_conditions": {
                    "Oscuridad - con luces": 0,
                    "Oscuridad - sin luces": 1,
                    "Luz de Día (Daylight)": 3
                },
                "Weather_conditions": {
                    "Normal": 0,
                    "Lluvia (Raining)": 1,
                    "Niebla/Humo": 2,
                    "Viento Fuerte": 3
                },
                "Road_surface_conditions": {
                    "Seco": 0,
                    "Mojado/Húmedo": 2,
                    "Nieve/Hielo": 3
                }
            }
            
            # Formulario en columnas
            col_form1, col_form2 = st.columns(2)
            
            with col_form1:
                age_band = st.selectbox(
                    "👤 Edad del Conductor",
                    options=list(OPCIONES["Age_band_of_driver"].keys()),
                    help="Selecciona el rango de edad del conductor"
                )
                
                vehicle_type = st.selectbox(
                    "🚗 Tipo de Vehículo",
                    options=list(OPCIONES["Type_of_vehicle"].keys()),
                    help="Selecciona el tipo de vehículo involucrado"
                )
                
                light_conditions = st.selectbox(
                    "💡 Condiciones de Iluminación",
                    options=list(OPCIONES["Light_conditions"].keys()),
                    help="Condiciones de luz al momento del accidente"
                )
            
            with col_form2:
                weather_conditions = st.selectbox(
                    "🌤️ Condiciones Climáticas",
                    options=list(OPCIONES["Weather_conditions"].keys()),
                    help="Estado del clima al momento del accidente"
                )
                
                road_surface = st.selectbox(
                    "🛣️ Estado de la Vía",
                    options=list(OPCIONES["Road_surface_conditions"].keys()),
                    help="Condición de la superficie de la carretera"
                )
            
            # Botón de predicción
            st.markdown("---")
            if st.button("🔮 Predecir Severidad del Accidente", type="primary", use_container_width=True):
                # Preparar datos
                datos = {
                    'Age_band_of_driver': OPCIONES["Age_band_of_driver"][age_band],
                    'Type_of_vehicle': OPCIONES["Type_of_vehicle"][vehicle_type],
                    'Light_conditions': OPCIONES["Light_conditions"][light_conditions],
                    'Weather_conditions': OPCIONES["Weather_conditions"][weather_conditions],
                    'Road_surface_conditions': OPCIONES["Road_surface_conditions"][road_surface]
                }
                
                df_input = pd.DataFrame([datos])
                
                        # Realizar predicción
                with st.spinner("⏳ Analizando datos con IA..."):
                    accident_model = load_accident_model()
                    if accident_model:
                        prediccion = accident_model.predict(df_input)[0]
                        probs = accident_model.predict_proba(df_input)[0]
                        
                        # Mostrar resultado principal
                        st.markdown("---")
                        st.markdown("### 📊 Resultado de la Predicción")
                        
                        # Tarjeta de resultado según severidad
                        if prediccion == 0:  # Fatal
                            st.markdown(
                                """
                                <div style="background: linear-gradient(135deg, #c0392b 0%, #e74c3c 100%); 
                                            color: white; padding: 2rem; border-radius: 15px; 
                                            box-shadow: 0 8px 32px rgba(231, 76, 60, 0.4); 
                                            text-align: center; margin: 1rem 0;">
                                    <h2 style="color: white; margin: 0;">🚨 ALERTA ROJA: ACCIDENTE FATAL 🚨</h2>
                                    <p style="font-size: 1.2rem; margin-top: 1rem;">Severidad: FATAL</p>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                            st.error("**ACCIÓN INMEDIATA REQUERIDA:** Enviar soporte vital avanzado y policía de inmediato.")
                        elif prediccion == 1:  # Grave
                            st.markdown(
                                """
                                <div style="background: linear-gradient(135deg, #f39c12 0%, #e67e22 100%); 
                                            color: white; padding: 2rem; border-radius: 15px; 
                                            box-shadow: 0 8px 32px rgba(243, 156, 18, 0.4); 
                                            text-align: center; margin: 1rem 0;">
                                    <h2 style="color: white; margin: 0;">⚠️ ALERTA NARANJA: ACCIDENTE GRAVE ⚠️</h2>
                                    <p style="font-size: 1.2rem; margin-top: 1rem;">Severidad: GRAVE</p>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                            st.warning("**ACCIÓN REQUERIDA:** Enviar ambulancia y servicios de emergencia.")
                        else:  # Leve
                            st.markdown(
                                """
                                <div style="background: linear-gradient(135deg, #27ae60 0%, #2ecc71 100%); 
                                            color: white; padding: 2rem; border-radius: 15px; 
                                            box-shadow: 0 8px 32px rgba(46, 204, 113, 0.4); 
                                            text-align: center; margin: 1rem 0;">
                                    <h2 style="color: white; margin: 0;">✅ ALERTA VERDE: ACCIDENTE LEVE ✅</h2>
                                    <p style="font-size: 1.2rem; margin-top: 1rem;">Severidad: LEVE</p>
                                </div>
                                """,
                                unsafe_allow_html=True
                            )
                            st.success("**ACCIÓN SUGERIDA:** Solo asistencia de tránsito y grúa si es necesario.")
                        
                        # Mostrar probabilidades
                        st.markdown("---")
                        st.markdown("### 📈 Análisis de Riesgo Detallado")
                        
                        prob_fatal = probs[0]
                        prob_grave = probs[1]
                        prob_leve = probs[2]
                        
                        # Gráfico de barras de probabilidades
                        fig_probs = go.Figure(data=[
                            go.Bar(
                                x=['Fatal', 'Grave', 'Leve'],
                                y=[prob_fatal * 100, prob_grave * 100, prob_leve * 100],
                                marker_color=['#e74c3c', '#f39c12', '#2ecc71'],
                                text=[f'{prob_fatal*100:.1f}%', f'{prob_grave*100:.1f}%', f'{prob_leve*100:.1f}%'],
                                textposition='auto'
                            )
                        ])
                        fig_probs.update_layout(
                            title="Probabilidades de Severidad",
                            yaxis_title="Probabilidad (%)",
                            yaxis_range=[0, 100],
                            height=400
                        )
                        st.plotly_chart(fig_probs, use_container_width=True)
                        
                        # Métricas de probabilidad
                        col_prob1, col_prob2, col_prob3 = st.columns(3)
                        with col_prob1:
                            st.metric("💀 Riesgo Fatal", f"{prob_fatal*100:.1f}%", 
                                    delta=f"{prob_fatal*100:.1f}%", delta_color="inverse")
                        with col_prob2:
                            st.metric("🚑 Riesgo Grave", f"{prob_grave*100:.1f}%",
                                    delta=f"{prob_grave*100:.1f}%", delta_color="inverse")
                        with col_prob3:
                            st.metric("🛠️ Riesgo Leve", f"{prob_leve*100:.1f}%",
                                    delta=f"{prob_leve*100:.1f}%")
                        
                        # Análisis de riesgo total
                        riesgo_total = prob_fatal + prob_grave
                        st.markdown("---")
                        
                        if riesgo_total > 0.30:
                            st.markdown(
                                """
                                <div style="background: linear-gradient(135deg, #ff6b6b 0%, #ee5a6f 100%); 
                                            color: white; padding: 1.5rem; border-radius: 10px; 
                                            margin: 1rem 0;">
                                    <h3 style="color: white; margin: 0;">⚠️ ALERTA DE RIESGO SIGNIFICATIVO ⚠️</h3>
                                    <p style="margin-top: 0.5rem;">El riesgo de lesiones serias es del <strong>{:.1f}%</strong>, superando el umbral seguro del 30%.</p>
                                    <p style="margin: 0;"><strong>ACCIÓN RECOMENDADA:</strong> Enviar unidad preventiva y alerta médica.</p>
                                </div>
                                """.format(riesgo_total * 100),
                                unsafe_allow_html=True
                            )
                        else:
                            st.markdown(
                                """
                                <div style="background: linear-gradient(135deg, #4ECDC4 0%, #44a08d 100%); 
                                            color: white; padding: 1.5rem; border-radius: 10px; 
                                            margin: 1rem 0;">
                                    <h3 style="color: white; margin: 0;">✅ CONDICIONES BAJO CONTROL ✅</h3>
                                    <p style="margin-top: 0.5rem;">El riesgo de lesiones graves es bajo (<strong>{:.1f}%</strong>).</p>
                                    <p style="margin: 0;"><strong>ACCIÓN RECOMENDADA:</strong> Monitoreo estándar.</p>
                                </div>
                                """.format(riesgo_total * 100),
                                unsafe_allow_html=True
                            )
                        
                        # Resumen de datos ingresados
                        st.markdown("---")
                        with st.expander("📋 Resumen de Datos Ingresados", expanded=False):
                            st.write(f"- **Edad del Conductor:** {age_band}")
                            st.write(f"- **Tipo de Vehículo:** {vehicle_type}")
                            st.write(f"- **Iluminación:** {light_conditions}")
                            st.write(f"- **Clima:** {weather_conditions}")
                            st.write(f"- **Estado de la Vía:** {road_surface}")

