# 🚗 Vigía Vial AI - Sistema Integral de Monitoreo y Predicción de Seguridad Vial

Sistema completo de detección vehicular con IA generativa y Machine Learning para monitoreo de tránsito en la Vía Expresa de Perú. Combina Deep Learning para detección en tiempo real, IA generativa para reportes inteligentes y modelos predictivos para análisis de riesgo de accidentes.

## ✨ Características Principales

### 🎥 Detección en Tiempo Real
- **Identificación Automática**: Vehículos y placas detectados con YOLOv8
- **OCR Avanzado**: Reconocimiento de placas con PaddleOCR
- **Clasificación de Vehículos**: Auto, Moto, Bus, Camión
- **Procesamiento de Video**: Análisis continuo desde cámara web o archivo

### 🤖 IA Generativa (Google Gemini)
- **Reportes Inteligentes**: Generación automática de reportes detallados
- **Análisis Contextual**: Interpretación de infracciones y normativas
- **Multas Calculadas**: Cálculo automático según reglamento peruano
- **Reportes Personalizados**: Contenido adaptado a cada situación

### 🚑 Predicción de Severidad de Accidentes
- **Modelo Predictivo ML**: Análisis de riesgo de accidentes
- **Clasificación de Severidad**: Fatal, Grave, Leve
- **Análisis de Probabilidades**: Distribución de riesgos
- **Recomendaciones de Acción**: Protocolos según severidad

### 📊 Interfaz Web Moderna (Streamlit)
- **Dashboard Interactivo**: Visualizaciones en tiempo real
- **Múltiples Pestañas**: Estadísticas, Detecciones, Reportes, Gráficos, Predicción
- **Análisis Histórico**: Carga automática de reportes previos
- **Filtros y Búsqueda**: Acceso rápido a información específica

### ⚠️ Detección de Infracciones
- **Verificación Automática**: Restricciones de Vía Expresa
- **Cálculo de Multas**: Según tipo de infracción
- **Puntos de Penalización**: Sistema de penalización automático
- **Alertas Visuales**: Indicadores en tiempo real

## 🚀 Inicio Rápido

### Requisitos
- **Python 3.8 o superior** instalado en el sistema
- **Modelo `best.pt`** en el directorio del proyecto (para detección de placas)
- **Modelo `yolov8n.pt`** (se descarga automáticamente)
- **Python agregado al PATH** del sistema

### Instalación y Ejecución

**Todo en un solo paso - El script instala dependencias automáticamente:**

1. **Ejecuta el script:**
   - **Windows CMD:** Doble clic en `ejecutar_app.bat`
   - **PowerShell:** Ejecuta `.\ejecutar_app.ps1`

2. **El script automáticamente:**
   - Busca Python en el sistema (`python`, `py`, `python3`)
   - Verifica e instala dependencias faltantes
   - Inicia la aplicación Streamlit
   - Abre el navegador en http://localhost:8501

**Nota:** La primera ejecución puede tardar varios minutos mientras se instalan las dependencias (especialmente PaddleOCR y PaddlePaddle).

3. **Accede a la interfaz:**
   - Se abrirá automáticamente en: **http://localhost:8501**
   - O navega manualmente a esa URL

### Scripts de Ejecución Rápida

- **Windows CMD:** Doble clic en `ejecutar_app.bat`
- **PowerShell:** Ejecuta `.\ejecutar_app.ps1`

## 📁 Estructura del Proyecto

```
Placas Vehiculares/
├── app_streamlit.py              # Aplicación web principal (Streamlit)
├── PlacasVehiculos.py            # Funciones de detección y procesamiento
├── ejecutar_app.bat              # Script de ejecución (CMD)
├── ejecutar_app.ps1              # Script de ejecución (PowerShell)
├── requirements.txt              # Dependencias del proyecto
├── best.pt                       # Modelo YOLO para detección de placas
├── yolov8n.pt                    # Modelo YOLO para detección de vehículos
├── README.md                     # Documentación completa
├── reportes_vehiculares/         # Carpeta de reportes generados (se crea automáticamente)
└── predicciónAccidente/          # Modelo de predicción de accidentes
    ├── modelo_accidentes.joblib  # Modelo entrenado de ML
    ├── consola.py                # Script original del modelo
    └── RTA-Dataset.xlsx          # Dataset de entrenamiento
```

## 🎯 Funcionalidades Detalladas

### 📊 Pestaña: Estadísticas
- **Métricas Principales**: Total vehículos, infracciones, multas acumuladas, tasa de infracción
- **Análisis Histórico**: 
  - Gráfico de infracciones por día
  - Distribución de multas por tipo de vehículo
  - Tabla resumen con filtros avanzados
- **Estadísticas Adicionales**:
  - Placas únicas detectadas
  - Multa promedio, máxima y total histórica
  - Filtros por tipo de vehículo e infracción
  - Ordenamiento por fecha o multa

### 🚗 Pestaña: Detecciones
- **Tabla Completa**: Todas las detecciones en tiempo real
- **Información Detallada**: Placa, tipo, hora, infracción, confianza
- **Actualización Automática**: Se actualiza con cada nueva detección

### 📄 Pestaña: Reportes
- **Visualización de Reportes**: Todos los reportes generados
- **Búsqueda por Placa**: Filtro rápido de reportes
- **Vista Expandida**: Contenido completo de cada reporte
- **Información Resumida**: Datos clave en panel lateral
- **Carga Histórica**: Reportes previos cargados automáticamente

### 📈 Pestaña: Gráficos
- **Distribución por Tipo**: Gráfico circular de tipos de vehículos
- **Infracciones vs Normales**: Comparación visual
- **Gráficos Interactivos**: Con Plotly para análisis detallado

### 🚑 Pestaña: Predicción de Accidentes
- **Formulario de Entrada**: 
  - Edad del conductor
  - Tipo de vehículo
  - Condiciones de iluminación
  - Condiciones climáticas
  - Estado de la vía
- **Predicción de Severidad**: 
  - Fatal (Alerta Roja)
  - Grave (Alerta Naranja)
  - Leve (Alerta Verde)
- **Análisis de Probabilidades**: 
  - Gráfico de barras interactivo
  - Métricas de riesgo detalladas
- **Recomendaciones de Acción**: Protocolos según severidad
- **Alerta de Riesgo**: Notificación si riesgo total > 30%

### 🎥 Vista en Tiempo Real
- **Video con Detecciones**: Marcado visual de placas y vehículos
- **Indicadores de Color**: 
  - Verde: Sin infracción
  - Rojo: Con infracción
- **Información Superpuesta**: Tipo de vehículo y placa detectada
- **Subida de Imágenes**: Prueba de detección con imágenes estáticas

## 📊 Restricciones Implementadas

### Vía Expresa de Perú

#### 🚫 MOTOCICLETAS - PROHIBIDAS
- Las motocicletas están **PROHIBIDAS** en la Vía Expresa en todo momento
- **Multa**: S/ 880.00
- **Puntos de penalización**: 30 puntos
- **Detección**: Siempre marcada como infracción

#### 🚛 CAMIONES - Horarios Permitidos
- **Permitidos**: 
  - 10:00-16:00 horas
  - 21:00-6:00 horas (día siguiente)
- **Prohibidos**: 
  - 6:00-10:00 horas (horas punta)
  - 16:00-21:00 horas (horas punta)
- **Multa por circular fuera de horario**: S/ 660.00
- **Puntos de penalización**: 25 puntos

#### 🔢 Restricción por Último Dígito
- **Aplica**: Lunes a Viernes
- **Horario**: 6:00-10:00 y 17:00-21:00
- **Restricciones por día**:
  - **Lunes**: Dígitos 1 y 2
  - **Martes**: Dígitos 3 y 4
  - **Miércoles**: Dígitos 5 y 6
  - **Jueves**: Dígitos 7 y 8
  - **Viernes**: Dígitos 9 y 0
  - **Sábado y Domingo**: Sin restricción
- **Multa**: S/ 440.00
- **Puntos de penalización**: 20 puntos

## ⚙️ Configuración

### Parámetros Ajustables

- **Intervalo de Reportes**: 10 - 60 segundos (default: 30)
- **Umbral de Confianza**: 0.50 (configurado en código)
- **Índice de Cámara**: 0, 1, 2... (configurable en código)

### Configuración de Gemini API (Opcional)

Para usar reportes con IA generativa:

1. **Obtén tu API Key:**
   - Visita: https://makersuite.google.com/app/apikey
   - Crea una nueva API key

2. **Configura la API Key:**
   
   **Opción A - Variable de entorno (Recomendado):**
   ```bash
   # Windows PowerShell
   $env:GEMINI_API_KEY="tu_api_key_aqui"
   
   # Windows CMD
   set GEMINI_API_KEY=tu_api_key_aqui
   ```
   
   **Opción B - Editar código:**
   - Abre `PlacasVehiculos.py` o `app_streamlit.py`
   - Busca la línea con `GEMINI_API_KEY`
   - Reemplaza con: `GEMINI_API_KEY = "tu_api_key_aqui"`

**Nota:** Sin API Key, el sistema funcionará con reportes básicos igualmente.

## 🔧 Dependencias

El proyecto utiliza las siguientes librerías principales:

- **ultralytics**: Detección de objetos (YOLOv8)
- **paddleocr**: Reconocimiento óptico de caracteres
- **opencv-python**: Procesamiento de imágenes y video
- **streamlit**: Interfaz web interactiva
- **google-generativeai**: IA generativa para reportes
- **plotly**: Gráficos interactivos
- **pandas**: Análisis de datos
- **joblib**: Carga de modelos ML
- **scikit-learn**: Machine Learning
- **numpy**: Operaciones numéricas

Todas las dependencias se instalan automáticamente al ejecutar el script.

## 🔧 Solución de Problemas

### Error: "Python no se reconoce"
- Verifica que Python esté instalado: `python --version`
- Asegúrate de que Python esté en el PATH del sistema
- Prueba con `py` o `python3` en lugar de `python`

### Error: "Streamlit no se reconoce"
- El script instala Streamlit automáticamente
- Si persiste, ejecuta manualmente: `pip install streamlit`

### Error: "No se puede abrir la cámara"
- Verifica que la cámara esté conectada y funcionando
- Prueba diferentes índices de cámara (0, 1, 2...)
- Cierra otras aplicaciones que usen la cámara

### Error: "best.pt no encontrado"
- Asegúrate de que el archivo `best.pt` esté en el directorio del proyecto
- Este es el modelo entrenado para detección de placas

### Puerto 8501 en uso
- Cierra otras instancias de Streamlit
- O usa otro puerto: `streamlit run app_streamlit.py --server.port 8502`

### Error: "No module named 'paddle'"
- El script instala `paddlepaddle` automáticamente
- Si persiste, ejecuta: `pip install paddlepaddle`

### Modelo de accidentes no carga
- Verifica que `predicciónAccidente/modelo_accidentes.joblib` exista
- La pestaña de predicción mostrará un mensaje si el modelo no está disponible

## 📝 Notas Importantes

- ✅ **No requiere entorno virtual** - Usa Python del sistema directamente
- 🌐 **Solo localhost** - La aplicación corre localmente en http://localhost:8501
- 🔄 **Auto-reload** - Los cambios se reflejan automáticamente
- 💾 **Persistencia** - Los reportes se guardan en `reportes_vehiculares/`
- 📊 **Carga Histórica** - Los reportes previos se cargan automáticamente al iniciar
- 🤖 **IA Generativa** - Reportes mejorados con Google Gemini (opcional)
- 🚑 **Predicción ML** - Modelo de Machine Learning para análisis de accidentes

## 🛑 Detener la Aplicación

Presiona `Ctrl + C` en la terminal donde se está ejecutando.

## 🚀 Funcionalidades Avanzadas

### Carga Automática de Reportes Históricos
- Al iniciar la aplicación, se cargan automáticamente todos los reportes de `reportes_vehiculares/`
- Las estadísticas se actualizan con datos históricos
- Análisis de tendencias y patrones temporales
- Búsqueda y filtrado avanzado de reportes

### Análisis Predictivo
- Predicción de severidad de accidentes basada en condiciones
- Análisis de probabilidades de riesgo
- Recomendaciones de acción según severidad
- Alertas preventivas cuando el riesgo es significativo

### Reportes Inteligentes
- Generación automática con IA generativa
- Cálculo de multas según reglamento peruano
- Detección de múltiples infracciones simultáneas
- Exportación automática a archivos de texto

## 🎓 Tecnologías Utilizadas

- **Deep Learning**: YOLOv8 para detección de objetos
- **Computer Vision**: OpenCV para procesamiento de imágenes
- **OCR**: PaddleOCR para reconocimiento de texto
- **IA Generativa**: Google Gemini para generación de reportes
- **Machine Learning**: Scikit-learn para predicción de accidentes
- **Web Framework**: Streamlit para interfaz interactiva
- **Visualización**: Plotly para gráficos interactivos

## 📈 Próximas Mejoras Sugeridas

- 🤖 Asistente virtual con IA (Chatbot)
- 📊 Análisis predictivo de tráfico
- 🚨 Detección de comportamiento peligroso
- 📝 Clasificación automática de infracciones
- 💬 Análisis de sentimientos y resúmenes automáticos
- 🎯 Recomendaciones inteligentes de rutas
- 🔍 Detección de anomalías en patrones de tráfico

## 🚀 ¡Listo para Usar!

Una vez ejecutando, podrás:
- ✅ Monitorear vehículos en tiempo real
- ✅ Detectar infracciones automáticamente
- ✅ Generar reportes con IA generativa
- ✅ Ver estadísticas y gráficos históricos
- ✅ Predecir severidad de accidentes
- ✅ Analizar tendencias y patrones
- ✅ Exportar reportes automáticamente

---

**Desarrollado para el monitoreo inteligente de tránsito vehicular con tecnologías de Deep Learning y Machine Learning**

**Versión**: 2.0  
**Última actualización**: Noviembre 2024
