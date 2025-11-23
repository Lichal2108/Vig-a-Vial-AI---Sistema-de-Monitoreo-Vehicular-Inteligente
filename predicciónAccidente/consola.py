import joblib
import pandas as pd
import time

# --- 1. CARGAR EL MODELO ---
print("🔄 Iniciando sistema...")
try:
    modelo = joblib.load('modelo_accidentes.joblib')
    print("✅ Cerebro cargado. Listo para predecir.\n")
except FileNotFoundError:
    print("❌ ERROR: No encuentro 'modelo_accidentes.joblib'.")
    exit()

# ==============================================================================
# 📝 DICCIONARIO DE OPCIONES (¡VERIFICA ESTOS NÚMEROS CON TU ENTRENAMIENTO!)
# Formato: "Texto que sale en pantalla": Número_Real_Del_Modelo
# ==============================================================================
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
    },
    "Type_of_collision": {
        "Choque con vehículo": 0,
        "Choque con animal": 1,
        "Atropello peatón": 2,
        "Vuelco": 3
    }
}

# Función auxiliar para mostrar menú y pedir dato
def pedir_opcion(nombre_atributo, diccionario):
    print(f"\n🔹 SELECCIONA: {nombre_atributo.upper()}")
    print("-" * 30)
    
    # Mostrar lista de opciones
    lista_valores = list(diccionario.items())
    for i, (texto, valor_real) in enumerate(lista_valores):
        print(f"   [{i}] {texto}") # Mostramos un índice simple 0, 1, 2...
    
    while True:
        try:
            seleccion = int(input("   👉 Ingresa el número de la opción: "))
            if 0 <= seleccion < len(lista_valores):
                # Retornamos el VALOR REAL que necesita el modelo
                texto_elegido, valor_para_modelo = lista_valores[seleccion]
                print(f"   ✅ Seleccionaste: {texto_elegido}")
                return valor_para_modelo
            else:
                print("   ⚠️ Opción no válida. Intenta de nuevo.")
        except ValueError:
            print("   ⚠️ Por favor, escribe un número.")

# ==============================================================================
# 🚀 FLUJO PRINCIPAL DEL PROGRAMA
# ==============================================================================

print("=========================================")
print("🚑 SISTEMA DE PREDICCIÓN DE SEVERIDAD")
print("=========================================")

# Recolectamos los datos usando el menú
datos = {}
datos['Age_band_of_driver']      = pedir_opcion("Edad del Conductor", OPCIONES["Age_band_of_driver"])
datos['Type_of_vehicle']         = pedir_opcion("Tipo de Vehículo", OPCIONES["Type_of_vehicle"])
datos['Light_conditions']        = pedir_opcion("Iluminación", OPCIONES["Light_conditions"])
datos['Weather_conditions']      = pedir_opcion("Clima", OPCIONES["Weather_conditions"])
datos['Road_surface_conditions'] = pedir_opcion("Estado de la Vía", OPCIONES["Road_surface_conditions"])
#datos['Type_of_collision']       = pedir_opcion("Tipo de Choque", OPCIONES["Type_of_collision"])

# Crear DataFrame
df_input = pd.DataFrame([datos])

print("\n" + "="*40)
print("⏳ Procesando datos con IA...")
time.sleep(1.5) # Pequeña pausa dramática para la presentación

# Predicción
prediccion = modelo.predict(df_input)[0]

print("="*40)
print(f"🤖 RESULTADO FINAL (Código {prediccion}):")

# Interpretación (Ajusta esto según tus resultados de entrenamiento)
# 0 suele ser Fatal, 1 Grave, 2 Leve (Orden alfabético en inglés)
if prediccion == 0:
    print("\n🚨  ¡ALERTA ROJA: ACCIDENTE FATAL!  🚨")
    print(">> Acción sugerida: Enviar soporte vital avanzado y policía.")
elif prediccion == 1:
    print("\n⚠️  ALERTA NARANJA: ACCIDENTE GRAVE  ⚠️")
    print(">> Acción sugerida: Enviar ambulancia.")
else:
    print("\n✅  ALERTA VERDE: ACCIDENTE LEVE  ✅")
    print(">> Acción sugerida: Solo asistencia de tránsito/grúa.")
print("\n" + "="*40)
print("⏳ Procesando probabilidades de riesgo...")
time.sleep(1.5) 

# --- AQUÍ ESTÁ LA MAGIA: Usamos predict_proba en vez de predict ---
probs = modelo.predict_proba(df_input)[0]

# Asumiendo que el orden de clases es 0=Fatal, 1=Grave, 2=Leve
# (Esto suele ser así por orden alfabético: Fatal, Serious, Slight)
prob_fatal = probs[0] 
prob_grave = probs[1] 
prob_leve  = probs[2] 

print("="*40)
print(f"📊 ANÁLISIS DE RIESGO DETALLADO:")
# Mostramos las barras de progreso visuales
print(f"   💀 Riesgo Fatal:  {prob_fatal:.1%}  " + ("█" * int(prob_fatal*20)))
print(f"   🚑 Riesgo Grave:  {prob_grave:.1%}  " + ("█" * int(prob_grave*20)))
print(f"   🛠️ Riesgo Leve:   {prob_leve:.1%}  " + ("█" * int(prob_leve*20)))
print("-" * 40)

# --- LÓGICA DE SEGURIDAD VIAL ---
# Si la suma de riesgo (Fatal + Grave) supera el 30%, activamos protocolo.
# Esto es lo que hacen los sistemas reales: son sensibles al peligro.
riesgo_total = prob_fatal + prob_grave

if riesgo_total > 0.30: # Umbral de sensibilidad (30%)
    print("\n⚠️  ALERTA DE RIESGO SIGNIFICATIVO  ⚠️")
    print(f">> El riesgo de lesiones serias es del {riesgo_total:.1%}, superando el umbral seguro.")
    print(">> ACCIÓN RECOMENDADA: Enviar unidad preventiva y alerta médica.")
else:
    print("\n✅  CONDICIONES BAJO CONTROL  ✅")
    print(">> El riesgo de lesiones graves es bajo.")
    print(">> ACCIÓN RECOMENDADA: Monitoreo estándar.")
print("="*40)

input("\nPresiona ENTER para salir...")