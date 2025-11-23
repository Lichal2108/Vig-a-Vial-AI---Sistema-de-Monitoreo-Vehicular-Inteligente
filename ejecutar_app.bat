@echo off
setlocal enabledelayedexpansion
title Vigia Vial AI - Iniciando Aplicacion

REM Cambiar al directorio del script
cd /d "%~dp0"

echo ========================================
echo   VIGIA VIAL AI - Iniciando Aplicacion
echo ========================================
echo.

REM Buscar Python en diferentes ubicaciones
set PYTHON_CMD=
set PYTHON_FOUND=0

echo [INFO] Buscando Python en el sistema...
echo.

REM Probar python
python --version >nul 2>&1
if %errorlevel% equ 0 (
    python -c "print('OK')" >nul 2>&1
    if !errorlevel! equ 0 (
        set PYTHON_CMD=python
        set PYTHON_FOUND=1
        goto :found_python
    )
)

REM Probar py launcher
py --version >nul 2>&1
if %errorlevel% equ 0 (
    py -c "print('OK')" >nul 2>&1
    if !errorlevel! equ 0 (
        set PYTHON_CMD=py
        set PYTHON_FOUND=1
        goto :found_python
    )
)

REM Probar python3
python3 --version >nul 2>&1
if %errorlevel% equ 0 (
    python3 -c "print('OK')" >nul 2>&1
    if !errorlevel! equ 0 (
        set PYTHON_CMD=python3
        set PYTHON_FOUND=1
        goto :found_python
    )
)

if !PYTHON_FOUND! equ 0 (
    echo ========================================
    echo [ERROR] Python no encontrado en el sistema
    echo ========================================
    echo.
    echo Por favor instala Python desde: https://www.python.org/downloads/
    echo Asegurate de marcar "Add Python to PATH" durante la instalacion
    echo.
    echo Presiona cualquier tecla para salir...
    pause >nul
    exit /b 1
)

:found_python
echo [OK] Python encontrado: !PYTHON_CMD!
!PYTHON_CMD! --version
echo.

REM Verificar e instalar dependencias
echo [1/3] Verificando e instalando dependencias...
echo.

REM Verificar si opencv-python esta instalado
!PYTHON_CMD! -c "import cv2" >nul 2>&1
if !errorlevel! neq 0 (
    echo [INFO] Instalando dependencias faltantes
    echo Esto puede tardar varios minutos en la primera ejecucion
    echo.
    
    echo [INFO] Instalando pip...
    !PYTHON_CMD! -m pip install --upgrade pip --quiet --disable-pip-version-check
    if !errorlevel! neq 0 (
        echo [ERROR] No se pudo actualizar pip
    )
    
    echo [INFO] Instalando opencv-python...
    !PYTHON_CMD! -m pip install opencv-python --quiet --disable-pip-version-check
    if !errorlevel! neq 0 echo [ADVERTENCIA] Error instalando opencv-python
    
    echo [INFO] Instalando numpy...
    !PYTHON_CMD! -m pip install numpy --quiet --disable-pip-version-check
    if !errorlevel! neq 0 echo [ADVERTENCIA] Error instalando numpy
    
    echo [INFO] Instalando streamlit...
    !PYTHON_CMD! -m pip install streamlit --quiet --disable-pip-version-check
    if !errorlevel! neq 0 echo [ADVERTENCIA] Error instalando streamlit
    
    echo [INFO] Instalando plotly...
    !PYTHON_CMD! -m pip install plotly --quiet --disable-pip-version-check
    if !errorlevel! neq 0 echo [ADVERTENCIA] Error instalando plotly
    
    echo [INFO] Instalando pandas...
    !PYTHON_CMD! -m pip install pandas --quiet --disable-pip-version-check
    if !errorlevel! neq 0 echo [ADVERTENCIA] Error instalando pandas
    
    echo [INFO] Instalando Pillow...
    !PYTHON_CMD! -m pip install Pillow --quiet --disable-pip-version-check
    if !errorlevel! neq 0 echo [ADVERTENCIA] Error instalando Pillow
    
    echo [INFO] Instalando ultralytics...
    !PYTHON_CMD! -m pip install ultralytics --quiet --disable-pip-version-check
    if !errorlevel! neq 0 echo [ADVERTENCIA] Error instalando ultralytics
    
    echo [INFO] Instalando paddlepaddle (requerido para PaddleOCR)
    echo [NOTA] Esto puede tardar varios minutos
    !PYTHON_CMD! -m pip install paddlepaddle --quiet --disable-pip-version-check
    if !errorlevel! neq 0 echo [ADVERTENCIA] Error instalando paddlepaddle
    
    echo [INFO] Instalando paddleocr...
    !PYTHON_CMD! -m pip install paddleocr --quiet --disable-pip-version-check
    if !errorlevel! neq 0 echo [ADVERTENCIA] Error instalando paddleocr
    
    echo [INFO] Instalando google-generativeai...
    !PYTHON_CMD! -m pip install google-generativeai --quiet --disable-pip-version-check
    if !errorlevel! neq 0 echo [ADVERTENCIA] Error instalando google-generativeai
    
    echo.
    echo [OK] Proceso de instalacion completado
) else (
    echo [OK] Dependencias ya instaladas
)

echo.

REM Verificar que streamlit este instalado
!PYTHON_CMD! -c "import streamlit" >nul 2>&1
if !errorlevel! neq 0 (
    echo [INFO] Instalando Streamlit...
    !PYTHON_CMD! -m pip install streamlit --quiet --disable-pip-version-check
)

echo.

REM Verificar que el modelo existe
if not exist "best.pt" (
    echo [ADVERTENCIA] El archivo best.pt no se encuentra en el directorio
    echo La aplicacion puede no funcionar correctamente sin el modelo
    echo.
)

REM Verificar que app_streamlit.py existe
if not exist "app_streamlit.py" (
    echo ========================================
    echo [ERROR] El archivo app_streamlit.py no se encuentra
    echo ========================================
    echo.
    echo Asegurate de estar en el directorio correcto del proyecto.
    echo.
    echo Presiona cualquier tecla para salir...
    pause >nul
    exit /b 1
)

REM Ejecutar aplicacion
echo [2/3] Iniciando aplicacion Streamlit...
echo.
echo ========================================
echo La aplicacion se abrira automaticamente en: http://localhost:8501
echo Presiona Ctrl+C para detener la aplicacion
echo ========================================
echo.

REM Ejecutar streamlit y capturar errores
!PYTHON_CMD! -m streamlit run app_streamlit.py

set STREAMLIT_ERROR=!errorlevel!

if !STREAMLIT_ERROR! neq 0 (
    echo.
    echo ========================================
    echo [ERROR] Error al ejecutar la aplicacion
    echo ========================================
    echo.
    echo Codigo de error: !STREAMLIT_ERROR!
    echo.
    echo Posibles causas:
    echo - Faltan dependencias (ejecuta: !PYTHON_CMD! -m pip install -r requirements.txt)
    echo - El archivo app_streamlit.py tiene errores
    echo - Puerto 8501 esta en uso
    echo - Error en el codigo Python
    echo.
    echo Para mas detalles, revisa los mensajes de error arriba.
    echo.
)

echo.
echo ========================================
echo La aplicacion se ha cerrado.
echo ========================================
echo.
echo Presiona cualquier tecla para salir...
pause >nul
