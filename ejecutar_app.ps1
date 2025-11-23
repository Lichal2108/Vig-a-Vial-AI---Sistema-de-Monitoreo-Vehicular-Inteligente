# Script PowerShell para ejecutar la aplicación Streamlit
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  VIGIA VIAL AI - Iniciando Aplicacion" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Buscar Python
$pythonCmd = $null

if (Get-Command python -ErrorAction SilentlyContinue) {
    $pythonCmd = "python"
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $pythonCmd = "py"
} elseif (Get-Command python3 -ErrorAction SilentlyContinue) {
    $pythonCmd = "python3"
} else {
    Write-Host "[ERROR] Python no encontrado en el sistema" -ForegroundColor Red
    Write-Host "Por favor instala Python desde: https://www.python.org/downloads/" -ForegroundColor Yellow
    Write-Host "Asegurate de marcar 'Add Python to PATH' durante la instalacion" -ForegroundColor Yellow
    pause
    exit 1
}

Write-Host "[OK] Python encontrado: $pythonCmd" -ForegroundColor Green
Write-Host ""

# Verificar e instalar dependencias
Write-Host "[1/3] Verificando e instalando dependencias..." -ForegroundColor Yellow
Write-Host ""

# Verificar si opencv-python esta instalado
$checkOpencv = & $pythonCmd -c "import cv2" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[INFO] Instalando dependencias faltantes..." -ForegroundColor Yellow
    Write-Host "Esto puede tardar varios minutos en la primera ejecucion..." -ForegroundColor Yellow
    Write-Host ""
    
    & $pythonCmd -m pip install --upgrade pip --quiet
    & $pythonCmd -m pip install opencv-python --quiet
    & $pythonCmd -m pip install numpy --quiet
    & $pythonCmd -m pip install streamlit --quiet
    & $pythonCmd -m pip install plotly --quiet
    & $pythonCmd -m pip install pandas --quiet
    & $pythonCmd -m pip install Pillow --quiet
    & $pythonCmd -m pip install ultralytics --quiet
    & $pythonCmd -m pip install paddlepaddle --quiet
    & $pythonCmd -m pip install paddleocr --quiet
    & $pythonCmd -m pip install google-generativeai --quiet
    
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "[ERROR] Error al instalar dependencias" -ForegroundColor Red
        Write-Host "Intenta instalar manualmente: $pythonCmd -m pip install -r requirements.txt" -ForegroundColor Yellow
        Write-Host ""
        pause
        exit 1
    }
    
    Write-Host "[OK] Dependencias instaladas correctamente" -ForegroundColor Green
} else {
    Write-Host "[OK] Dependencias ya instaladas" -ForegroundColor Green
}

Write-Host ""

# Verificar que streamlit este instalado
$checkStreamlit = & $pythonCmd -c "import streamlit" 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "[INFO] Instalando Streamlit..." -ForegroundColor Yellow
    & $pythonCmd -m pip install streamlit --quiet
}

Write-Host ""

# Verificar que el modelo existe
if (-not (Test-Path "best.pt")) {
    Write-Host "[ADVERTENCIA] El archivo best.pt no se encuentra en el directorio" -ForegroundColor Yellow
    Write-Host "La aplicacion puede no funcionar correctamente sin el modelo" -ForegroundColor Yellow
    Write-Host ""
}

# Ejecutar aplicación
Write-Host "[2/3] Iniciando aplicacion Streamlit..." -ForegroundColor Yellow
Write-Host ""
Write-Host "La aplicacion se abrira automaticamente en: http://localhost:8501" -ForegroundColor Green
Write-Host "Presiona Ctrl+C para detener la aplicacion" -ForegroundColor Yellow
Write-Host ""

& $pythonCmd -m streamlit run app_streamlit.py

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "[ERROR] Error al ejecutar la aplicacion" -ForegroundColor Red
    Write-Host "Verifica que todas las dependencias esten instaladas" -ForegroundColor Yellow
    Write-Host ""
    pause
    exit 1
}

