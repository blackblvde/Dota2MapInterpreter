$ErrorActionPreference = 'Stop'

$buildPython = '.venv-ocr\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $buildPython)) {
    py -3.12 -m venv .venv-ocr
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 is required for the build.' }
}

$requiredModels = @(
    'models\cyrillic_PP-OCRv6_medium_rec.onnx',
    'models\PP-OCRv6_rec_small.onnx'
)
foreach ($model in $requiredModels) {
    if (-not (Test-Path -LiteralPath $model)) { throw "Required OCR model is missing: $model" }
}
if (-not (Test-Path -LiteralPath 'assets\app_icon.ico')) { throw 'Application icon is missing: assets\app_icon.ico' }

& $buildPython -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('pip') else 1)"
if ($LASTEXITCODE -ne 0) {
    & $buildPython -m ensurepip --upgrade
    if ($LASTEXITCODE -ne 0) { throw 'Could not bootstrap pip in the build environment.' }
}

$dependencyCheck = "import importlib.util,sys; names=('PySide6','mss','cv2','numpy','rapidocr','onnxruntime','PyInstaller'); sys.exit(0 if all(importlib.util.find_spec(name) for name in names) else 1)"
& $buildPython -c $dependencyCheck
if ($LASTEXITCODE -ne 0) {
    & $buildPython -m pip install -r requirements.txt PyInstaller
    if ($LASTEXITCODE -ne 0) { throw 'Could not install build dependencies.' }
}

& $buildPython -m PyInstaller --noconfirm --clean --windowed --onefile `
    --name DotaMapInterpreter `
    --icon '.\assets\app_icon.ico' `
    --collect-all rapidocr `
    --add-data '.\assets\app_icon.ico;assets' `
    --add-data '.\models\cyrillic_PP-OCRv6_medium_rec.onnx;models' `
    --add-data '.\models\PP-OCRv6_rec_small.onnx;models' `
    main.py
if ($LASTEXITCODE -ne 0) { throw 'The executable build failed.' }

Write-Host "Executable created: $((Resolve-Path 'dist\DotaMapInterpreter.exe').Path)"
