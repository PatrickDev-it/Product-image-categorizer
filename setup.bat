@echo off
REM Script di setup per Windows

echo Setting up Image Classifier project...

REM Crea virtual environment
python -m venv venv
call venv\Scripts\activate.bat

REM Upgrade pip
python -m pip install --upgrade pip

REM Installa dipendenze
pip install -r requirements.txt

REM Crea directory se necessario
if not exist "data\categories\train" mkdir data\categories\train
if not exist "data\categories\validation" mkdir data\categories\validation
if not exist "data\components\train" mkdir data\components\train
if not exist "data\components\validation" mkdir data\components\validation
if not exist "models_saved\categories" mkdir models_saved\categories
if not exist "models_saved\components" mkdir models_saved\components
if not exist "logs" mkdir logs

echo.
echo ✅ Setup completato!
echo Attiva l'ambiente virtuale con: venv\Scripts\activate.bat
echo Poi esegui: python scripts\train_categories.py
