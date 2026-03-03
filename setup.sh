#!/bin/bash
# Script di setup per Linux/Mac

echo "Setting up Image Classifier project..."

# Crea virtual environment
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Installa dipendenze
pip install -r requirements.txt

# Crea directory se necessario
mkdir -p data/categories/train data/categories/validation
mkdir -p data/components/train data/components/validation
mkdir -p models_saved/categories models_saved/components
mkdir -p logs

echo "✅ Setup completato!"
echo "Attiva l'ambiente virtuale con: source venv/bin/activate"
echo "Poi esegui: python scripts/train_categories.py"
