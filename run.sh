#!/bin/bash

# Advanced Book Recognition System - Quick Start Script
# This script helps you quickly launch the application

echo "=========================================="
echo "  Advanced Book Recognition System"
echo "=========================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "❌ Virtual environment not found!"
    echo "Please run setup first:"
    echo "  python -m venv venv"
    echo "  source venv/bin/activate  (Linux/Mac)"
    echo "  venv\\Scripts\\activate  (Windows)"
    echo "  pip install -r requirements.txt"
    exit 1
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."

if [[ "$OSTYPE" == "msys" ]] || [[ "$OSTYPE" == "win32" ]]; then
    # Windows
    source venv/Scripts/activate
else
    # Linux/Mac
    source venv/bin/activate
fi

# Check if dependencies are installed
echo "🔍 Checking dependencies..."
python -c "import streamlit" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Dependencies not installed!"
    echo "Installing requirements..."
    pip install -r requirements.txt
fi

echo "✅ Dependencies OK"
echo ""

# Launch Streamlit app
echo "🚀 Launching Book Recognition System..."
echo ""
echo "📍 Opening browser at http://localhost:8501"
echo ""
echo "⚠️  Press Ctrl+C to stop the application"
echo ""

streamlit run frontend/streamlit_app.py
