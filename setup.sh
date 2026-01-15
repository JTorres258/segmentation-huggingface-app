#!/bin/bash

# Define environment directory
VENV_DIR=".venv"

echo "Using python: $(which python3)"

# Check if .venv exists
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment in $VENV_DIR..."
    python3 -m venv $VENV_DIR
else
    echo "Virtual environment already exists."
fi

# Activate the virtual environment
# Note: This activation is valid for this script's execution context.
# To activate it in the user's shell source this script.
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "cygwin" || "$OSTYPE" == "win32" ]]; then
    # Windows (Git Bash or similar)
    source $VENV_DIR/Scripts/activate
else
    # Linux/Mac
    source $VENV_DIR/bin/activate
fi

echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo "Setup complete!"
echo "To activate manually run: source .venv/Scripts/activate (Windows) or source .venv/bin/activate (Linux)"
