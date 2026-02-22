# VS Code Setup Guide

## Prerequisites

1. **VS Code Installation**
   - Download from: https://code.visualstudio.com/
   - Install with default settings

2. **Python Installation**
   - Python 3.9 or higher
   - Download from: https://www.python.org/downloads/
   - ⚠️ **Important**: Check "Add Python to PATH" during installation

## Step-by-Step Setup

### 1. Open Project in VS Code

```bash
# Navigate to project directory
cd path/to/book_recognition_system

# Open in VS Code
code .
```

Or from VS Code: File → Open Folder → Select `book_recognition_system`

### 2. Install Python Extension

1. Click Extensions icon (Ctrl+Shift+X)
2. Search for "Python"
3. Install "Python" by Microsoft
4. Install "Pylance" (usually auto-installed)

### 3. Create Virtual Environment

**Option A: VS Code Command Palette**
1. Press `Ctrl+Shift+P` (Cmd+Shift+P on Mac)
2. Type "Python: Create Environment"
3. Select "Venv"
4. Choose Python 3.9+ interpreter
5. Select `requirements.txt` when prompted

**Option B: Terminal**
```bash
# In VS Code terminal (Ctrl+`)
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate
```

### 4. Select Python Interpreter

1. Press `Ctrl+Shift+P`
2. Type "Python: Select Interpreter"
3. Choose `./venv/bin/python` (or `.\venv\Scripts\python.exe` on Windows)

### 5. Install Dependencies

```bash
# Make sure virtual environment is activated
pip install --upgrade pip
pip install -r requirements.txt
```

This will take 5-10 minutes. Expected output:
```
Installing collected packages: ...
Successfully installed streamlit-1.28.1 ...
```

### 6. Configure VS Code Settings

Create `.vscode/settings.json`:

```json
{
    "python.defaultInterpreterPath": "${workspaceFolder}/venv/bin/python",
    "python.formatting.provider": "black",
    "python.linting.enabled": true,
    "python.linting.pylintEnabled": true,
    "editor.formatOnSave": true,
    "files.exclude": {
        "**/__pycache__": true,
        "**/*.pyc": true
    },
    "terminal.integrated.env.windows": {
        "PYTHONPATH": "${workspaceFolder}"
    },
    "terminal.integrated.env.linux": {
        "PYTHONPATH": "${workspaceFolder}"
    }
}
```

### 7. Install Optional Tools

**Recommended Extensions:**
- Python Test Explorer
- autoDocstring
- GitLens (if using git)
- Better Comments

**Install from terminal:**
```bash
# Code formatter
pip install black

# Linter
pip install pylint
```

## Running the Application

### Method 1: VS Code Tasks (Recommended)

Create `.vscode/tasks.json`:

```json
{
    "version": "2.0.0",
    "tasks": [
        {
            "label": "Run Book Recognition System",
            "type": "shell",
            "command": "${workspaceFolder}/venv/bin/python",
            "args": [
                "-m",
                "streamlit",
                "run",
                "frontend/streamlit_app.py"
            ],
            "windows": {
                "command": "${workspaceFolder}\\venv\\Scripts\\python.exe"
            },
            "group": {
                "kind": "build",
                "isDefault": true
            },
            "presentation": {
                "reveal": "always",
                "panel": "new"
            }
        }
    ]
}
```

Run with: `Ctrl+Shift+B` (Run Build Task)

### Method 2: Integrated Terminal

```bash
# Open terminal (Ctrl+`)
streamlit run frontend/streamlit_app.py
```

### Method 3: Run Script

```bash
# Windows
./run.bat

# Linux/Mac
chmod +x run.sh
./run.sh
```

## Debugging

### 1. Configure Launch Settings

Create `.vscode/launch.json`:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Debug Streamlit App",
            "type": "python",
            "request": "launch",
            "module": "streamlit",
            "args": [
                "run",
                "frontend/streamlit_app.py",
                "--server.port=8501"
            ],
            "console": "integratedTerminal",
            "justMyCode": false
        },
        {
            "name": "Test Pipeline",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/test_pipeline.py",
            "console": "integratedTerminal"
        }
    ]
}
```

### 2. Set Breakpoints

- Click left margin next to line numbers
- Red dots appear
- Press F5 to start debugging

### 3. Debug Console

- View variables
- Execute Python code
- Step through execution

## Testing

### Unit Tests (Optional)

Create `test_pipeline.py`:

```python
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))

from backend.services.image_processor import ImageProcessingPipeline
import cv2

def test_pipeline():
    """Test the processing pipeline"""
    
    # Initialize
    pipeline = ImageProcessingPipeline()
    
    # Load test image
    image = cv2.imread("data/uploads/test_book.jpg")
    
    if image is None:
        print("❌ Test image not found")
        return
    
    # Process
    result = pipeline.process_image(image)
    
    # Check result
    if result["success"]:
        print("✅ Pipeline test passed")
        print(f"   Book: {result['book_info']['title']}")
    else:
        print("❌ Pipeline test failed")
        print(f"   Error: {result['error']}")

if __name__ == "__main__":
    test_pipeline()
```

Run test: `python test_pipeline.py`

## Troubleshooting

### Issue: Import Errors

**Solution**: Ensure virtual environment is activated
```bash
# Check current Python
which python  # Linux/Mac
where python  # Windows

# Should point to venv/bin/python
```

### Issue: ModuleNotFoundError

**Solution**: Reinstall dependencies
```bash
pip install -r requirements.txt --force-reinstall
```

### Issue: Streamlit Not Found

**Solution**: Install in virtual environment
```bash
# Activate venv first!
pip install streamlit
```

### Issue: PYTHONPATH Errors

**Solution**: Add to settings.json
```json
"terminal.integrated.env.windows": {
    "PYTHONPATH": "${workspaceFolder}"
}
```

### Issue: Models Not Downloading

**Solution**: Check internet and firewall
```bash
# Test connection
python -c "import requests; print(requests.get('https://google.com').status_code)"
```

## Tips & Tricks

### 1. Quick Open File
- `Ctrl+P` - Quick open
- Type filename to find

### 2. Multi-Cursor Editing
- `Ctrl+D` - Select next occurrence
- `Ctrl+Shift+L` - Select all occurrences
- `Alt+Click` - Add cursor

### 3. Terminal Shortcuts
- `Ctrl+`` - Toggle terminal
- `Ctrl+Shift+`` - New terminal

### 4. Code Navigation
- `F12` - Go to definition
- `Ctrl+Click` - Follow link
- `Alt+←/→` - Navigate back/forward

### 5. Formatting
- `Shift+Alt+F` - Format document
- `Ctrl+K Ctrl+F` - Format selection

## Recommended Workflow

1. **Open VS Code**
2. **Activate terminal** (`Ctrl+``)
3. **Activate venv**: `source venv/bin/activate`
4. **Run app**: `streamlit run frontend/streamlit_app.py`
5. **Edit code** in VS Code
6. **Refresh browser** to see changes
7. **Check logs** in `app.log`

## Performance Optimization

### Enable IntelliSense Caching
```json
"python.analysis.cacheFolderPath": "${workspaceFolder}/.vscode/cache"
```

### Exclude Large Folders
```json
"files.watcherExclude": {
    "**/venv/**": true,
    "**/models/**": true
}
```

## Common Commands Reference

```bash
# Activate environment
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install package
pip install package_name

# Update all packages
pip install --upgrade -r requirements.txt

# Run application
streamlit run frontend/streamlit_app.py

# Run with specific port
streamlit run frontend/streamlit_app.py --server.port 8502

# View logs
tail -f app.log  # Linux/Mac
Get-Content app.log -Wait  # Windows PowerShell
```

---

## Quick Start Checklist

- [ ] VS Code installed
- [ ] Python 3.9+ installed
- [ ] Project opened in VS Code
- [ ] Python extension installed
- [ ] Virtual environment created
- [ ] Interpreter selected in VS Code
- [ ] Dependencies installed
- [ ] Application runs successfully
- [ ] Can access at http://localhost:8501

---

**Need Help?**
- Check `app.log` for errors
- Verify Python version: `python --version`
- Verify packages: `pip list`
- Check VS Code Output panel
