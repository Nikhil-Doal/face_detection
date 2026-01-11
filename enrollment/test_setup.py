"""
Test script to verify Live Face Recognition setup
"""

import sys
import importlib.util

def check_module(module_name):
    """Check if a Python module is installed"""
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return False, "Not installed"
    else:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, '__version__', 'Unknown version')
            return True, version
        except ImportError as e:
            return False, str(e)

def check_camera():
    """Test camera access"""
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return False, "Cannot open camera"
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return False, "Cannot read from camera"
        return True, f"Camera working ({frame.shape[1]}x{frame.shape[0]})"
    except Exception as e:
        return False, str(e)

def check_embeddings():
    """Check if embedding files exist"""
    import os
    import json
    
    embeddings_dir = "enrollment/output"
    if not os.path.exists(embeddings_dir):
        return False, f"Directory '{embeddings_dir}' not found"
    
    json_files = [f for f in os.listdir(embeddings_dir) if f.endswith('.json')]
    if len(json_files) == 0:
        return False, "No JSON files found"
    
    # Try to load one file
    try:
        with open(os.path.join(embeddings_dir, json_files[0]), 'r') as f:
            data = json.load(f)
            required_keys = ['id', 'name', 'relationship', 'embedding']
            if all(key in data for key in required_keys):
                return True, f"Found {len(json_files)} valid embedding(s)"
            else:
                return False, "JSON files missing required fields"
    except Exception as e:
        return False, f"Error reading JSON: {str(e)}"

def main():
    print("="*60)
    print("Live Face Recognition - System Check")
    print("="*60)
    print()
    
    # Check Python version
    print(f"Python Version: {sys.version.split()[0]}")
    if sys.version_info < (3, 8):
        print("⚠ WARNING: Python 3.8+ recommended")
    print()
    
    # Check required modules
    print("Checking Dependencies:")
    print("-" * 60)
    
    modules = [
        ('cv2', 'opencv-python'),
        ('numpy', 'numpy'),
        ('insightface', 'insightface'),
        ('onnxruntime', 'onnxruntime'),
    ]
    
    all_good = True
    for module_import, module_name in modules:
        installed, info = check_module(module_import)
        status = "✓" if installed else "✗"
        print(f"{status} {module_name:20s} {info}")
        if not installed:
            all_good = False
    
    print()
    
    # Check camera
    print("Checking Camera:")
    print("-" * 60)
    camera_ok, camera_msg = check_camera()
    status = "✓" if camera_ok else "✗"
    print(f"{status} {camera_msg}")
    print()
    
    # Check embeddings
    print("Checking Face Embeddings:")
    print("-" * 60)
    embeddings_ok, embeddings_msg = check_embeddings()
    status = "✓" if embeddings_ok else "✗"
    print(f"{status} {embeddings_msg}")
    print()
    
    # Overall status
    print("="*60)
    if all_good and camera_ok and embeddings_ok:
        print("✓ All checks passed! You're ready to run live_recognition.py")
    else:
        print("✗ Some checks failed. Please fix the issues above.")
        if not all_good:
            print("  - Install missing dependencies: pip install -r requirements.txt")
        if not camera_ok:
            print("  - Check camera connection and permissions")
        if not embeddings_ok:
            print("  - Generate embeddings: python image_to_json.py <image_path>")
    print("="*60)
    print()

if __name__ == "__main__":
    main()