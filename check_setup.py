#!/usr/bin/env python3
"""
Demo script to test the YOLO detection setup
"""

import os
import sys
from pathlib import Path

def check_dependencies():
    """Check if all required dependencies are installed"""
    required_packages = [
        'streamlit',
        'ultralytics', 
        'cv2',
        'PIL',
        'numpy',
        'pandas'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'PIL':
                from PIL import Image
            else:
                __import__(package)
            print(f"✅ {package} - OK")
        except ImportError:
            print(f"❌ {package} - MISSING")
            missing_packages.append(package)
    
    return missing_packages

def check_model():
    """Check if model file exists"""
    model_files = ['best.pt', 'last.pt']
    available_models = []
    
    for model_file in model_files:
        if os.path.exists(model_file):
            file_size = os.path.getsize(model_file) / (1024*1024)  # MB
            print(f"✅ {model_file} - Found ({file_size:.1f} MB)")
            available_models.append(model_file)
        else:
            print(f"❌ {model_file} - Not found")
    
    return available_models

def test_model_loading():
    """Test loading the YOLO model"""
    try:
        from ultralytics import YOLO
        
        if os.path.exists('best.pt'):
            model = YOLO('best.pt')
            print("✅ Model loading - OK")
            print(f"   Model classes: {len(model.names)}")
            return True
        elif os.path.exists('last.pt'):
            model = YOLO('last.pt')
            print("✅ Model loading - OK") 
            print(f"   Model classes: {len(model.names)}")
            return True
        else:
            print("❌ Model loading - No model file found")
            return False
            
    except Exception as e:
        print(f"❌ Model loading - ERROR: {e}")
        return False

def main():
    """Run all checks"""
    print("🔍 YOLO Detection App - Setup Check")
    print("=" * 40)
    
    print("\n📦 Checking Dependencies:")
    missing_deps = check_dependencies()
    
    print("\n🤖 Checking Model Files:")
    available_models = check_model()
    
    print("\n🧪 Testing Model Loading:")
    model_works = test_model_loading()
    
    print("\n" + "=" * 40)
    print("📋 Summary:")
    
    if missing_deps:
        print(f"❌ Missing dependencies: {', '.join(missing_deps)}")
        print("   Run: pip install -r requirements.txt")
    else:
        print("✅ All dependencies installed")
    
    if not available_models:
        print("❌ No model files found")
        print("   Ensure 'best.pt' or 'last.pt' is in the project directory")
    else:
        print(f"✅ Model file(s) available: {', '.join(available_models)}")
    
    if model_works:
        print("✅ Model loading successful")
    else:
        print("❌ Model loading failed")
    
    if not missing_deps and available_models and model_works:
        print("\n🚀 Ready to run! Execute: streamlit run app.py")
        return True
    else:
        print("\n🔧 Please fix the issues above before running the app")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)