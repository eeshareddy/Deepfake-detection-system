#!/usr/bin/env python3


import argparse
import sys
import os
import subprocess
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_dependencies():
    """Check if all required dependencies are installed"""
    logger.info("Checking dependencies...")
    
    required_packages = [
        'torch', 'transformers', 'streamlit', 'PIL', 
        'numpy', 'matplotlib', 'seaborn', 'shap'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        logger.error(f"Missing packages: {', '.join(missing_packages)}")
        logger.info("Installing missing packages...")
        
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
            ])
            logger.info("Dependencies installed successfully!")
        except subprocess.CalledProcessError:
            logger.error("Failed to install dependencies!")
            return False
    
    return True

def check_model():
    """Check if trained model exists"""
    model_path = Path("models/best_deepfake_detector.pth")
    
    if not model_path.exists():
        logger.warning("No trained model found!")
        logger.info("You can:")
        logger.info("1. Train a model: python train_model.py")
        logger.info("2. Use the base model (less accurate)")
        return False
    
    logger.info("Trained model found!")
    return True

def check_data():
    """Check if data directories exist"""
    data_dir = Path("data")
    real_dir = data_dir / "real"
    fake_dir = data_dir / "fake"
    
    if not real_dir.exists() or not fake_dir.exists():
        logger.warning("Data directories not found!")
        logger.info("Please create the following structure:")
        logger.info("  data/")
        logger.info("  ├── real/     # Real face images")
        logger.info("  └── fake/     # Fake face images")
        return False
    
    real_images = list(real_dir.glob("*.jpg")) + list(real_dir.glob("*.png"))
    fake_images = list(fake_dir.glob("*.jpg")) + list(fake_dir.glob("*.png"))
    
    if len(real_images) == 0 or len(fake_images) == 0:
        logger.warning("No images found in data directories!")
        logger.info("Please add images to:")
        logger.info(f"  Real images: {real_dir}")
        logger.info(f"  Fake images: {fake_dir}")
        return False
    
    logger.info(f"Found {len(real_images)} real images and {len(fake_images)} fake images")
    return True

def train_model():
    """Train the model if requested"""
    logger.info("Training model...")
    
    try:
        subprocess.check_call([sys.executable, "train_model.py", "--save-plots", "--save-report"])
        logger.info("Model training completed!")
        return True
    except subprocess.CalledProcessError:
        logger.error("Model training failed!")
        return False

def start_streamlit(port=8501):
    """Start the Streamlit application"""
    logger.info(f"Starting Streamlit application on port {port}...")
    
    app_path = Path("ui/streamlit_app.py")
    
    if not app_path.exists():
        logger.error(f"Streamlit app not found: {app_path}")
        return False
    
    try:
        # Set environment variables for Streamlit
        env = os.environ.copy()
        env['STREAMLIT_SERVER_PORT'] = str(port)
        env['STREAMLIT_SERVER_ADDRESS'] = 'localhost'
        
        # Start Streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", str(app_path),
            "--server.port", str(port),
            "--server.address", "localhost"
        ], env=env)
        
    except KeyboardInterrupt:
        logger.info("Streamlit application stopped by user")
    except Exception as e:
        logger.error(f"Failed to start Streamlit: {e}")
        return False
    
    return True

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Quick start for deepfake detection system")
    
    parser.add_argument("--train", action="store_true", help="Train model before starting app")
    parser.add_argument("--port", type=int, default=8501, help="Port for Streamlit app")
    parser.add_argument("--check-only", action="store_true", help="Only check setup, don't start app")
    
    args = parser.parse_args()
    
    logger.info("🔍 Deepfake Detection System - Quick Start")
    logger.info("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        logger.error("Dependency check failed!")
        sys.exit(1)
    
    # Check data
    if not check_data():
        logger.warning("Data check failed, but continuing...")
    
    # Check model
    model_exists = check_model()
    
    # Train model if requested
    if args.train:
        if not train_model():
            logger.error("Training failed!")
            sys.exit(1)
        model_exists = True
    
    if args.check_only:
        logger.info("Setup check completed!")
        return
    
    # Start application
    logger.info("Starting application...")
    logger.info(f"Web interface will be available at: http://localhost:{args.port}")
    logger.info("Press Ctrl+C to stop the application")
    
    if not model_exists:
        logger.warning("No trained model found - using base model")
        logger.info("For better accuracy, train a model first: python train_model.py")
    
    start_streamlit(args.port)

if __name__ == "__main__":
    main() 