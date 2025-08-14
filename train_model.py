#!/usr/bin/env python3

import argparse
import sys
import os
from pathlib import Path
import logging
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from models.deepfake_detector import DeepfakeDetector
from utils.data_preparation import DataPreparation

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def setup_environment():
    """Setup environment and check dependencies"""
    logger.info("Setting up environment...")
    
    # Check CUDA availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    if torch.cuda.is_available():
        logger.info(f"CUDA device: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    return device

def check_data_availability():
    """Check if training data is available"""
    logger.info("Checking data availability...")
    
    data_prep = DataPreparation()
    
    # Check if processed data exists
    processed_dir = data_prep.processed_dir
    train_metadata = processed_dir / "train_metadata.csv"
    val_metadata = processed_dir / "val_metadata.csv"
    test_metadata = processed_dir / "test_metadata.csv"
    
    if not all(f.exists() for f in [train_metadata, val_metadata, test_metadata]):
        logger.warning("Processed data not found. Checking raw data...")
        
        real_images = list(data_prep.real_dir.glob("*.jpg")) + list(data_prep.real_dir.glob("*.png"))
        fake_images = list(data_prep.fake_dir.glob("*.jpg")) + list(data_prep.fake_dir.glob("*.png"))
        
        if len(real_images) == 0 or len(fake_images) == 0:
            logger.error("No training data found!")
            logger.error("Please download datasets and place them in:")
            logger.error(f"  Real images: {data_prep.real_dir}")
            logger.error(f"  Fake images: {data_prep.fake_dir}")
            return False
        
        logger.info(f"Found {len(real_images)} real images and {len(fake_images)} fake images")
        logger.info("Preprocessing data...")
        
        # Preprocess and split data
        data_prep.preprocess_images(data_prep.real_dir, data_prep.real_dir)
        data_prep.preprocess_images(data_prep.fake_dir, data_prep.fake_dir)
        data_prep.create_dataset_split(data_prep.real_dir, data_prep.fake_dir)
        data_prep.create_metadata_csv()
        
        logger.info("Data preprocessing completed!")
    
    return True

def train_model(args):
    """Main training function"""
    logger.info("Starting deepfake detection model training...")
    
    # Setup environment
    device = setup_environment()
    
    # Check data availability
    if not check_data_availability():
        return False
    
    # Initialize model
    logger.info("Initializing model...")
    detector = DeepfakeDetector()
    
    # Create data loaders
    logger.info("Creating data loaders...")
    train_loader, val_loader, test_loader = detector.create_dataloaders(
        "data/processed/train_metadata.csv",
        "data/processed/val_metadata.csv",
        "data/processed/test_metadata.csv",
        "data/processed",
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Validation batches: {len(val_loader)}")
    logger.info(f"Test batches: {len(test_loader)}")
    
    # Training configuration
    training_config = {
        'epochs': args.epochs,
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay
    }
    
    logger.info("Training configuration:")
    for key, value in training_config.items():
        logger.info(f"  {key}: {value}")
    
    # Train model
    logger.info("Starting training...")
    training_results = detector.train(
        train_loader, 
        val_loader, 
        epochs=training_config['epochs'],
        lr=training_config['learning_rate'],
        weight_decay=training_config['weight_decay']
    )
    
    # Evaluate model
    logger.info("Evaluating model...")
    test_results = detector.evaluate(test_loader)
    
    # Print results
    logger.info("Training completed!")
    logger.info(f"Best validation accuracy: {training_results['best_val_acc']:.2f}%")
    logger.info(f"Test accuracy: {test_results['test_accuracy']:.2f}%")
    
    # Save model
    model_save_path = "models/deepfake_detector_trained.pth"
    detector.save_model(model_save_path)
    logger.info(f"Model saved to: {model_save_path}")
    
    # Generate plots
    if args.save_plots:
        generate_training_plots(training_results, test_results)
    
    # Generate detailed report
    if args.save_report:
        generate_training_report(training_results, test_results, training_config)
    
    return True

def generate_training_plots(training_results, test_results):
    """Generate and save training plots"""
    logger.info("Generating training plots...")
    
    # Create plots directory
    plots_dir = Path("plots")
    plots_dir.mkdir(exist_ok=True)
    
    # Training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(training_results['train_losses']) + 1)
    
    # Loss curves
    ax1.plot(epochs, training_results['train_losses'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, training_results['val_losses'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy curve
    ax2.plot(epochs, training_results['val_accuracies'], 'g-', label='Validation Accuracy', linewidth=2)
    ax2.set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / "training_curves.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Confusion matrix
    if 'predictions' in test_results and 'labels' in test_results:
        cm = confusion_matrix(test_results['labels'], test_results['predictions'])
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['Real', 'Fake'], 
                    yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.savefig(plots_dir / "confusion_matrix.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    logger.info(f"Plots saved to: {plots_dir}")

def generate_training_report(training_results, test_results, training_config):
    """Generate detailed training report"""
    logger.info("Generating training report...")
    
    report_dir = Path("reports")
    report_dir.mkdir(exist_ok=True)
    
    report_content = f"""
# Deepfake Detection Model Training Report

## Training Configuration
- Epochs: {training_config['epochs']}
- Learning Rate: {training_config['learning_rate']}
- Weight Decay: {training_config['weight_decay']}

## Training Results
- Best Validation Accuracy: {training_results['best_val_acc']:.2f}%
- Final Training Loss: {training_results['train_losses'][-1]:.4f}
- Final Validation Loss: {training_results['val_losses'][-1]:.4f}

## Test Results
- Test Accuracy: {test_results['test_accuracy']:.2f}%
- Test Loss: {test_results['test_loss']:.4f}

## Training Curves
- Training Loss: {training_results['train_losses']}
- Validation Loss: {training_results['val_losses']}
- Validation Accuracy: {training_results['val_accuracies']}

## Model Information
- Architecture: Vision Transformer (ViT-Base)
- Input Size: 224x224 pixels
- Classes: Real (0), Fake (1)
- Framework: PyTorch + Hugging Face Transformers
"""
    
    with open(report_dir / "training_report.txt", "w") as f:
        f.write(report_content)
    
    logger.info(f"Report saved to: {report_dir / 'training_report.txt'}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Train deepfake detection model")
    
    # Training parameters
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of data loader workers")
    
    # Output options
    parser.add_argument("--save-plots", action="store_true", help="Save training plots")
    parser.add_argument("--save-report", action="store_true", help="Save training report")
    
    args = parser.parse_args()
    
    # Create necessary directories
    Path("models").mkdir(exist_ok=True)
    Path("plots").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    
    # Train model
    success = train_model(args)
    
    if success:
        logger.info("Training completed successfully!")
        logger.info("You can now run the web interface with:")
        logger.info("  streamlit run ui/streamlit_app.py")
    else:
        logger.error("Training failed!")
        sys.exit(1)

if __name__ == "__main__":
    main() 