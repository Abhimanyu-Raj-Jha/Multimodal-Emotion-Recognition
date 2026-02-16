"""
Main training orchestration script
Trains all three models: Speech, Text, and Multimodal (Fusion)
"""
import os
import json
import sys
import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Add project root to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, 'models/speech_pipeline'))
sys.path.insert(0, os.path.join(project_root, 'models/text_pipeline'))
sys.path.insert(0, os.path.join(project_root, 'models/fusion_pipeline'))

from models.speech_pipeline.train import train_speech_model
from models.speech_pipeline.test import load_and_evaluate_speech_model, visualize_speech_representations
from models.text_pipeline.train import train_text_model
from models.text_pipeline.test import load_and_evaluate_text_model, visualize_text_representations
from models.fusion_pipeline.train import train_multimodal_model
from models.fusion_pipeline.test import load_and_evaluate_fusion_model, visualize_fusion_representations


def create_comparison_plots(results_dir: str):
    """Create comparison plots across all models"""
    
    # Load results
    with open(os.path.join(results_dir, 'speech_results.json')) as f:
        speech_results = json.load(f)
    with open(os.path.join(results_dir, 'text_results.json')) as f:
        text_results = json.load(f)
    with open(os.path.join(results_dir, 'fusion_results.json')) as f:
        fusion_results = json.load(f)
    
    # Create comparison plot
    models = ['Speech', 'Text', 'Fusion']
    accuracies = [
        speech_results['accuracy'],
        text_results['accuracy'],
        fusion_results['accuracy']
    ]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(models, accuracies, color=['#3498db', '#2ecc71', '#e74c3c'], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Model Comparison: Accuracy', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'plots', 'model_comparison.png'), dpi=150)
    plt.close()
    
    print("✓ Created model comparison plot")


def create_summary_table(results_dir: str):
    """Create summary table of results"""
    
    try:
        # Load test results
        with open(os.path.join(results_dir, 'speech_test_results.json')) as f:
            speech_test = json.load(f)
        with open(os.path.join(results_dir, 'text_test_results.json')) as f:
            text_test = json.load(f)
        with open(os.path.join(results_dir, 'fusion_test_results.json')) as f:
            fusion_test = json.load(f)
        
        # Create summary
        summary = {
            'Speech Model': speech_test['overall_accuracy'],
            'Text Model': text_test['overall_accuracy'],
            'Fusion Model': fusion_test['overall_accuracy']
        }
        
        print("\n" + "="*60)
        print("OVERALL RESULTS SUMMARY")
        print("="*60)
        print(f"{'Model':<20} {'Accuracy':<15}")
        print("-"*40)
        for model, acc in summary.items():
            print(f"{model:<20} {acc:.4f}")
        print("="*60)
        
        # Save summary
        with open(os.path.join(results_dir, 'RESULTS_SUMMARY.json'), 'w') as f:
            json.dump(summary, f, indent=2)
        
    except Exception as e:
        print(f"Warning: Could not create summary table: {e}")


def main(data_path: str, output_dir: str = './Results'):
    """
    Main training pipeline
    
    Args:
        data_path: Path to TESS dataset
        output_dir: Output directory for results
    """
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    
    print("\n" + "="*70)
    print("MULTIMODAL EMOTION RECOGNITION - COMPLETE PIPELINE")
    print("="*70)
    
    # Check if data path exists
    if not os.path.exists(data_path):
        print(f"\n❌ ERROR: Data path '{data_path}' does not exist!")
        print("Please download the TESS dataset from Kaggle and provide the correct path.")
        return
    
    # Train speech model
    print("\n" + "="*70)
    print("PHASE 1: TRAINING SPEECH EMOTION RECOGNITION MODEL")
    print("="*70)
    try:
        speech_model, speech_results, dataset = train_speech_model(data_path, output_dir)
        print("✓ Speech model training completed successfully")
    except Exception as e:
        print(f"❌ Error training speech model: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Train text model
    print("\n" + "="*70)
    print("PHASE 2: TRAINING TEXT EMOTION RECOGNITION MODEL")
    print("="*70)
    try:
        text_model, text_results, _ = train_text_model(data_path, output_dir)
        print("✓ Text model training completed successfully")
    except Exception as e:
        print(f"❌ Error training text model: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Train multimodal fusion model
    print("\n" + "="*70)
    print("PHASE 3: TRAINING MULTIMODAL FUSION MODEL")
    print("="*70)
    try:
        fusion_model, fusion_results, _ = train_multimodal_model(data_path, output_dir)
        print("✓ Multimodal model training completed successfully")
    except Exception as e:
        print(f"❌ Error training fusion model: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Test all models
    print("\n" + "="*70)
    print("PHASE 4: TESTING AND EVALUATION")
    print("="*70)
    
    try:
        print("\nTesting Speech Model...")
        speech_test_results = load_and_evaluate_speech_model(
            os.path.join(output_dir, 'speech_emotion_model.h5'),
            data_path,
            output_dir
        )
        visualize_speech_representations(
            speech_test_results['representations'],
            speech_test_results['y_test'],
            speech_test_results['reverse_emotion_map'],
            os.path.join(output_dir, 'plots', 'speech_representations_tsne.png')
        )
    except Exception as e:
        print(f"Warning: Error testing speech model: {e}")
    
    try:
        print("\nTesting Text Model...")
        text_test_results = load_and_evaluate_text_model(
            os.path.join(output_dir, 'text_emotion_model.h5'),
            data_path,
            output_dir
        )
        visualize_text_representations(
            text_test_results['representations'],
            text_test_results['y_test'],
            text_test_results['reverse_emotion_map'],
            os.path.join(output_dir, 'plots', 'text_representations_tsne.png')
        )
    except Exception as e:
        print(f"Warning: Error testing text model: {e}")
    
    try:
        print("\nTesting Fusion Model...")
        fusion_test_results = load_and_evaluate_fusion_model(
            os.path.join(output_dir, 'fusion_emotion_model.h5'),
            data_path,
            output_dir
        )
        visualize_fusion_representations(
            fusion_test_results['fusion_representations'],
            fusion_test_results['y_test'],
            fusion_test_results['reverse_emotion_map'],
            os.path.join(output_dir, 'plots', 'fusion_representations_tsne.png')
        )
    except Exception as e:
        print(f"Warning: Error testing fusion model: {e}")
    
    # Create comparison plots
    print("\n" + "="*70)
    print("PHASE 5: GENERATING COMPARISON AND ANALYSIS")
    print("="*70)
    
    try:
        create_comparison_plots(output_dir)
        create_summary_table(output_dir)
    except Exception as e:
        print(f"Warning: Error creating comparison plots: {e}")
    
    print("\n" + "="*70)
    print("✓ PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"\nAll results saved to: {output_dir}")
    print(f"Plots saved to: {os.path.join(output_dir, 'plots')}")
    print("\nGenerated files:")
    print("  - speech_emotion_model.h5")
    print("  - text_emotion_model.h5")
    print("  - fusion_emotion_model.h5")
    print("  - speech_results.json")
    print("  - text_results.json")
    print("  - fusion_results.json")
    print("  - plots/")
    print("="*70 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Multimodal Emotion Recognition - Complete Training Pipeline'
    )
    parser.add_argument(
        'data_path',
        type=str,
        help='Path to TESS dataset directory'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='./Results',
        help='Output directory for results (default: ./Results)'
    )
    
    args = parser.parse_args()
    
    main(args.data_path, args.output)
