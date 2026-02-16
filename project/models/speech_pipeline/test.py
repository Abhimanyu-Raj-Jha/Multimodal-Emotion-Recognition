"""
Speech model testing and evaluation
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import os
import json
from typing import Dict, Tuple
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data_loader import TESSDataLoader
from train import SpeechModel


def load_and_evaluate_speech_model(model_path: str, data_path: str, 
                                   output_dir: str = './Results') -> Dict:
    """
    Load trained speech model and evaluate on test set
    """
    print("="*60)
    print("SPEECH MODEL - TESTING AND EVALUATION")
    print("="*60)
    
    # Load dataset
    print("\n1. Loading dataset...")
    loader = TESSDataLoader(data_path)
    dataset = loader.load_dataset()
    test_df = dataset['test']
    reverse_emotion_map = dataset['reverse_emotion_map']
    
    # Load model
    print("2. Loading trained model...")
    model = SpeechModel(num_classes=len(reverse_emotion_map))
    model.load(model_path)
    
    # Prepare test data
    print("3. Preparing test data...")
    X_test, y_test = model.prepare_batch(
        test_df['audio_path'].values,
        test_df['emotion'].values
    )
    
    # Evaluate
    print("4. Evaluating model...")
    results = model.evaluate(X_test, y_test)
    
    print(f"\n   Test Accuracy: {results['accuracy']:.4f}")
    print("\n   Classification Report:")
    print(results['classification_report'])
    
    # Get representations
    print("5. Extracting temporal representations...")
    representations = model.get_feature_representation(X_test)
    
    results['representations'] = representations
    results['y_test'] = y_test
    results['reverse_emotion_map'] = reverse_emotion_map
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(results['confusion_matrix'], annot=True, fmt='d',
                xticklabels=list(reverse_emotion_map.values()),
                yticklabels=list(reverse_emotion_map.values()),
                cmap='Blues')
    plt.title('Speech Model - Test Set Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'speech_test_confusion_matrix.png'), dpi=150)
    plt.close()
    
    # Per-emotion accuracy
    per_emotion_acc = {}
    y_true = np.argmax(y_test, axis=1)
    for emotion_id, emotion_name in reverse_emotion_map.items():
        mask = y_true == emotion_id
        if mask.sum() > 0:
            acc = (results['y_pred'][mask] == emotion_id).sum() / mask.sum()
            per_emotion_acc[emotion_name] = float(acc)
    
    # Save results
    results_summary = {
        'overall_accuracy': float(results['accuracy']),
        'per_emotion_accuracy': per_emotion_acc,
        'test_samples': len(X_test)
    }
    
    with open(os.path.join(output_dir, 'speech_test_results.json'), 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print(f"\n✓ Per-emotion accuracy:")
    for emotion, acc in per_emotion_acc.items():
        print(f"   {emotion}: {acc:.4f}")
    
    return results


def visualize_speech_representations(representations: np.ndarray, 
                                    labels: np.ndarray,
                                    reverse_emotion_map: Dict,
                                    output_path: str):
    """
    Visualize learned speech representations using t-SNE
    """
    try:
        from sklearn.manifold import TSNE
        import matplotlib.pyplot as plt
        
        print("\nVisualizing speech representations...")
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        representations_2d = tsne.fit_transform(representations)
        
        # Plot
        plt.figure(figsize=(12, 10))
        emotions_true = np.argmax(labels, axis=1)
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(reverse_emotion_map)))
        
        for emotion_id in range(len(reverse_emotion_map)):
            mask = emotions_true == emotion_id
            plt.scatter(
                representations_2d[mask, 0],
                representations_2d[mask, 1],
                c=[colors[emotion_id]],
                label=reverse_emotion_map[emotion_id],
                s=100,
                alpha=0.7,
                edgecolors='k'
            )
        
        plt.xlabel('t-SNE Component 1')
        plt.ylabel('t-SNE Component 2')
        plt.title('Speech Emotion Representations (t-SNE)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Saved to {output_path}")
        
    except Exception as e:
        print(f"Error visualizing representations: {e}")


if __name__ == '__main__':
    # Example usage
    model_path = './Results/speech_emotion_model.h5'
    data_path = '/path/to/TESS/dataset'
    output_dir = './Results'
    
    results = load_and_evaluate_speech_model(model_path, data_path, output_dir)
    
    visualize_speech_representations(
        results['representations'],
        results['y_test'],
        results['reverse_emotion_map'],
        os.path.join(output_dir, 'plots', 'speech_representations_tsne.png')
    )
