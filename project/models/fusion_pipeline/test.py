"""
Multimodal fusion model testing and evaluation
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import os
import json
from typing import Dict, List
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data_loader import TESSDataLoader
from train import MultimodalFusionModel
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'speech_pipeline'))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'text_pipeline'))
from speech_pipeline.train import SpeechModel
from text_pipeline.train import TextModel


def load_and_evaluate_fusion_model(model_path: str, data_path: str,
                                   output_dir: str = './Results') -> Dict:
    """
    Load trained fusion model and evaluate on test set
    """
    print("="*60)
    print("MULTIMODAL FUSION MODEL - TESTING AND EVALUATION")
    print("="*60)
    
    # Load dataset
    print("\n1. Loading dataset...")
    loader = TESSDataLoader(data_path)
    dataset = loader.load_dataset()
    train_df = dataset['train']
    val_df = dataset['val']
    test_df = dataset['test']
    reverse_emotion_map = dataset['reverse_emotion_map']
    
    # Initialize sub-models
    print("2. Initializing speech and text models...")
    speech_model = SpeechModel(num_classes=len(reverse_emotion_map))
    speech_model.build_model()
    
    text_model = TextModel(num_classes=len(reverse_emotion_map), vocab_size=10000)
    all_texts = list(train_df['transcript'].values) + list(val_df['transcript'].values)
    text_model.fit_preprocessor(all_texts)
    text_model.build_model()
    
    # Load fusion model
    print("3. Loading trained fusion model...")
    fusion_model = MultimodalFusionModel(num_classes=len(reverse_emotion_map), fusion_strategy='late')
    fusion_model.load(model_path)
    
    # Prepare test data
    print("4. Preparing test data...")
    X_test, y_test = fusion_model.prepare_batch(
        speech_model, text_model,
        test_df['audio_path'].values,
        test_df['transcript'].values,
        test_df['emotion'].values
    )
    
    # Evaluate
    print("5. Evaluating model...")
    results = fusion_model.evaluate(X_test, y_test)
    
    print(f"\n   Test Accuracy: {results['accuracy']:.4f}")
    print("\n   Classification Report:")
    print(results['classification_report'])
    
    # Get fusion representations
    print("6. Extracting fusion representations...")
    fusion_repr = fusion_model.get_fusion_representation(X_test)
    
    results['fusion_representations'] = fusion_repr
    results['y_test'] = y_test
    results['reverse_emotion_map'] = reverse_emotion_map
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(results['confusion_matrix'], annot=True, fmt='d',
                xticklabels=list(reverse_emotion_map.values()),
                yticklabels=list(reverse_emotion_map.values()),
                cmap='RdPu')
    plt.title('Fusion Model - Test Set Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'fusion_test_confusion_matrix.png'), dpi=150)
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
        'test_samples': len(X_test[0])
    }
    
    with open(os.path.join(output_dir, 'fusion_test_results.json'), 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print(f"\n✓ Per-emotion accuracy:")
    for emotion, acc in per_emotion_acc.items():
        print(f"   {emotion}: {acc:.4f}")
    
    return results


def visualize_fusion_representations(representations: np.ndarray,
                                     labels: np.ndarray,
                                     reverse_emotion_map: Dict,
                                     output_path: str):
    """
    Visualize fusion layer representations using t-SNE
    """
    try:
        from sklearn.manifold import TSNE
        import matplotlib.pyplot as plt
        
        print("\nVisualizing fusion representations...")
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        representations_2d = tsne.fit_transform(representations)
        
        # Plot
        plt.figure(figsize=(12, 10))
        emotions_true = np.argmax(labels, axis=1)
        
        colors = plt.cm.tab10(np.linspace(0, 1, len(reverse_emotion_map)))
        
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
        plt.title('Fusion Layer Representations (t-SNE)')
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
    model_path = './Results/fusion_emotion_model.h5'
    data_path = '/path/to/TESS/dataset'
    output_dir = './Results'
    
    results = load_and_evaluate_fusion_model(model_path, data_path, output_dir)
    
    visualize_fusion_representations(
        results['fusion_representations'],
        results['y_test'],
        results['reverse_emotion_map'],
        os.path.join(output_dir, 'plots', 'fusion_representations_tsne.png')
    )
