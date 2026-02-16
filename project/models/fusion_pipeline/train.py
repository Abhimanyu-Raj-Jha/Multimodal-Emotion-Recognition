"""
Multimodal Fusion Pipeline
Architecture: Early fusion + Late fusion strategies
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import os
import json
from typing import Tuple, Dict, List
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from data_loader import TESSDataLoader, TextPreprocessor
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'speech_pipeline'))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'text_pipeline'))
from speech_pipeline.train import SpeechModel, SpeechFeatureExtractor
from text_pipeline.train import TextModel


class MultimodalFusionModel:
    """
    Multimodal Emotion Recognition with Fusion
    Strategies:
    1. Early Fusion: Concatenate features at input level
    2. Late Fusion: Concatenate representations before classifier
    3. Hybrid Fusion: Combine both approaches
    """
    
    def __init__(self, num_classes: int = 7, fusion_strategy: str = 'late'):
        """
        Args:
            num_classes: Number of emotion classes
            fusion_strategy: 'early', 'late', or 'hybrid'
        """
        self.num_classes = num_classes
        self.fusion_strategy = fusion_strategy
        self.model = None
        self.history = None
        self.speech_model = None
        self.text_model = None
    
    def build_late_fusion_model(self, speech_input_shape: Tuple = (128, 128),
                                text_input_shape: Tuple = (100,)) -> models.Model:
        """
        Late Fusion: Extract features separately, then combine representations
        """
        
        # Speech branch
        speech_input = layers.Input(shape=speech_input_shape, name='speech_input')
        speech_x = layers.Normalization()(speech_input)
        speech_x = layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')(speech_x)
        speech_x = layers.BatchNormalization()(speech_x)
        speech_x = layers.MaxPooling1D(pool_size=2)(speech_x)
        speech_x = layers.Conv1D(128, kernel_size=3, activation='relu', padding='same')(speech_x)
        speech_x = layers.BatchNormalization()(speech_x)
        speech_x = layers.MaxPooling1D(pool_size=2)(speech_x)
        speech_x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.3))(speech_x)
        speech_x = layers.Bidirectional(layers.LSTM(64, return_sequences=False, dropout=0.3))(speech_x)
        speech_feat = layers.Dense(64, activation='relu', name='speech_features')(speech_x)
        
        # Text branch
        text_input = layers.Input(shape=text_input_shape, name='text_input', dtype=tf.int32)
        text_x = layers.Embedding(10000, 100, input_length=text_input_shape[0])(text_input)
        text_x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.3))(text_x)
        text_x = layers.Bidirectional(layers.LSTM(64, return_sequences=False, dropout=0.3))(text_x)
        text_feat = layers.Dense(64, activation='relu', name='text_features')(text_x)
        
        # Fusion
        merged = layers.Concatenate(name='fusion')([speech_feat, text_feat])
        
        # Classification head
        x = layers.Dense(128, activation='relu')(merged)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        outputs = layers.Dense(self.num_classes, activation='softmax', name='emotion_output')(x)
        
        model = models.Model(
            inputs=[speech_input, text_input],
            outputs=outputs,
            name='MultimodalFusionModel_Late'
        )
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def build_early_fusion_model(self, speech_input_shape: Tuple = (128, 128),
                                 text_input_shape: Tuple = (100,)) -> models.Model:
        """
        Early Fusion: Combine features at input level
        """
        
        # Speech branch - feature extraction only
        speech_input = layers.Input(shape=speech_input_shape, name='speech_input')
        speech_x = layers.Normalization()(speech_input)
        speech_x = layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')(speech_x)
        speech_x = layers.Conv1D(128, kernel_size=3, activation='relu', padding='same')(speech_x)
        speech_x = layers.GlobalAveragePooling1D()(speech_x)
        
        # Text branch - feature extraction only
        text_input = layers.Input(shape=text_input_shape, name='text_input', dtype=tf.int32)
        text_x = layers.Embedding(10000, 100, input_length=text_input_shape[0])(text_input)
        text_x = layers.Conv1D(128, kernel_size=3, activation='relu', padding='same')(text_x)
        text_x = layers.GlobalAveragePooling1D()(text_x)
        
        # Early fusion
        merged = layers.Concatenate(name='fusion')([speech_x, text_x])
        
        # Shared temporal modeling
        x = layers.Dense(256, activation='relu')(merged)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        outputs = layers.Dense(self.num_classes, activation='softmax', name='emotion_output')(x)
        
        model = models.Model(
            inputs=[speech_input, text_input],
            outputs=outputs,
            name='MultimodalFusionModel_Early'
        )
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def prepare_batch(self, speech_model: SpeechModel, text_model: TextModel,
                     audio_paths: List[str], texts: List[str], 
                     emotions: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
        """Prepare batch of multimodal data"""
        
        # Prepare speech features
        X_speech, _ = speech_model.prepare_batch(audio_paths, emotions)
        
        # Prepare text features
        X_text, y = text_model.prepare_batch(texts, emotions)
        
        return [X_speech, X_text], y
    
    def train(self, X_train: List[np.ndarray], y_train: np.ndarray,
              X_val: List[np.ndarray], y_val: np.ndarray,
              epochs: int = 50, batch_size: int = 32) -> Dict:
        """Train the model"""
        
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history.history
    
    def evaluate(self, X_test: List[np.ndarray], y_test: np.ndarray) -> Dict:
        """Evaluate model on test set"""
        y_pred_prob = self.model.predict(X_test)
        y_pred = np.argmax(y_pred_prob, axis=1)
        y_true = np.argmax(y_test, axis=1)
        
        accuracy = accuracy_score(y_true, y_pred)
        
        return {
            'accuracy': accuracy,
            'y_pred': y_pred,
            'y_true': y_true,
            'y_pred_prob': y_pred_prob,
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'classification_report': classification_report(y_true, y_pred)
        }
    
    def get_fusion_representation(self, X: List[np.ndarray]) -> np.ndarray:
        """Get representation from fusion layer"""
        fusion_model = models.Model(
            inputs=self.model.input,
            outputs=self.model.get_layer('fusion').output
        )
        return fusion_model.predict(X)
    
    def save(self, filepath: str):
        """Save model"""
        self.model.save(filepath)
    
    def load(self, filepath: str):
        """Load model"""
        self.model = keras.models.load_model(filepath)


def train_multimodal_model(data_path: str, output_dir: str = './Results'):
    """
    Main training function for multimodal emotion recognition
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    
    print("="*60)
    print("MULTIMODAL EMOTION RECOGNITION - TRAINING")
    print("="*60)
    
    # Load dataset
    print("\n1. Loading TESS dataset...")
    loader = TESSDataLoader(data_path)
    dataset = loader.load_dataset()
    
    train_df = dataset['train']
    val_df = dataset['val']
    test_df = dataset['test']
    emotion_map = dataset['emotion_map']
    reverse_emotion_map = dataset['reverse_emotion_map']
    
    print(f"   Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    
    # Initialize sub-models
    print("\n2. Initializing speech and text models...")
    speech_model = SpeechModel(num_classes=len(emotion_map))
    speech_model.build_model()
    
    text_model = TextModel(num_classes=len(emotion_map), vocab_size=10000)
    all_texts = list(train_df['transcript'].values) + list(val_df['transcript'].values)
    text_model.fit_preprocessor(all_texts)
    text_model.build_model()
    
    # Build multimodal model
    print("3. Building multimodal fusion model (Late Fusion)...")
    fusion_model = MultimodalFusionModel(num_classes=len(emotion_map), fusion_strategy='late')
    fusion_model.build_late_fusion_model()
    print("   Model built successfully")
    fusion_model.model.summary()
    
    # Prepare data
    print("\n4. Preparing training data...")
    X_train, y_train = fusion_model.prepare_batch(
        speech_model, text_model,
        train_df['audio_path'].values,
        train_df['transcript'].values,
        train_df['emotion'].values
    )
    print(f"   X_train[0] (speech) shape: {X_train[0].shape}")
    print(f"   X_train[1] (text) shape: {X_train[1].shape}")
    
    print("5. Preparing validation data...")
    X_val, y_val = fusion_model.prepare_batch(
        speech_model, text_model,
        val_df['audio_path'].values,
        val_df['transcript'].values,
        val_df['emotion'].values
    )
    
    print("6. Preparing test data...")
    X_test, y_test = fusion_model.prepare_batch(
        speech_model, text_model,
        test_df['audio_path'].values,
        test_df['transcript'].values,
        test_df['emotion'].values
    )
    
    # Train model
    print("\n7. Training multimodal model...")
    history = fusion_model.train(X_train, y_train, X_val, y_val, epochs=50, batch_size=32)
    
    # Evaluate
    print("\n8. Evaluating model...")
    results = fusion_model.evaluate(X_test, y_test)
    print(f"   Test Accuracy: {results['accuracy']:.4f}")
    print("\n   Classification Report:")
    print(results['classification_report'])
    
    # Save results
    print("\n9. Saving results...")
    results_dict = {
        'accuracy': float(results['accuracy']),
        'model_type': 'Multimodal_Late_Fusion',
        'architecture': 'Late Fusion of Speech and Text'
    }
    
    with open(os.path.join(output_dir, 'fusion_results.json'), 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(results['confusion_matrix'], annot=True, fmt='d',
                xticklabels=list(reverse_emotion_map.values()),
                yticklabels=list(reverse_emotion_map.values()))
    plt.title('Multimodal Fusion Model - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'fusion_confusion_matrix.png'), dpi=150)
    plt.close()
    
    # Plot training history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(history['loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Multimodal Model - Training Loss')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(history['accuracy'], label='Train Accuracy')
    ax2.plot(history['val_accuracy'], label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Multimodal Model - Training Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'fusion_training_history.png'), dpi=150)
    plt.close()
    
    # Save model
    fusion_model.save(os.path.join(output_dir, 'fusion_emotion_model.h5'))
    
    print(f"\n✓ Training complete! Results saved to {output_dir}")
    
    return fusion_model, results, dataset


if __name__ == '__main__':
    # Example usage
    data_path = '/path/to/TESS/dataset'
    model, results, dataset = train_multimodal_model(data_path)
