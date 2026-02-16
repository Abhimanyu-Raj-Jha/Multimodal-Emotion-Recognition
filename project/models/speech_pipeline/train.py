"""
Speech emotion recognition pipeline
Architecture: LSTM with Mel-Spectrogram features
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
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_loader import TESSDataLoader


class SpeechFeatureExtractor:
    """Extract speech features"""
    
    def __init__(self, sr: int = 22050, n_mfcc: int = 40, n_mel: int = 128):
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.n_mel = n_mel
        self.loader = TESSDataLoader(None, sr=sr)
    
    def extract_features(self, audio_path: str) -> Dict[str, np.ndarray]:
        """Extract multiple speech features from audio file"""
        audio, sr = self.loader.load_audio(audio_path, self.sr)
        
        if audio is None:
            return None
        
        features = {}
        
        # MFCC features
        mfcc = self.loader.extract_mfcc(audio, sr, self.n_mfcc)
        features['mfcc'] = mfcc
        
        # Mel-spectrogram
        mel_spec = self.loader.extract_spectrogram(audio, sr)
        features['mel_spec'] = mel_spec
        
        # Prosody features
        prosody = self.loader.extract_prosody_features(audio, sr)
        features['prosody'] = prosody
        
        return features


class SpeechModel:
    """
    Speech Emotion Recognition Model
    Architecture: LSTM layers for temporal modeling
    - Input: Mel-Spectrogram (128, T) + MFCC (40, T)
    - Temporal modeling: Bidirectional LSTM
    - Output: Emotion classification (7 classes)
    """
    
    def __init__(self, num_classes: int = 7, input_shape: Tuple = (128, 128)):
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.model = None
        self.history = None
        self.feature_extractor = SpeechFeatureExtractor()
    
    def build_model(self) -> models.Model:
        """Build LSTM-based speech emotion recognition model"""
        
        # Input: Mel-spectrogram shape (T, 128)
        inputs = layers.Input(shape=self.input_shape, name='mel_spec_input')
        
        # Normalize input
        x = layers.Normalization()(inputs)
        
        # Convolutional layers for feature extraction
        x = layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        
        x = layers.Conv1D(128, kernel_size=3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(pool_size=2)(x)
        
        # Bidirectional LSTM for temporal modeling
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.3))(x)
        x = layers.Bidirectional(layers.LSTM(64, return_sequences=False, dropout=0.3))(x)
        
        # Dense layers for classification
        x = layers.Dense(128, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        
        x = layers.Dense(64, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        # Output layer
        outputs = layers.Dense(self.num_classes, activation='softmax', name='emotion_output')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs, name='SpeechEmotionModel')
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def prepare_batch(self, audio_paths: List[str], emotions: np.ndarray, 
                     target_length: int = 128) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare batch of audio data"""
        X = []
        y = keras.utils.to_categorical(emotions, num_classes=self.num_classes)
        
        for audio_path in audio_paths:
            features = self.feature_extractor.extract_features(audio_path)
            if features is None:
                continue
            
            # Use mel-spectrogram
            mel_spec = features['mel_spec']
            
            # Pad or truncate to target length
            if mel_spec.shape[1] < target_length:
                mel_spec = np.pad(mel_spec, ((0, 0), (0, target_length - mel_spec.shape[1])))
            else:
                mel_spec = mel_spec[:, :target_length]
            
            # Transpose to (T, Features)
            mel_spec = mel_spec.T
            X.append(mel_spec)
        
        return np.array(X), y[:len(X)]
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray, y_val: np.ndarray,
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
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict:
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
    
    def get_feature_representation(self, X: np.ndarray) -> np.ndarray:
        """Get feature representation from temporal modeling layer"""
        # Create model that outputs from LSTM layer
        feature_model = models.Model(
            inputs=self.model.input,
            outputs=self.model.layers[-3].output  # LSTM output
        )
        return feature_model.predict(X)
    
    def save(self, filepath: str):
        """Save model"""
        self.model.save(filepath)
    
    def load(self, filepath: str):
        """Load model"""
        self.model = keras.models.load_model(filepath)


def train_speech_model(data_path: str, output_dir: str = './Results'):
    """
    Main training function for speech emotion recognition
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    
    print("="*60)
    print("SPEECH EMOTION RECOGNITION - TRAINING")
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
    print(f"   Emotions: {list(emotion_map.keys())}")
    
    # Build model
    print("\n2. Building speech emotion model...")
    model = SpeechModel(num_classes=len(emotion_map))
    model.build_model()
    print(f"   Model built successfully")
    model.model.summary()
    
    # Prepare data
    print("\n3. Preparing training data...")
    X_train, y_train = model.prepare_batch(
        train_df['audio_path'].values,
        train_df['emotion'].values
    )
    print(f"   X_train shape: {X_train.shape}")
    
    print("\n4. Preparing validation data...")
    X_val, y_val = model.prepare_batch(
        val_df['audio_path'].values,
        val_df['emotion'].values
    )
    print(f"   X_val shape: {X_val.shape}")
    
    print("\n5. Preparing test data...")
    X_test, y_test = model.prepare_batch(
        test_df['audio_path'].values,
        test_df['emotion'].values
    )
    print(f"   X_test shape: {X_test.shape}")
    
    # Train model
    print("\n6. Training model...")
    history = model.train(X_train, y_train, X_val, y_val, epochs=50, batch_size=32)
    
    # Evaluate
    print("\n7. Evaluating model...")
    results = model.evaluate(X_test, y_test)
    print(f"   Test Accuracy: {results['accuracy']:.4f}")
    print("\n   Classification Report:")
    print(results['classification_report'])
    
    # Save results
    print("\n8. Saving results...")
    results_dict = {
        'accuracy': float(results['accuracy']),
        'model_type': 'Speech_LSTM',
        'architecture': 'LSTM with Mel-Spectrogram features'
    }
    
    with open(os.path.join(output_dir, 'speech_results.json'), 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(results['confusion_matrix'], annot=True, fmt='d',
                xticklabels=list(reverse_emotion_map.values()),
                yticklabels=list(reverse_emotion_map.values()))
    plt.title('Speech Model - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'speech_confusion_matrix.png'), dpi=150)
    plt.close()
    
    # Plot training history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(history['loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Speech Model - Training Loss')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(history['accuracy'], label='Train Accuracy')
    ax2.plot(history['val_accuracy'], label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Speech Model - Training Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'speech_training_history.png'), dpi=150)
    plt.close()
    
    # Save model
    model.save(os.path.join(output_dir, 'speech_emotion_model.h5'))
    
    print(f"\n✓ Training complete! Results saved to {output_dir}")
    
    return model, results, dataset


if __name__ == '__main__':
    # Example usage
    data_path = '/path/to/TESS/dataset'
    model, results, dataset = train_speech_model(data_path)
