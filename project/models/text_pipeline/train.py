"""
Text emotion recognition pipeline
Architecture: Bidirectional LSTM with word embeddings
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


class TextModel:
    """
    Text Emotion Recognition Model
    Architecture: Bidirectional LSTM with word embeddings
    - Input: Tokenized text sequences (max_length=100)
    - Embedding: Word embeddings (100 dims)
    - Contextual modeling: Bidirectional LSTM for semantic understanding
    - Output: Emotion classification (7 classes)
    """
    
    def __init__(self, num_classes: int = 7, max_length: int = 100, 
                 embedding_dim: int = 100, vocab_size: int = 10000):
        self.num_classes = num_classes
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.model = None
        self.history = None
        self.text_preprocessor = TextPreprocessor(max_length=max_length)
    
    def build_model(self) -> models.Model:
        """Build LSTM-based text emotion recognition model"""
        
        # Input: Text sequences shape (max_length,)
        inputs = layers.Input(shape=(self.max_length,), name='text_input', dtype=tf.int32)
        
        # Embedding layer
        x = layers.Embedding(self.vocab_size, self.embedding_dim, 
                            input_length=self.max_length,
                            name='embedding')(inputs)
        
        # Bidirectional LSTM for contextual modeling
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
        
        model = models.Model(inputs=inputs, outputs=outputs, name='TextEmotionModel')
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def fit_preprocessor(self, texts: List[str]):
        """Fit text preprocessor on corpus"""
        cleaned_texts = [self.text_preprocessor.preprocess(text) for text in texts]
        self.text_preprocessor.fit(cleaned_texts, num_words=self.vocab_size)
    
    def prepare_batch(self, texts: List[str], emotions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare batch of text data"""
        cleaned_texts = [self.text_preprocessor.preprocess(text) for text in texts]
        X = self.text_preprocessor.encode(cleaned_texts)
        y = keras.utils.to_categorical(emotions, num_classes=self.num_classes)
        return X, y
    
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
        """Get feature representation from contextual modeling layer"""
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


def train_text_model(data_path: str, output_dir: str = './Results'):
    """
    Main training function for text emotion recognition
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    
    print("="*60)
    print("TEXT EMOTION RECOGNITION - TRAINING")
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
    
    # Build model
    print("\n2. Building text emotion model...")
    model = TextModel(num_classes=len(emotion_map), vocab_size=10000)
    
    # Fit preprocessor
    print("3. Fitting text preprocessor...")
    all_texts = list(train_df['transcript'].values) + list(val_df['transcript'].values)
    model.fit_preprocessor(all_texts)
    print(f"   Vocabulary size: {model.text_preprocessor.get_vocab_size()}")
    
    model.build_model()
    print(f"   Model built successfully")
    model.model.summary()
    
    # Prepare data
    print("\n4. Preparing training data...")
    X_train, y_train = model.prepare_batch(
        train_df['transcript'].values,
        train_df['emotion'].values
    )
    print(f"   X_train shape: {X_train.shape}")
    
    print("5. Preparing validation data...")
    X_val, y_val = model.prepare_batch(
        val_df['transcript'].values,
        val_df['emotion'].values
    )
    print(f"   X_val shape: {X_val.shape}")
    
    print("6. Preparing test data...")
    X_test, y_test = model.prepare_batch(
        test_df['transcript'].values,
        test_df['emotion'].values
    )
    print(f"   X_test shape: {X_test.shape}")
    
    # Train model
    print("\n7. Training model...")
    history = model.train(X_train, y_train, X_val, y_val, epochs=50, batch_size=32)
    
    # Evaluate
    print("\n8. Evaluating model...")
    results = model.evaluate(X_test, y_test)
    print(f"   Test Accuracy: {results['accuracy']:.4f}")
    print("\n   Classification Report:")
    print(results['classification_report'])
    
    # Save results
    print("\n9. Saving results...")
    results_dict = {
        'accuracy': float(results['accuracy']),
        'model_type': 'Text_LSTM',
        'architecture': 'Bidirectional LSTM with word embeddings'
    }
    
    with open(os.path.join(output_dir, 'text_results.json'), 'w') as f:
        json.dump(results_dict, f, indent=2)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(results['confusion_matrix'], annot=True, fmt='d',
                xticklabels=list(reverse_emotion_map.values()),
                yticklabels=list(reverse_emotion_map.values()))
    plt.title('Text Model - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'text_confusion_matrix.png'), dpi=150)
    plt.close()
    
    # Plot training history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(history['loss'], label='Train Loss')
    ax1.plot(history['val_loss'], label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Text Model - Training Loss')
    ax1.legend()
    ax1.grid(True)
    
    ax2.plot(history['accuracy'], label='Train Accuracy')
    ax2.plot(history['val_accuracy'], label='Val Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Text Model - Training Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'plots', 'text_training_history.png'), dpi=150)
    plt.close()
    
    # Save model
    model.save(os.path.join(output_dir, 'text_emotion_model.h5'))
    
    print(f"\n✓ Training complete! Results saved to {output_dir}")
    
    return model, results, dataset


if __name__ == '__main__':
    # Example usage
    data_path = '/path/to/TESS/dataset'
    model, results, dataset = train_text_model(data_path)
