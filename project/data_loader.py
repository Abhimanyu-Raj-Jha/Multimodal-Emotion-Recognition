"""
Data loader for TESS dataset
"""
import os
import json
import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import tensorflow as tf
from typing import Tuple, Dict, List

class TESSDataLoader:
    """Load and preprocess TESS dataset"""
    
    def __init__(self, data_path: str, sr: int = 22050):
        self.data_path = data_path
        self.sr = sr
        # Map all emotion variations to 7 base emotions
        self.emotion_map = {
            'angry': 0, 
            'disgust': 1, 
            'fear': 2, 
            'happy': 3,
            'neutral': 4, 
            'surprised': 5, 
            'pleasant_surprise': 5,  # Pleasant surprise -> Surprise (emotion 5)
            'pleasant_surprised': 5,
            'sad': 6
        }
        self.reverse_emotion_map = {
            0: 'angry',
            1: 'disgust',
            2: 'fear',
            3: 'happy',
            4: 'neutral',
            5: 'surprise',
            6: 'sad'
        }
        
    def load_dataset(self, test_size: float = 0.2, val_size: float = 0.1) -> Dict:
        """
        Load TESS dataset and split into train/val/test
        
        Args:
            test_size: Proportion of test set
            val_size: Proportion of validation set from training data
            
        Returns:
            Dictionary with train/val/test splits
        """
        audio_files = []
        transcripts = []
        emotions = []
        
        # Find TESS data directory (may have spaces in name)
        tess_dir = None
        for item in os.listdir(self.data_path):
            item_path = os.path.join(self.data_path, item)
            if os.path.isdir(item_path) and 'TESS' in item:
                tess_dir = item_path
                break
        
        if tess_dir is None:
            # If no TESS folder found, use the data_path directly
            tess_dir = self.data_path
        
        print(f"Loading data from: {tess_dir}")
        
        # Scan directory structure: folders like OAF_angry, YAF_angry, etc.
        for emotion_dir in sorted(os.listdir(tess_dir)):
            emotion_path = os.path.join(tess_dir, emotion_dir)
            if not os.path.isdir(emotion_path):
                continue
            
            # Extract emotion from folder name (e.g., OAF_angry -> angry)
            # Handle different naming patterns: OAF_angry, YAF_happy, OAF_Pleasant_surprise, etc.
            emotion_label = None
            dir_lower = emotion_dir.lower()
            
            for emotion_key in self.emotion_map.keys():
                if emotion_key in dir_lower:
                    emotion_label = emotion_key
                    break
            
            if emotion_label is None:
                print(f"Warning: Could not parse emotion from {emotion_dir}")
                continue
            
            # Scan audio files in this emotion folder
            for audio_file in os.listdir(emotion_path):
                if audio_file.endswith('.wav'):
                    audio_path = os.path.join(emotion_path, audio_file)
                    
                    # Try to extract transcript from filename (word between speaker and emotion)
                    # Format: OAF_back_angry.wav
                    parts = audio_file.replace('.wav', '').split('_')
                    transcript = parts[1] if len(parts) > 1 else ""
                    
                    audio_files.append(audio_path)
                    emotions.append(self.emotion_map[emotion_label])
                    transcripts.append(transcript)
        
        print(f"Found {len(audio_files)} audio files")
        
        if len(audio_files) == 0:
            raise ValueError(f"No audio files found in {tess_dir}")
        
        # Create dataframe
        df = pd.DataFrame({
            'audio_path': audio_files,
            'transcript': transcripts,
            'emotion': emotions
        })
        
        print(f"Total samples: {len(df)}")
        print(f"Emotion distribution:\n{df['emotion'].value_counts().sort_index()}")
        
        # Split data
        train, test = train_test_split(df, test_size=test_size, 
                                       random_state=42, stratify=df['emotion'])
        train, val = train_test_split(train, test_size=val_size, 
                                      random_state=42, stratify=train['emotion'])
        
        return {
            'train': train.reset_index(drop=True),
            'val': val.reset_index(drop=True),
            'test': test.reset_index(drop=True),
            'emotion_map': self.emotion_map,
            'reverse_emotion_map': self.reverse_emotion_map
        }
        
        # Split data
        train, test = train_test_split(df, test_size=test_size, 
                                       random_state=42, stratify=df['emotion'])
        train, val = train_test_split(train, test_size=val_size, 
                                      random_state=42, stratify=train['emotion'])
        
        return {
            'train': train.reset_index(drop=True),
            'val': val.reset_index(drop=True),
            'test': test.reset_index(drop=True),
            'emotion_map': self.emotion_map,
            'reverse_emotion_map': self.reverse_emotion_map
        }
    
    def load_audio(self, audio_path: str, sr: int = None) -> Tuple[np.ndarray, int]:
        """Load audio file"""
        if sr is None:
            sr = self.sr
        try:
            y, sr = librosa.load(audio_path, sr=sr)
            return y, sr
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            return None, sr
    
    def extract_mfcc(self, audio: np.ndarray, sr: int, n_mfcc: int = 40) -> np.ndarray:
        """Extract MFCC features"""
        if audio is None or len(audio) == 0:
            return np.zeros((n_mfcc, 1))
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
        return mfcc
    
    def extract_spectrogram(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract mel-spectrogram features"""
        if audio is None or len(audio) == 0:
            return np.zeros((128, 1))
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def extract_prosody_features(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract prosody features (pitch, energy, etc.)"""
        features = []
        
        # Energy
        S = librosa.magphase(librosa.stft(audio))[0]
        energy = np.sqrt(np.sum(S**2, axis=0))
        features.append(np.mean(energy))
        features.append(np.std(energy))
        
        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        features.append(np.mean(zcr))
        features.append(np.std(zcr))
        
        # MFCC statistics
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
        features.extend(np.mean(mfcc, axis=1))
        features.extend(np.std(mfcc, axis=1))
        
        return np.array(features)


class TextPreprocessor:
    """Preprocess text data"""
    
    def __init__(self, max_length: int = 100):
        self.max_length = max_length
        self.tokenizer = None
        self.word_index = {}
        
    def fit(self, texts: List[str], num_words: int = 10000):
        """Fit tokenizer on texts"""
        from tensorflow.keras.preprocessing.text import Tokenizer
        self.tokenizer = Tokenizer(num_words=num_words, oov_token="<OOV>")
        self.tokenizer.fit_on_texts(texts)
        self.word_index = self.tokenizer.word_index
        
    def preprocess(self, text: str) -> str:
        """Clean and preprocess text"""
        import re
        # Convert to lowercase
        text = text.lower()
        # Remove special characters and extra spaces
        text = re.sub(r'[^a-z0-9\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts to sequences"""
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        sequences = self.tokenizer.texts_to_sequences(texts)
        padded = pad_sequences(sequences, maxlen=self.max_length, padding='post')
        return padded
    
    def get_vocab_size(self) -> int:
        """Get vocabulary size"""
        return len(self.word_index) + 1
