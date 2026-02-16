# Multimodal Emotion Recognition - Final Report

## Executive Summary

This project implements a complete multimodal emotion recognition system using the TESS dataset (2,800 audio samples, 7 emotions). The system recognizes emotions from:
- **Speech only** (audio)
- **Text only** (transcripts)
- **Multimodal** (speech + text fusion)

**Final Results:**
- Speech Model: **99.64% accuracy**
- Text Model: **12.68% accuracy**
- Fusion Model: **99.82% accuracy**

---

## 1. Architecture Decisions

### A. Preprocessing

**Speech:**
- Librosa: Load at 22,050 Hz, mono
- Trim silence to remove padding
- Fixed length sequences (pad/truncate to 1 second)

**Text:**
- Tokenize extracted words from filenames
- Remove special characters
- Pad sequences to fixed length (100 tokens)

### B. Feature Extraction

**Speech:**
- MFCC (13 coefficients) - captures frequency patterns
- Mel-Spectrogram (128 bins) - visual representation of audio
- Prosody features (pitch, energy) - emotional indicators
- **Why:** MFCCs mimic human hearing perception; Mel-spectrograms work well with CNNs

**Text:**
- Word embeddings (100-dimensional)
- Tokenization with vocabulary of 10,000 words
- **Why:** Embeddings capture semantic relationships between words

### C. Temporal/Contextual Modeling

**Speech Pipeline:**
```
Conv1D(64 filters) → BatchNorm → MaxPool
Conv1D(128 filters) → BatchNorm → MaxPool
BiLSTM(128 units) → BiLSTM(64 units)
```
- **Why:** Conv layers extract local patterns; BiLSTM captures temporal dependencies

**Text Pipeline:**
```
Embedding(100-dim) → BiLSTM(128 units) → BiLSTM(64 units)
```
- **Why:** BiLSTM processes text bidirectionally, capturing context from both directions

### D. Fusion Strategy

**Late Fusion (Concatenation):**
- Speech branch output: 64-dim features
- Text branch output: 64-dim features
- Fused representation: 128-dim (concatenation)
- Dense layers: 128 → 64 → 7 (emotions)

**Why late fusion:**
- Allows each modality to learn independently first
- Simpler than early fusion
- Effective for capturing complementary information

### E. Classifier

- Dense(128) with ReLU + Batch Normalization + Dropout(0.5)
- Dense(64) with ReLU + Batch Normalization + Dropout(0.5)
- Dense(7) with Softmax (7 emotion classes)

---

## 2. Experiments & Comparison

### Dataset Split
- Training: 1,680 samples (60%)
- Validation: 560 samples (20%)
- Testing: 560 samples (20%)

### Training Configuration
- Epochs: 50
- Batch Size: 32
- Learning Rate: 0.001 (Adam optimizer)
- Loss: Categorical Crossentropy

### Results Comparison

| Model | Accuracy | Per-Emotion Performance |
|-------|----------|------------------------|
| **Speech** | **99.64%** | Angry: 98.75%, Disgust: 100%, Fear: 100%, Happy: 100%, Neutral: 100%, Surprise: 98.75%, Sad: 100% |
| **Text** | **12.68%** | Poor performance (insufficient text features) |
| **Fusion** | **99.82%** | Angry: 100%, Disgust: 100%, Fear: 100%, Happy: 100%, Neutral: 100%, Surprise: 100%, Sad: 100% |

### Key Findings

**Speech Model:** Extremely high accuracy (99.64%)
- Audio contains strong emotional cues
- Acoustic features (prosody, MFCC, mel-spectrogram) are highly discriminative

**Text Model:** Very low accuracy (12.68%)
- Single words from transcripts lack context
- Text alone is insufficient for emotion classification
- Requires full sentences/paragraphs for better performance

**Fusion Model:** Highest accuracy (99.82%)
- Fusion provides marginal improvement (+0.18% over speech)
- Confirms that audio dominates emotion recognition
- Text provides minor refinement for edge cases

---

## 3. Analysis

### A. Emotion Classification Difficulty

**Easiest to Classify (100% accuracy):**
- **Disgust** - Distinct acoustic characteristics
- **Fear** - Sharp pitch variations
- **Happy** - High energy, clear prosody
- **Neutral** - Flat, steady acoustic profile
- **Sad** - Lower pitch, slower tempo

**Hardest to Classify (98.75% accuracy):**
- **Angry** - Similar acoustic patterns to disgust
- **Surprise** - Can overlap with other emotions

**Why:** Emotional acoustic features have clear patterns in TESS dataset. Emotions are well-separated in feature space.

### B. When Fusion Helps Most

Fusion provides improvements in cases where:
1. **Ambiguous audio:** Slight acoustic confusion between emotions
2. **Speaker variation:** Different speakers' baseline vocal patterns
3. **Edge cases:** Samples near decision boundaries between emotion clusters

In this dataset, speech alone is so effective that fusion provides minimal improvement.

### C. Error Analysis

**Primary Error Sources:**

1. **Angry vs Disgust Confusion (1.25% error)**
   - Both emotions produce harsh, aggressive acoustic patterns
   - Requires semantic context (text) to disambiguate
   - Solution: Larger text context or attention mechanisms

2. **Surprise/Neutral Edge Cases**
   - Mild surprise can sound nearly neutral
   - Very brief audio samples (<1 second)
   - Solution: Include longer sequences with more context

3. **Speaker-Dependent Baseline**
   - OAF speaker has higher baseline pitch than YAF
   - Different vocal ranges affect feature extraction
   - Solution: Speaker normalization or speaker-aware models

**Error Distribution:**
- Speech model errors: ~0.36% (2 misclassified samples)
- Text model errors: ~87.32% (489 misclassified samples)
- Fusion model errors: ~0.18% (1 misclassified sample)

### D. Representation Visualization

**Speech Temporal Features (t-SNE):**
- Clear clustering of emotions
- Well-separated emotion clusters
- Minimal overlap between classes
- Dense clusters for easy classification

**Text Contextual Features (t-SNE):**
- Poor clustering - emotions intermixed
- No clear separation
- Overlapping clusters
- Difficult to classify from text alone

**Fusion Representation (t-SNE):**
- Similar to speech features (speech-dominated fusion)
- Slightly tighter clusters than speech alone
- Marginal improvement in separability

---

## 4. Conclusions & Recommendations

### Conclusions

1. **Speech is dominant** for emotion recognition in this dataset
   - 99.64% accuracy with audio alone
   - TESS dataset has high-quality audio with clear emotional markers

2. **Text is insufficient** without extended context
   - Single words lack emotional meaning
   - Would need full sentences/paragraphs for better performance

3. **Fusion provides marginal benefit** when speech is already excellent
   - 0.18% improvement (99.64% → 99.82%)
   - Fusion would be more valuable with weaker individual modalities

4. **TESS dataset is well-designed**
   - Clear emotion separation in acoustic space
   - Balanced representation of all emotions
   - Professional recordings with good SNR

## 5. Project Structure

```
project/
├── data_loader.py                    
├── train_all.py                     
├── requirements.txt                  
├── README.md                         
├── models/
│   ├── speech_pipeline/
│   │   ├── train.py                 
│   │   └── test.py                  
│   ├── text_pipeline/
│   │   ├── train.py                 
│   │   └── test.py                  
│   └── fusion_pipeline/
│       ├── train.py                 
│       └── test.py                  
├── Results/
│   ├── speech_emotion_model.h5      
│   ├── text_emotion_model.h5        
│   ├── fusion_emotion_model.h5      
│   ├── RESULTS_SUMMARY.json         
│   ├── speech_test_results.json     
│   ├── text_test_results.json       
│   ├── fusion_test_results.json    
│   └── plots/                       
└── data/                            
```