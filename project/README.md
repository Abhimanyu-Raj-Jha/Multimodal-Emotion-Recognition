# Multimodal Emotion Recognition System

## Project Overview

This project implements a comprehensive **multimodal emotion recognition system** that recognizes emotions from speech, text, and the combination of both modalities. The system uses deep learning architectures optimized for each modality and incorporates advanced fusion techniques for multimodal learning.

### Key Features

**Speech Emotion Recognition** - LSTM with Mel-Spectrogram features  
**Text Emotion Recognition** - Bidirectional LSTM with word embeddings  
**Multimodal Fusion** - Late fusion of speech and text representations  
**Comprehensive Analysis** - Per-emotion accuracy, confusion matrices, failure case analysis  
**Visualization** - t-SNE visualizations of learned representations  

## 1. Installation (5 minutes)

```bash
# Clone or download the project
cd project

# Create virtual environment
python -m venv venv
source venv/bin/activate  

# Install dependencies
pip install -r requirements.txt
```

## 2. Prepare Dataset

### Download from Kaggle
```bash
# Install kaggle CLI
pip install kaggle

kaggle datasets download -d ejlok1/toronto-emotional-speech-set-tess
unzip toronto-emotional-speech-set-tess.zip
```

## 3. Train All Models

```bash
# Basic usage
python train_all.py ~/data/TESS

# With custom output directory
python train_all.py ~/data/TESS --output ./my_results

```

## 4. Results

Check the `Results/` folder:
```
Results/
├── speech_emotion_model.h5         
├── text_emotion_model.h5           
├── fusion_emotion_model.h5         
├── speech_results.json
├── text_results.json
├── fusion_results.json
├── RESULTS_SUMMARY.json            
└── plots/
    ├── model_comparison.png
    ├── speech_training_history.png
    ├── text_training_history.png
    ├── fusion_training_history.png
    ├── speech_confusion_matrix.png
    ├── text_confusion_matrix.png
    ├── fusion_confusion_matrix.png
    ├── speech_representations_tsne.png
    ├── text_representations_tsne.png
    └── fusion_representations_tsne.png
```

## 5. Individual Model Training

### Speech Model Only
```bash
python models/speech_pipeline/train.py ~/data/TESS
python models/speech_pipeline/test.py
```

### Text Model Only
```bash
python models/text_pipeline/train.py ~/data/TESS
python models/text_pipeline/test.py
```

### Fusion Model Only
```bash
python models/fusion_pipeline/train.py ~/data/TESS
python models/fusion_pipeline/test.py
```

## 6. Project Structure

```
project/
├── data_loader.py              
├── train_all.py               
├── requirements.txt           
├── README.md                  
├── REPORT.md                  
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
└── Results/                   
    ├── plots/
    └── *.h5, *.json
```
