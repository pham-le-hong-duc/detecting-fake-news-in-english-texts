# Fake News Detection with NLP

> A comparative study of traditional ML vs. modern Transformers for fake news classification

## Overview

Natural Language Processing project comparing **traditional ML** (TF-IDF + classifiers) with **Transformer models** (BERT, XLNet) for detecting fake news in English texts.

**Key Results**: Achieved **99.33% accuracy** with BERT/XLNet, significantly outperforming classical approaches.

## Highlights

- **Dual Approach**: Traditional ML (5 models) vs. Deep Learning (2 transformers)
- **Dataset**: 68,600 news articles (balanced classes)
- **Best Model**: BERT & XLNet both achieve 99.33% accuracy
- **Modular Design**: Clean code architecture with separate preprocessing pipelines

## Performance Comparison

| Model | Accuracy | Notes |
|-------|----------|-------|
| **BERT-base-cased** | **99.33%** | 108M params, fine-tuned 2 epochs |
| **XLNet-base-cased** | **99.33%** | 117M params, fine-tuned 1 epoch |
| Logistic Regression (TF-IDF) | 95.50% | Best traditional model |
| SVM (TF-IDF) | 94.15% | Strong baseline |
| Random Forest | 92.79% | - |
| Decision Tree | 89.67% | - |
| Naive Bayes | 88.40% | - |

## Technical Stack

**Traditional ML**: scikit-learn, TF-IDF, CountVectorizer  
**Deep Learning**: PyTorch, Transformers (Hugging Face)  
**Preprocessing**: NLTK, custom text cleaning pipelines  
**Visualization**: Matplotlib, Seaborn, WordCloud

## Quick Start

```bash
# Install dependencies
pip install torch transformers scikit-learn pandas nltk

# Run inference with pre-trained model
from inference import ModelInferencer

inferencer = ModelInferencer(model_path="pipline bert-base-cased/", df=test_data)
predictions = inferencer.infer()
```

## Project Structure

```
├── Code.ipynb                          # Main implementation notebook
├── DataSet_Misinfo_FAKE.csv           # Fake news dataset
├── DataSet_Misinfo_TRUE.csv           # True news dataset
├── pipline bert-base-cased/           # Fine-tuned BERT model
├── pipline xlnet-base-cased/          # Fine-tuned XLNet model
└── Report.pdf                         # Detailed technical report
```

## Methodology

### Data Preprocessing
- **Traditional ML**: Aggressive cleaning (stopwords, lemmatization, special chars removal)
- **Transformers**: Minimal preprocessing to preserve context
- Text length filtering (1-90 percentile) to remove outliers

### Training Strategy
- **RandomizedSearchCV** for hyperparameter tuning (ML models)
- **AdamW** optimizer with learning rate warmup (Transformers)
- **Early Stopping** to prevent overfitting
- **Gradient Clipping** for training stability

### Model Architectures
- **Traditional**: TF-IDF → Classifier (LR, SVM, RF, NB, DT)
- **Transformers**: Pretrained model → Fine-tuning → Classification head

## Key Insights

- Transformers significantly outperform traditional methods (+4% accuracy)
- Logistic Regression + TF-IDF provides strong baseline (95.5%)
- Both BERT and XLNet converge quickly (1-2 epochs) thanks to pretraining
- Minimal preprocessing works better for transformer models  

## Team

**Authors**: Lê Quốc An, Phạm Lê Hồng Đức, Lê Đức Hòa  
**Institution**: University of Science, VNUHCM  
**Course**: Natural Language Processing (2025)

## References

- Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers" (2019)
- Yang et al., "XLNet: Generalized Autoregressive Pretraining" (2019)
- Dataset: [Kaggle - Fake and Real News](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset)

---

**Full Report**: See `Report.pdf` for detailed analysis, visualizations, and methodology
