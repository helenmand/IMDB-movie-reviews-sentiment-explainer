# 🎬 DistilBERT Sentiment Analysis on IMDB Reviews

## 🔎 Overview
This project fine-tunes a DistilBERT Transformer for binary sentiment classification on movie reviews from the Stanford IMDB dataset. The model is deployed through a Streamlit app, enabling real-time predictions on custom reviews or test samples. Each prediction is accompanied by a softmax-based confidence score and token-level attribution visualisations, generated using Layer Integrated Gradients, to reveal which words most strongly influenced the model’s decision.

<div style="display: flex; justify-content: space-between;">
  <img src="images/demo.png" alt="app-demo" style="width: 80%;">
</div>

## 🗒️ Performance 
The fine-tuned model achieved a 93% F1-score and performed symmetrically well on both positive and negative reviews.

<div style="display: flex; justify-content: space-between;">
  <img src="images/conf_matrix.png" alt="confusion-matrix" style="width: 30%;">
</div>

## ⚙️ Methodology
In the `data_exploration_and_finetune.ipynb`, one can find the methodology followed to fine-tune the model and explore the data. The workflow begins with dataset exploration and preprocessing. IMDB contains 25,000 training and 25,000 test reviews, balanced between positive and negative labels. Reviews are tokenised using Hugging Face’s `AutoTokenizer`. Non-informative words such as “film” and “movie” are filtered, and sequences are padded or truncated to a consistent length for model input.

Model fine-tuning uses DistilBERT with a linear learning rate scheduler and warm-up steps, optimising binary cross-entropy loss. The notebook allows further experimentation with hyperparameters, evaluation metrics, and different training strategies. 

## 💭 Explainability - Interpretability
For model explainability, the project uses Captum’s `LayerIntegratedGradients` (LIG) to measure token-level contributions. LIG works by defining a baseline input (all padding tokens) and computing gradients of the model’s output while interpolating from the baseline to the actual input. These gradients are integrated along the interpolation path to assign an attribution score to each token, indicating how much it contributed to the final prediction.

The confidence score reported in the app is derived from the model’s softmax probabilities. After computing logits for each class, softmax converts them into probabilities that sum to 1. The predicted class is the one with the highest probability, and that probability value is shown as “confidence.” For example, a confidence of 99.37% means the model assigns 0.9937 probability to the predicted sentiment class.

## 🚀 Deployment and Usage
The Streamlit app serves as a web interface. Users can input custom reviews or select random samples from the test set. The app displays predicted sentiment, confidence, and detailed token attributions.

The project is Dockerized for reproducible deployment. The model has to be fetched from Hugging Face.

## Quick Start
Clone the repository and move into the project folder:
```bash
git clone https://github.com/helenmand/DistilBERT-IMDB-sentiment-explainer.git
cd DistilBERT-IMDB-sentiment-explainer
```
1️⃣ To run locally, install dependencies:
```bash 
pip install -r requirements.txt
```
And run the app locally:
```bash 
streamlit run app.py
```
2️⃣ Or, using Docker:
```bash 
docker build -t sentiment-app .
docker run -p 8501:8501 sentiment-app
```
