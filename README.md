# Text Emotion → Emoji Classifier

A deep-learning model that reads an English sentence, predicts the emotion behind it, and answers with the matching emoji.

| Emotion | joy | sadness | anger | fear | love | surprise |
|---|---|---|---|---|---|---|
| Emoji | 😊 | 😢 | 😠 | 😨 | ❤️ | 😮 |

**Tools:** Python · TensorFlow / Keras · scikit-learn · pandas

## Approach

1. **Data:** 20,000 labelled sentences (16k train / 2k val / 2k test), 6 emotions.
2. **Cleaning:** lower-casing, removing non-letters, dropping empty rows.
3. **Tokenisation:** 5,000-word vocabulary, sequences padded to 30 tokens.
4. **Class imbalance:** oversampling of minority emotions plus balanced class weights.
5. **Model:** Embedding (128) → Bidirectional LSTM (100) → Bidirectional LSTM (50) → Dense (64) → Dropout → Softmax.
6. **Training:** Adam, early stopping and learning-rate reduction on validation accuracy.

## Results

- **93.4% accuracy** on the held-out split (weighted F1 0.93).

![Training history](images/training_history.png)
![Confusion matrix](images/confusion_matrix.png)

## Try it

```python
emoji, confidence, emotion = predict_emoji("I am so happy today", model, tokenizer, label_encoder)
# returns the emoji, the model's confidence, and the emotion name
```

## Run it yourself

1. Download the [Emotions dataset for NLP](https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp) from Kaggle and put `train.txt`, `val.txt` and `test.txt` in a `data/` folder.
2. `pip install -r requirements.txt`
3. Open `emotion_to_emoji.ipynb` and run all cells.
