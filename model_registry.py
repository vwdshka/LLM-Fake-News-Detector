import os
import pickle
import logging
from typing import Any
import torch
import torch.nn.functional as F
import tensorflow as tf
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification
from tensorflow.keras.utils import pad_sequences

from model_interface import AbstractNewsModel, ModelStatus, PredictionResult

logger = logging.getLogger(__name__)

class SklearnModel(AbstractNewsModel):
    def __init__(self, config):
        super().__init__("baseline", config)
        self.model = None
        self.vectorizer = None

    def load(self):
        self.status = ModelStatus.LOADING
        try:
            model_path = os.path.join(self.config.MODELS_DIR, 'baseline_model.pkl')
            vect_path = os.path.join(self.config.MODELS_DIR, 'tfidf_vectorizer.pkl')

            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            with open(vect_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            self.status = ModelStatus.READY
            logger.info(f"[{self.name}] Loaded successfully.")
        except Exception as e:
            self.status = ModelStatus.FAILED
            self.error_message = str(e)
            logger.error(f"[{self.name}] Load failed: {e}")

    def predict(self, text: str) -> PredictionResult:
        if self.status != ModelStatus.READY:
            return PredictionResult("N/A", 0.0, meta={"error": "Model not ready"})

        try:
            vect = self.vectorizer.transform([text])
            prob_fake = self.model.predict_proba(vect)[0][1]
            
            label = self.config.LABEL_FAKE if prob_fake > 0.5 else self.config.LABEL_REAL
            conf = prob_fake if prob_fake > 0.5 else (1 - prob_fake)
            return PredictionResult(label, round(conf * 100, 2))
        except Exception as e:
            logger.error(f"[{self.name}] Inference error: {e}")
            return PredictionResult("ERROR", 0.0)


class BertModelWrapper(AbstractNewsModel):
    def __init__(self, config):
        super().__init__("bert", config)
        self.tokenizer = None
        self.model = None
        self.device = self._get_device()

    def _get_device(self):
        if torch.cuda.is_available(): return torch.device("cuda")
        if torch.backends.mps.is_available(): return torch.device("mps")
        return torch.device("cpu")

    def load(self):
        self.status = ModelStatus.LOADING
        try:
            path = os.path.join(self.config.MODELS_DIR, "bert_fake_news")
            
            self.tokenizer = BertTokenizer.from_pretrained(path)
            self.model = BertForSequenceClassification.from_pretrained(path)
            self.model.to(self.device)
            self.model.eval()

            dummy_input = self.tokenizer("warmup", return_tensors="pt").to(self.device)
            with torch.no_grad():
                self.model(**dummy_input)

            self.status = ModelStatus.READY
            logger.info(f"[{self.name}] Loaded on {self.device}.")
        except Exception as e:
            self.status = ModelStatus.FAILED
            self.error_message = str(e)
            logger.error(f"[{self.name}] Load failed: {e}")

    def predict(self, text: str) -> PredictionResult:
        if self.status != ModelStatus.READY:
            return PredictionResult("N/A", 0.0, meta={"error": "Model not ready"})

        try:
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=self.config.BERT_MAX_LEN
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = F.softmax(outputs.logits, dim=1)
            
            fake_prob = probs[0][1].item()
            label = self.config.LABEL_FAKE if fake_prob > 0.5 else self.config.LABEL_REAL
            conf = fake_prob if fake_prob > 0.5 else (1 - fake_prob)
            
            return PredictionResult(label, round(conf * 100, 2))
        except Exception as e:
            return PredictionResult("ERROR", 0.0)


class LstmModelWrapper(AbstractNewsModel):
    def __init__(self, config):
        super().__init__("lstm", config)
        self.tokenizer = None
        self.model = None

    def load(self):
        self.status = ModelStatus.LOADING
        try:
            model_path = os.path.join(self.config.MODELS_DIR, "tensorflow_lstm.keras")
            tok_path = os.path.join(self.config.MODELS_DIR, 'lstm_tokenizer.pkl')

            self.model = tf.keras.models.load_model(model_path)
            with open(tok_path, 'rb') as f:
                self.tokenizer = pickle.load(f)

            self.status = ModelStatus.READY
            logger.info(f"[{self.name}] Loaded successfully.")
        except Exception as e:
            self.status = ModelStatus.FAILED
            self.error_message = str(e)
            logger.error(f"[{self.name}] Load failed: {e}")

    def predict(self, text: str) -> PredictionResult:
        if self.status != ModelStatus.READY:
            return PredictionResult("N/A", 0.0, meta={"error": "Model not ready"})

        try:
            seq = self.tokenizer.texts_to_sequences([text])
            padded = pad_sequences(
                seq, 
                maxlen=self.config.LSTM_MAX_LEN, 
                padding='post', 
                truncating='post'
            )
            
            pred = self.model.predict(padded, verbose=0)[0][0]
            
            label = self.config.LABEL_FAKE if pred > 0.5 else self.config.LABEL_REAL
            conf = pred if pred > 0.5 else (1 - pred)
            return PredictionResult(label, round(conf * 100, 2))
        except Exception as e:
            return PredictionResult("ERROR", 0.0)