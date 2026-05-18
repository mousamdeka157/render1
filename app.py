import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pickle
import re
import tensorflow as tf

tf.config.set_visible_devices([], 'GPU')
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)

from flask import Flask, render_template, request
from tensorflow.keras.layers import Layer
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Custom AttentionLayer definition
class AttentionLayer(Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='attention_weight', shape=(input_shape[-1], input_shape[-1]),
                                 initializer='glorot_uniform', trainable=True)
        self.b = self.add_weight(name='attention_bias', shape=(input_shape[-1],),
                                 initializer='zeros', trainable=True)
        self.u = self.add_weight(name='context_vector', shape=(input_shape[-1],),
                                 initializer='glorot_uniform', trainable=True)
        super(AttentionLayer, self).build(input_shape)

    def call(self, x):
        score = tf.nn.tanh(tf.tensordot(x, self.W, axes=[2, 0]) + self.b)
        attention_weights = tf.nn.softmax(tf.tensordot(score, self.u, axes=[2, 0]), axis=1)
        context_vector = tf.reduce_sum(attention_weights[..., tf.newaxis] * x, axis=1)
        return context_vector

    def get_config(self):
        return super(AttentionLayer, self).get_config()

    @classmethod
    def from_config(cls, config):
        return cls(**config)

# Text cleaning
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ✅ Lazy loading — model loads only on first prediction, not at startup
_model = None
_preprocessing = None

def get_model():
    global _model, _preprocessing
    if _model is None:
        from tensorflow.keras.models import model_from_json
        with open("model_config.json", "r") as f:
            model_json = f.read()
        _model = model_from_json(model_json, custom_objects={'AttentionLayer': AttentionLayer})
        _model.load_weights("model_weights.h5")
        _model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    if _preprocessing is None:
        with open("preprocessing.pkl", "rb") as f:
            _preprocessing = pickle.load(f)

    return _model, _preprocessing

def predict_disease(symptoms):
    model, preprocessing = get_model()
    tokenizer = preprocessing["tokenizer"]
    label_encoder = preprocessing["label_encoder"]

    symptoms_cleaned = clean_text(symptoms)
    seq = tokenizer.texts_to_sequences([symptoms_cleaned])
    pad = pad_sequences(seq, maxlen=150)
    pred = model.predict(pad)[0]
    predicted_index = np.argmax(pred)
    predicted_label = label_encoder.inverse_transform([predicted_index])[0]
    confidence = float(pred[predicted_index]) * 100
    return predicted_label, confidence

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    symptoms = request.form['symptoms']
    prediction, confidence = predict_disease(symptoms)
    return render_template('index.html', prediction=prediction, confidence=confidence, symptoms=symptoms)

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)