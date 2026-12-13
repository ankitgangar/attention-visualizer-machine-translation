import json
from pathlib import Path
import numpy as np
from flask import Flask, jsonify, render_template, request
from model import build_model
from train import tokenize

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 8192
weights = ROOT / 'model' / 'translator.weights.h5'
vocab_file = ROOT / 'model' / 'vocabulary.json'
network = None
if weights.exists() and vocab_file.exists():
    config = json.loads(vocab_file.read_text(encoding='utf-8'))
    source_ids = {w:i for i,w in enumerate(config['source'])}
    target_words = config['target']
    network = build_model(len(source_ids), len(target_words))
    network.load_weights(weights)


@app.get('/')
def index():
    return render_template('index.html')


@app.post('/api/translate')
def translate():
    if network is None:
        return jsonify(error='Model not trained. Run python train.py and restart the app.'), 503
    data = request.get_json(silent=True)
    sentence = data.get('sentence', '') if isinstance(data, dict) else ''
    if not isinstance(sentence, str) or len(sentence) > 500:
        return jsonify(error='Enter a sentence of at most 500 characters.'), 400
    tokens = tokenize(sentence)
    if not tokens or len(tokens) > config['max_length']:
        return jsonify(error=f'Enter 1–{config["max_length"]} tokens.'), 400
    source = np.array([[source_ids.get(t, 1) for t in tokens]], dtype=np.int32)
    prefix, words, attention = [2], [], []
    for _ in range(config['max_length'] - 1):
        logits, scores = network([source, np.array([prefix], dtype=np.int32)], training=False)
        values = logits[0, -1].numpy().copy()
        values[[0, 2]] = -np.inf
        next_id = int(np.argmax(values))
        if next_id == 3:
            break
        words.append(target_words[next_id])
        attention.append(scores[0, -1].numpy().tolist())
        prefix.append(next_id)
    return jsonify(translation=' '.join(words), source_tokens=tokens, target_tokens=words, attention=attention,
                   unknown_tokens=[t for t in tokens if t not in source_ids])


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860)
