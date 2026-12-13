import argparse
import json
import random
import re
import unicodedata
import urllib.request
import zipfile
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from model import build_model, masked_loss, masked_accuracy

ROOT = Path(__file__).resolve().parent
MAX_LENGTH = 18
SEED = 42


def tokenize(text):
    text = unicodedata.normalize('NFC', text.lower().replace('’', "'"))
    return re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)*|\d+|[^\w\s]", text, re.UNICODE)


def load_pairs(count):
    folder = ROOT / 'dataset'
    folder.mkdir(exist_ok=True)
    path = folder / 'fra.txt'
    if not path.exists():
        archive = folder / 'fra-eng.zip'
        print('Downloading English–French corpus...')
        urllib.request.urlretrieve('https://www.manythings.org/anki/fra-eng.zip', archive)
        with zipfile.ZipFile(archive) as z:
            path.write_bytes(z.read('fra.txt'))
    pairs = set()
    for line in path.read_text(encoding='utf-8').splitlines():
        fields = line.split('\t')
        if len(fields) < 2:
            continue
        a, b = map(tokenize, fields[:2])
        if 1 <= len(a) <= MAX_LENGTH and 1 <= len(b) <= MAX_LENGTH - 2:
            pairs.add((tuple(a), tuple(b)))
    pairs = sorted(pairs)
    random.Random(SEED).shuffle(pairs)
    if len(pairs) < count:
        raise ValueError(f'Only {len(pairs)} usable pairs found; need {count}.')
    return pairs[:count]


def vocabulary(sentences):
    from collections import Counter
    counts = Counter(word for sentence in sentences for word in sentence)
    words = ['<pad>', '<unk>', '<start>', '<end>']
    return words + [w for w, _ in counts.most_common(7996)]


def encode(tokens, mapping):
    return [mapping.get(t, 1) for t in tokens]


def arrays(pairs, src, tgt):
    x = [encode(a, src) for a, _ in pairs]
    y = [[2] + encode(b, tgt) + [3] for _, b in pairs]
    x = keras.utils.pad_sequences(x, maxlen=MAX_LENGTH, padding='post')
    y = keras.utils.pad_sequences(y, maxlen=MAX_LENGTH, padding='post')
    return [x, y[:, :-1]], y[:, 1:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--pairs', type=int, default=12500)
    args = parser.parse_args()
    if args.pairs < 12500:
        parser.error('Use at least 12500 pairs so 80% training contains 10000 pairs.')
    keras.utils.set_random_seed(SEED)
    pairs = load_pairs(args.pairs)
    n, m = int(len(pairs)*.8), int(len(pairs)*.9)
    train, val, test = pairs[:n], pairs[n:m], pairs[m:]
    source = vocabulary(a for a, _ in train)
    target = vocabulary(b for _, b in train)
    src = {w:i for i,w in enumerate(source)}
    tgt = {w:i for i,w in enumerate(target)}
    network = build_model(len(source), len(target))
    trainer = keras.Model(network.inputs, network.outputs[0])
    trainer.compile(optimizer='adam', loss=masked_loss, metrics=[masked_accuracy])
    x, y = arrays(train, src, tgt)
    vx, vy = arrays(val, src, tgt)
    print(f'Train: {len(train)}, validation: {len(val)}, test: {len(test)}')
    trainer.fit(x, y, validation_data=(vx, vy), epochs=args.epochs, batch_size=64,
                callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)])
    tx, ty = arrays(test, src, tgt)
    print('Test loss and teacher-forced token accuracy:', trainer.evaluate(tx, ty))
    output = ROOT / 'model'
    output.mkdir(exist_ok=True)
    network.save_weights(output / 'translator.weights.h5')
    (output / 'vocabulary.json').write_text(json.dumps({'source':source,'target':target,'max_length':MAX_LENGTH}, ensure_ascii=False), encoding='utf-8')
    print('Model saved. Run python app.py')


if __name__ == '__main__':
    main()
