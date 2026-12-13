---
title: Machine Translation Attention Visualizer
sdk: docker
app_port: 7860
---
# Build an Attention Visualizer for Machine Translation

Subject: Deep Learning for Data Science

A recurrent GRU encoder-decoder with single additive (Bahdanau-style) attention, trained from scratch on English–French sentence pairs. Flask provides the translation API and a browser-based interactive heatmap. No head or layer selector is needed because there is only one attention layer and no multi-head attention.

## Windows setup (PowerShell)

Install 64-bit Python 3.11 first. Open PowerShell inside this extracted folder.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe app.py
```

Open http://localhost:7860 and enter an English sentence, for example `I am happy.`

Training downloads the English–French corpus automatically from https://www.manythings.org/anki/ (Tatoeba sentence data; original corpus attribution remains in the downloaded file). If automatic download fails, download `fra-eng.zip` from that page and extract `fra.txt` into `dataset/` beside train.py. The script randomly selects 12,500 distinct tokenized pairs after length filtering: 10,000 training, 1,250 validation and 1,250 test. Vocabulary is built only from training data. Training uses teacher forcing and masks padding in loss and attention. Early stopping monitors validation loss. Test token accuracy is teacher-forced, not a free-generation translation score.

The trained weights and vocabulary are saved in `model/`. Training is required before the API can translate. The model is small and may produce imperfect translations or unknown words. Attention weights show learned alignment, not proof of causal importance.

## Public deployment (required)

1. Train locally and confirm both `model/translator.weights.h5` and `model/vocabulary.json` exist.
2. Create a public Docker Space at https://huggingface.co/new-space and select the blank Docker template and CPU hardware.
3. Upload the project source, README.md, Dockerfile, requirements.txt, templates/, static/, and the two trained model files, preserving directories. Do not upload .venv or dataset. The README front matter configures the Space port.
4. After the Space builds, open its App tab and test a translation and heatmap. Submit the public Space URL with the project source.

## API

POST `/api/translate` with JSON `{"sentence":"I am happy."}`. The response contains translation, source_tokens, target_tokens, attention (one row per displayed generated token, one column per input token), and unknown_tokens. End-of-sequence is not displayed. Hover over a heatmap cell to inspect the weight.

## Submission

Upload project source and trained model files to GitHub if your submission uses a repository. Include the working public application URL. No database or authentication is required.
https://attention-visualizer-machine-translation.onrender.com
