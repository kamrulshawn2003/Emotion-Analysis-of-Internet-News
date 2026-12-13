# Emotion Analysis of Internet News

Chinese news sentiment classification into **正面 Positive / 中性 Neutral / 负面 Negative**. Two models are included:

- A **TextCNN baseline** in TensorFlow/Keras with jieba segmentation and 5-fold cross-validation (`code.ipynb`).
- A **fine-tuned `hfl/chinese-bert-wwm-ext`** classifier in PyTorch/Transformers, plus a **Gradio demo** for live prediction.

## Dataset

| File | Rows | Description |
| --- | --- | --- |
| `Train_DataSet.csv` | ~25 MB | `id, title, content` — Chinese news articles |
| `Train_DataSet_Label.csv` | ~260 KB | `id, label` — 0 = Positive, 1 = Neutral, 2 = Negative |
| `Test_DataSet.csv` | ~25 MB | `id, title, content` — unlabeled test split |

Text is built as `title + "。" + content`. Labels are joined on `id` with an inner merge; the training scripts use a stratified 85/15 train–validation split (`random_state=42`).

## Results

Fine-tuned BERT (`train_log.txt`), best checkpoint by validation macro-F1:

| Epoch | Val accuracy | Val macro-F1 |
| --- | --- | --- |
| 1 | 0.8465 | 0.8115 |
| 2 | 0.8501 | 0.8022 |
| 3 | 0.8483 | 0.8083 |
| 4 | **0.8565** | **0.8179** |

Hyperparameters: max length 256, batch 32, 5 epochs, lr 2e-5, weight decay 0.01, linear warmup over 10% of steps.

The TextCNN baseline prints its own 5-fold average accuracy and macro-F1 when run.

## Project structure

```
.
├── app.py                   # Gradio web demo for the BERT model
├── train_bert_gpu.py        # Fine-tune chinese-bert-wwm-ext on GPU
├── eval_bert.py             # Evaluate the saved checkpoint on the val split
├── code.ipynb               # TextCNN baseline (Keras, 5-fold CV)
├── train_log.txt            # Training log of the BERT run
├── bert_sentiment/          # Saved checkpoint (config + tokenizer; weights excluded)
├── Train_DataSet.csv
├── Train_DataSet_Label.csv
├── Test_DataSet.csv
└── LICENSE
```

## Setup

```bash
pip install -r requirements.txt
```

The scripts default to the `https://hf-mirror.com` endpoint (`HF_ENDPOINT`) for downloading the pretrained model; remove or change that line in `train_bert_gpu.py` / `eval_bert.py` / `app.py` if you have direct Hugging Face access.

## Usage

Train (CUDA GPU recommended, ~15 min on an RTX 4060 for 4 epochs):

```bash
python train_bert_gpu.py
```

Evaluate the saved model:

```bash
python eval_bert.py
```

Run the demo at <http://127.0.0.1:7860>:

```bash
python app.py
```

## Model weights

`bert_sentiment/model.safetensors` (~409 MB) is **not** committed, because it exceeds GitHub's 100 MB per-file limit. To use `app.py` or `eval_bert.py`, either:

1. **Download the released checkpoint** from [Releases](https://github.com/kamrulshawn2003/Emotion-Analysis-of-Internet-News/releases/latest) and drop `model.safetensors` into `bert_sentiment/`:

   ```bash
   curl -L -o bert_sentiment/model.safetensors \
     https://github.com/kamrulshawn2003/Emotion-Analysis-of-Internet-News/releases/latest/download/model.safetensors
   ```

2. Run `python train_bert_gpu.py` to regenerate the checkpoint (it writes into `bert_sentiment/`), or
3. Track the weights with Git LFS:

   ```bash
   git lfs install
   git lfs track "bert_sentiment/*.safetensors"
   git add .gitattributes bert_sentiment/model.safetensors
   ```

The checkpoint's `config.json`, `tokenizer.json`, and `tokenizer_config.json` are kept in the repo so the architecture and tokenizer are visible.

## License

Released under the [MIT License](LICENSE).

## Notes

- `app.py` sets `NO_PROXY=localhost` so Gradio's startup health check isn't broken by a system/VPN proxy, and launches with `share=False` (the public tunnel binary is blocked on some networks).
