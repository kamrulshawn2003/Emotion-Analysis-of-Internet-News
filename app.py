"""Live demo: Chinese news 3-way sentiment (正面/中性/负面) with a GPU-fine-tuned Chinese BERT."""
import os
# Bypass the system/VPN proxy for localhost so Gradio's startup health-check doesn't get a 502
os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"
os.environ["no_proxy"] = "localhost,127.0.0.1,::1"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "bert_sentiment")
MAX_LEN = 256
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 0 = 正面 (favorable / official good news)
# 1 = 中性 (general / commentary / entertainment)
# 2 = 负面 (incident / exposure / complaint / scandal)
LABEL_NAMES = {0: "正面 Positive", 1: "中性 Neutral", 2: "负面 Negative"}

if not os.path.exists(os.path.join(MODEL_DIR, "model.safetensors")) and \
        not os.path.exists(os.path.join(MODEL_DIR, "pytorch_model.bin")):
    raise SystemExit(
        f"No model weights found in {MODEL_DIR}.\n"
        "The 409 MB checkpoint is not stored in this repository. "
        "Run `python train_bert_gpu.py` to regenerate it, or place "
        "model.safetensors in that folder (e.g. downloaded from the GitHub Release or Hugging Face)."
    )

print("Loading BERT model on", device, "...")
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()


def predict(text):
    if not text or not text.strip():
        return {LABEL_NAMES[i]: 0.0 for i in range(3)}
    enc = tok(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits
    probs = torch.softmax(logits, dim=1)[0]
    return {LABEL_NAMES[i]: float(probs[i]) for i in range(3)}


examples = [
    ["汉阴警方为十余名受害农民工追回被拖欠的工资款近25万元，切实保障劳动者合法权益。"],
    ["江歌事件教会孩子：善良的同时，更要懂得如何保护自己。这篇文章引发了网友广泛讨论。"],
    ["央视曝光！如东一医药企业将槽罐车改成垃圾车，夜间偷排高浓度废水，附近居民反映强烈。"],
]

description = (
    "基于 **中文BERT-wwm-ext (hfl/chinese-bert-wwm-ext)** 在RTX 4060 GPU上微调的三分类情感模型。"
    "粘贴一段中文新闻/评论，判断属于 **正面（利好/官方正面）、中性（一般/评论）、负面（曝光/事故/投诉）**。"
    "\n\n流程：BERT分词 → 12层Transformer → 分类头。验证集准确率约85.7%，macro-F1 ≈ 0.82。"
)

demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=6, label="输入中文新闻 / 评论",
                     placeholder="在这里粘贴一段中文新闻正文或评论……"),
    outputs=gr.Label(num_top_classes=3, label="情感预测结果"),
    title="中文新闻情感三分类 · BERT Demo",
    description=description,
    examples=examples,
    cache_examples=False,
)

if __name__ == "__main__":
    # share=False: the public tunnel binary is blocked on your network; localhost works fine.
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=True)
