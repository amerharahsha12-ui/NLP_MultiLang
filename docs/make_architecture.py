import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

STEPS = [("Document image", "scan / photo\nAR · DE · EN", "#e8eef7"),
         ("OCR", "Tesseract 5 (LSTM)\n+ OpenCV preprocessing", "#d6e4f5"),
         ("Language ID", "script ratio +\nlangdetect", "#d6e4f5"),
         ("Extraction", "XLM-RoBERTa NER\n+ rule matchers", "#fde2c8"),
         ("Retrieval", "chunks → multilingual-e5\n→ FAISS", "#d9f0d9"),
         ("Answer", "Qwen2.5-7B-Instruct\n(4-bit) in user's language", "#ead9f2")]

LIGHT = {"bg": "white", "box": None, "edge": "#33415c", "title": "#1b2a41", "sub": "#33415c", "arrow": "#33415c"}
DARK = {"bg": "#1b1b1e", "box": "#26262b", "edge": "#f97316", "title": "#f4f4f5", "sub": "#a1a1aa", "arrow": "#f97316"}


def draw(theme, path):
    fig, ax = plt.subplots(figsize=(13, 2.6), facecolor=theme["bg"])
    ax.set_facecolor(theme["bg"])
    ax.set_xlim(0, 13); ax.set_ylim(0, 2.6); ax.axis("off")
    w, gap = 1.85, 0.27
    for i, (title, sub, col) in enumerate(STEPS):
        x = 0.15 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 0.45), w, 1.7, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=theme["box"] or col, ec=theme["edge"], lw=1.2))
        ax.text(x + w / 2, 1.72, title, ha="center", va="center", fontsize=11.5, weight="bold", color=theme["title"])
        ax.text(x + w / 2, 1.0, sub, ha="center", va="center", fontsize=8.6, color=theme["sub"])
        if i < len(STEPS) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, 1.3), xytext=(x + w + 0.02, 1.3),
                        arrowprops=dict(arrowstyle="-|>", color=theme["arrow"], lw=1.4))
    ax.text(6.5, 0.15, "Gradio app:  1 · Read (OCR)   2 · Extract   3 · Ask", ha="center", fontsize=10, color=theme["title"])
    plt.tight_layout()
    plt.savefig(path, dpi=200, facecolor=theme["bg"])
    plt.close(fig)


draw(LIGHT, "docs/figures/architecture.png")
draw(DARK, "docs/figures/architecture_dark.png")
