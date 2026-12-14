"""arXiv NLP topic explorer: gte-small embeddings -> UMAP -> HDBSCAN -> BERTopic -> Gradio.

Usage:
    python main.py               # load the saved model if it exists, otherwise train it, then launch the app
    python main.py --train       # retrain (overwrites the saved model), then launch the app
    python main.py --train-only  # retrain and save, without launching the app
"""
import argparse
import json
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from bertopic import BERTopic
from datasets import load_dataset
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from umap import UMAP

EMBEDDING_MODEL = "thenlper/gte-small"
DATASET = "maartengr/arxiv_nlp"
MODEL_DIR = Path("topic_model")
TITLES_FILE = MODEL_DIR / "topic_titles.json"
TITLES_PER_TOPIC = 3
MIN_CLUSTER_SIZE = 50
SEED = 42


# ---------------------------------------------------------------------------
# Training / loading
# ---------------------------------------------------------------------------
def build_topic_titles(topic_model: BERTopic, embeddings: np.ndarray, titles: list) -> dict:
    """For each topic, the titles of the articles closest to the topic centroid (most representative first)."""
    topics = np.array(topic_model.topics_)
    unit = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    result = {}
    for topic_id in sorted(set(topics.tolist())):
        if topic_id == -1:
            continue
        idx = np.where(topics == topic_id)[0]
        centroid = unit[idx].mean(axis=0)
        closest = idx[np.argsort(unit[idx] @ centroid)[::-1][:TITLES_PER_TOPIC]]
        # arXiv titles contain hard line breaks; collapse them to single spaces.
        result[str(topic_id)] = [" ".join(titles[i].split()) for i in closest]
    return result


def train(embedder: SentenceTransformer) -> BERTopic:
    """Embed -> reduce -> cluster -> extract topic keywords, then save the model and article titles."""
    data = load_dataset(DATASET)["train"]
    abstracts, titles = data["Abstracts"], data["Titles"]

    print(f"Embedding {len(abstracts)} abstracts with {EMBEDDING_MODEL} ...")
    embeddings = embedder.encode(abstracts, show_progress_bar=True)

    umap_model = UMAP(n_components=5, min_dist=0.0, metric="cosine", random_state=SEED)
    hdbscan_model = HDBSCAN(
        min_cluster_size=MIN_CLUSTER_SIZE, metric="euclidean", cluster_selection_method="eom"
    )

    topic_model = BERTopic(
        embedding_model=embedder,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        verbose=True,
    ).fit(abstracts, embeddings)

    # safetensors: small, portable, no pickled UMAP/HDBSCAN objects. It keeps the topic
    # embeddings and c-TF-IDF, which is all the app needs (see lookup() below).
    topic_model.save(
        str(MODEL_DIR),
        serialization="safetensors",
        save_ctfidf=True,
        save_embedding_model=EMBEDDING_MODEL,
    )

    # The saved BERTopic model has no article titles, so store them next to it.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    topic_titles = build_topic_titles(topic_model, embeddings, titles)
    TITLES_FILE.write_text(json.dumps(topic_titles, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"Saved model and article titles to {MODEL_DIR}/")
    return topic_model


def get_topic_model(embedder: SentenceTransformer, force_train: bool = False) -> BERTopic:
    if MODEL_DIR.exists() and not force_train:
        print(f"Loading saved model from {MODEL_DIR}/ ...")
        return BERTopic.load(str(MODEL_DIR), embedding_model=embedder)
    print("No saved model found (or --train given): training a new one ...")
    return train(embedder)


def load_topic_titles() -> dict:
    if TITLES_FILE.exists():
        return json.loads(TITLES_FILE.read_text(encoding="utf-8"))
    print(f"Warning: {TITLES_FILE} not found. Run `python main.py --train-only` to generate it.")
    return {}


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def build_app(topic_model: BERTopic, topic_titles: dict) -> gr.Blocks:
    def keywords(topic_id: int, n: int = 8) -> str:
        return ", ".join(word for word, _ in topic_model.get_topic(topic_id)[:n])

    def topic_rows(topic_id: int, similarity=None) -> list:
        """One row per article. Topic info is shown on the first row only, to keep the table readable."""
        articles = topic_titles.get(str(topic_id)) or ["(titles missing: retrain with --train-only)"]
        return [
            {
                "Topic": topic_id if i == 0 else "",
                "Similarity": similarity if (i == 0 and similarity is not None) else "",
                "Keywords": keywords(topic_id) if i == 0 else "",
                "Article": title,
            }
            for i, title in enumerate(articles)
        ]

    def lookup(text: str, top_n: int) -> pd.DataFrame:
        """Return the topics whose centroid is closest to `text` (cosine similarity), with example articles.

        New text is assigned by similarity to topic centroids rather than by HDBSCAN, so it
        is never labelled an outlier. Treat the score as a relative ranking, not a probability.
        """
        columns = ["Topic", "Similarity", "Keywords", "Article"]
        if not text or not text.strip():
            return pd.DataFrame(columns=columns)

        # Ask for one extra so we can drop the generic outlier topic (-1) if it shows up.
        ids, scores = topic_model.find_topics(text, top_n=int(top_n) + 1)
        matches = [(t, round(float(s), 3)) for t, s in zip(ids, scores) if t != -1][: int(top_n)]

        rows = [row for topic_id, score in matches for row in topic_rows(topic_id, score)]
        return pd.DataFrame(rows, columns=columns)

    def classify(text: str) -> pd.DataFrame:
        return lookup(text, 3)

    def search(query: str, top_n: int) -> pd.DataFrame:
        return lookup(query, top_n)

    def topics_table() -> pd.DataFrame:
        by_size = sorted(
            (t for t in topic_model.topic_sizes_ if t != -1),
            key=lambda t: topic_model.topic_sizes_[t],
            reverse=True,
        )
        rows = [row for topic_id in by_size for row in topic_rows(topic_id)]
        return pd.DataFrame(rows, columns=["Topic", "Keywords", "Article"])

    with gr.Blocks(title="arXiv NLP topic explorer") as demo:
        gr.Markdown(
            "# arXiv NLP topic explorer\n"
            f"Topics discovered in ~45k arXiv NLP abstracts using `{EMBEDDING_MODEL}`, "
            "UMAP, HDBSCAN and BERTopic. Articles shown are the ones closest to each topic's centre."
        )

        with gr.Tab("Classify a text"):
            text_in = gr.Textbox(lines=8, label="Paste an abstract or paragraph")
            classify_btn = gr.Button("Find closest topics", variant="primary")
            classify_out = gr.Dataframe(label="Closest topics", wrap=True)
            classify_btn.click(classify, inputs=text_in, outputs=classify_out)

        with gr.Tab("Search topics"):
            query_in = gr.Textbox(label="Search query", placeholder="e.g. hate speech detection")
            top_n_in = gr.Slider(1, 10, value=5, step=1, label="Number of topics")
            search_btn = gr.Button("Search", variant="primary")
            search_out = gr.Dataframe(label="Matching topics", wrap=True)
            search_btn.click(search, inputs=[query_in, top_n_in], outputs=search_out)
            query_in.submit(search, inputs=[query_in, top_n_in], outputs=search_out)
            gr.Examples(
                examples=[["speech recognition"], ["hate speech detection"], ["prompt engineering"]],
                inputs=query_in,
            )

        with gr.Tab("Browse topics"):
            gr.Dataframe(value=topics_table(), label="All topics (largest first)", wrap=True)

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--train", action="store_true", help="retrain even if a saved model exists")
    parser.add_argument("--train-only", action="store_true", help="train and save, then exit")
    args = parser.parse_args()

    embedder = SentenceTransformer(EMBEDDING_MODEL)
    topic_model = get_topic_model(embedder, force_train=args.train or args.train_only)

    if args.train_only:
        return
    build_app(topic_model, load_topic_titles()).launch()


if __name__ == "__main__":
    main()