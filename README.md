
# arXiv NLP Topic Explorer

A topic-modelling app for arXiv NLP papers. It embeds paper abstracts, clusters them into topics, and gives you a Gradio web interface to classify your own text, search topics by keyword, and browse every topic with example articles.

The pipeline is: gte-small embeddings → UMAP → HDBSCAN → BERTopic → Gradio.

# Features
- Classify a text: paste an abstract or paragraph and see the closest topics, with a similarity score, topic keywords and representative article titles.
- Search topics: type a query such as "hate speech detection" and get the best-matching topics (1 to 10, set with a slider).
- Browse topics: a table of all discovered topics, largest first, with keywords and example articles.
- Representative articles: for each topic, the titles of the articles closest to the topic centroid are shown, most representative first.
- Save and reload: the trained model is saved to disk and reused on later runs, so you only train once.
