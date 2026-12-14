# Natural Language Processing

Four experiments from Columbia's COMS 4705 Natural Language Processing course. The notebook experiments build on course scaffolding.

| Experiment | Approach | Files |
| --- | --- | --- |
| Essay scoring | Uses interpolated trigram language models and perplexity to classify essays. | [Python script](trigram-essay-scoring/trigram_model.py) |
| Dependency parsing | Extracts transition features and trains a PyTorch classifier for dependency parsing. | [Scripts, vocabulary, and checkpoint](dependency-parsing/) |
| Image captioning | Conditions an LSTM on ResNet-18 image features and compares greedy and beam-search decoding on Flickr8k. | [Notebook](image-captioning/image-captioning.ipynb) |
| Semantic role labeling | Fine-tunes BERT to predict BIO tags and evaluates token accuracy and span-level precision, recall, and F1. | [Notebook](semantic-role-labeling/semantic-role-labeling.ipynb) |

Run each experiment from its own folder. Essay scoring accepts plain-text corpora. The parser scripts use NumPy, PyTorch, and CoNLL-formatted input. The captioning notebook expects the Flickr8k course layout under `hw3data/`. The BERT notebook expects `role_list.txt` and the course's preprocessed `propbank_train.tsv`, `propbank_dev.tsv`, and `propbank_test.tsv` files from an authorized OntoNotes copy. Use a GPU for the notebook training runs.
