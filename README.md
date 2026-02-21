# Word Embeddings with Word2Vec  
### Wikipedia Corpus Collection, Training, and Document Classification

**Author:** Ilyas Khan  
**Project Type:** End-to-End NLP Pipeline  
**Tech Stack:** Python, Wikipedia API, gensim, scikit-learn, NLTK, matplotlib, seaborn  

> This project demonstrates a complete Natural Language Processing (NLP) workflow—from real-world data collection to word embedding training and downstream document classification—using live data from Wikipedia.

---

## Project Overview

This repository contains an end-to-end NLP project that:

1. Collects a real-world text corpus using the Wikipedia REST API  
2. Trains Word2Vec models (CBOW and Skip-gram) using gensim  
3. Evaluates word embeddings via similarity search, analogies, and 2-D visualization  
4. Performs document classification using averaged word embeddings and Logistic Regression  

The project is fully reproducible and designed for academic use, experimentation, and portfolio demonstration.

---

## Dataset Summary

- **Source:** Wikipedia (live API calls at runtime)  
- **Categories:**
  - Education
  - Health
  - Sports
  - Technology
- **Articles:** ≥ 120 total (≥ 30 per category)  
- **Output File:** `wikipedia_corpus.csv` (generated automatically)

> Note: Results may vary slightly between runs due to real-time Wikipedia API responses.

---

## Project Structure



word2vec_project/
├── Word2Vec_Project.ipynb ← Main Jupyter notebook (all stages)
├── requirements.txt ← Python dependencies
├── README.md ← Project documentation
├── models/ ← Saved Word2Vec models (created at runtime)
│ ├── cbow_model.model
│ └── skipgram_model.model
└── outputs/ ← Generated plots and evaluation outputs
├── category_distribution.png
├── embedding_visualization.png
├── confusion_matrix.png
├── per_class_metrics.png
└── similarity_results.csv


---

## Installation & Setup

### 1 — Clone the Repository

```bash
git clone https://github.com/ilyaskhan12Q/word2vec-project.git
cd word2vec-project

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook Word2Vec_Project.ipynb

| Section | Description                                              |
| ------- | -------------------------------------------------------- |
| Part A  | Fetches Wikipedia articles and builds the corpus         |
| Part B  | Text preprocessing and cleaning                          |
| Part C  | Trains CBOW and Skip-gram Word2Vec models                |
| Part D  | Similarity queries, analogies, PCA & t-SNE visualization |
| Part E  | Document classification using Logistic Regression        |

Raw Wikipedia Text
  → Lowercasing
  → Remove punctuation & digits
  → Normalize whitespace
  → Tokenization (NLTK)
  → Stopword removal
  → Token length filtering (len ≥ 2)

  | Parameter      | Value  |
| -------------- | ------ |
| Vector size    | 100    |
| Context window | 5      |
| Min word count | 2      |
| Epochs         | 20     |
| Workers        | 4      |
| CBOW           | sg = 0 |
| Skip-gram      | sg = 1 |

License

MIT License

This project is free to use, modify, and distribute for academic, research, and educational purposes.