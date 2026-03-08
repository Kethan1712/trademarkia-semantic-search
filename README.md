# Trademarkia AI/ML Semantic Search System

This project implements a lightweight semantic search system using the **20 Newsgroups dataset (~20k documents)**.

The system demonstrates how embeddings, fuzzy clustering, and semantic caching can be combined to build an efficient search pipeline.

---

## System Architecture

Pipeline:

Dataset → Embeddings → Vector Database → Fuzzy Clustering → Semantic Cache → FastAPI API

---

## Components

### Embeddings

Documents are converted into semantic vectors using:

sentence-transformers/all-MiniLM-L6-v2

This model was chosen because it is lightweight, fast, and produces strong semantic representations.

---

### Vector Database

Embeddings are stored using **FAISS**, which enables efficient similarity search across thousands of documents.

---

### Fuzzy Clustering

The corpus is clustered using **Gaussian Mixture Models (GMM)**.

Unlike traditional clustering, GMM provides **probabilistic cluster membership**, allowing documents to belong to multiple topics.

---

### Semantic Cache

The cache stores query embeddings and avoids recomputation when a semantically similar query is detected.

Similarity is calculated using **cosine similarity**, with a configurable threshold.

---

### FastAPI Service

The system exposes the following endpoints:

POST `/query` – submit a search query
GET `/cache/stats` – retrieve cache statistics
DELETE `/cache` – clear the cache

---

## Running the Project

Create virtual environment

python -m venv venv

Activate environment

venv\Scripts\activate

Install dependencies

pip install -r requirements.txt

Run API

uvicorn app.main:app --reload

Open API documentation

http://127.0.0.1:8000/docs

---

## Optional Docker Support

A Dockerfile is included to containerize the application.

Build container

docker build -t semantic-search .

Run container

docker run -p 8000:8000 semantic-search
