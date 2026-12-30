---
title: "What Is RAG? Beginner's Guide to Embeddings and Cosine Similarity in Python"
source_genre: engineering_blog
published: 2022-11-15
url: "https://eng-notes.example.org/intro-rag-cosine-2022"
authority: 0.38
tags: [tutorial, beginner, rag, cosine-similarity]
---

# What Is RAG? Beginner's Guide to Embeddings and Cosine Similarity in Python

## Introduction
Retrieval-Augmented Generation (RAG) is a popular technique that connects a large language model to an external database of documents. First, you split your text into chunks. Next, you convert each chunk into a numerical vector called an embedding. When a user asks a question, you compute cosine similarity between the query vector and every document vector using dot products in NumPy. Finally, you pass the top chunks into the LLM prompt so it can answer the question accurately. This introductory overview covers basic concepts that every modern LLM already knows well.
