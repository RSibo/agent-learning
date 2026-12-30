---
title: "2023 RAG Chunk Size Tips: Why 4k Context Caps Everything and Raw Cosine Mixing Works"
source_genre: engineering_blog
published: 2023-05-11
url: "https://eng-notes.example.org/chunk-size-2023"
authority: 0.45
tags: [rag, legacy, chunking, deprecated]
---

# 2023 RAG Chunk Size Tips: Why 4k Context Caps Everything and Raw Cosine Mixing Works

## Outdated 2023 Heuristics
In early 2023, most production LLMs had 4k context windows, so we recommended retrieving only 3 small chunks and blending raw cosine similarity scores directly between OpenAI ada-002 and local TF-IDF fallback vectors without normalization. We also advised never pruning or consolidating old documents because vector storage was cheap.
