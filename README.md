# OptiRAG-Rec Baseline on MovieLens 100K

An experimental recommendation baseline inspired by the ACL 2025 paper:

> **The Efficiency vs. Accuracy Trade-off: Optimizing RAG-Enhanced LLM Recommender Systems Using Multi-Head Early Exit**  
> Huixue Zhou, Tianlong Chen, et al.  
> [ACL Anthology](https://aclanthology.org/2025.acl-long.1283/) · DOI: [10.18653/v1/2025.acl-long.1283](https://doi.org/10.18653/v1/2025.acl-long.1283)

## Important Scope Note

This repository contains an **experimental baseline inspired by the paper**, evaluated on MovieLens 100K. It is **not a faithful or complete reproduction** of the paper’s full OptiRAG-Rec architecture. In particular, the empirical results below should not be interpreted as results reported by the original authors.

## Overview

The referenced paper investigates efficiency vs. accuracy trade-offs for RAG-enhanced LLM recommendation through two main ideas:
1. GCN-based user candidate retrieval.
2. Multi-head early exit mechanisms to reduce inference overhead while preserving ranking precision.

This repository implements a lightweight experimental benchmark on MovieLens 100K to demonstrate training dynamics and top-N ranking evaluation.

## Project Structure

optiragrec_project/
├── src/
│   ├── optirag.py
│   └── train_eval.py
├── requirements.txt
└── .gitignore

## Requirements & Installation

- Python 3.9+
- PyTorch
- NumPy
- pandas
- requests
- tqdm

Install dependencies via:

pip install -r requirements.txt

## Execution

Run the end-to-end training and evaluation script:

python src/train_eval.py

The script automatically downloads and prepares the MovieLens 100K dataset (943 users, 1,682 items, 100,000 interactions), trains the multi-head baseline across 5 epochs, and evaluates on Leave-One-Out test samples with 99 sampled negative items per user.

## Recorded Run

Local execution metrics recorded on MovieLens 100K:

| Epoch | Loss | Hit@10 | NDCG@10 | Status |
|:-----:|-----:|-------:|--------:|:------:|
| 01 | 0.4657 | 0.1835 | 0.0949 | Trained |
| **02** | **0.3979** | **0.1930** | **0.1002** | **Best Checkpoint** |
| 03 | 0.3766 | 0.1771 | 0.0935 | Trained |
| 04 | 0.3652 | 0.1729 | 0.0838 | Trained |
| 05 | 0.3584 | 0.1686 | 0.0815 | Trained |

The model converged with peak ranking performance at Epoch 2 (Hit@10: 0.1930, NDCG@10: 0.1002), and checkpoint weights were saved to `checkpoints/optirag_weights.pt`.

## Citation

If referencing the conceptual paper behind this experiment:

@inproceedings{zhou-etal-2025-efficiency,
  title     = {The Efficiency vs. Accuracy Trade-off: Optimizing {RAG}-Enhanced {LLM} Recommender Systems Using Multi-Head Early Exit},
  author    = {Zhou, Huixue and Chen, Tianlong and others},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics},
  year      = {2025},
  pages     = {26443--26458},
  doi       = {10.18653/v1/2025.acl-long.1283},
  url       = {https://aclanthology.org/2025.acl-long.1283/}
}

## Disclaimer

This repository is an independent academic exploration and educational baseline. It is not affiliated with the paper's authors and does not claim to fully replicate the reported experimental setup or original code.
---

## Author
- Reyhaneh Osouli — Ph.D. Student in Software Engineering
- GitHub: https://github.com/osouli-reyhaneh
