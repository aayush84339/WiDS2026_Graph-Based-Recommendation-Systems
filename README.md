# Graph-Based Recommendation Systems (WiDS)

A 6-week mentored project taking you from classical Collaborative Filtering and Matrix Factorization to modern Graph Neural Network (GNN) recommenders—**LightGCN** and **Inductive GraphSAGE**—evaluated rigorously with ranking metrics (`Recall@K`, `NDCG@K`) and deployed via a lightweight FastAPI inference service.

---

## Project Description

Modern recommendation engines power platforms like Netflix, Spotify, and Pinterest by modeling user-item interactions as a **bipartite graph**. Traditional collaborative filtering struggles with high-order connectivity and cold-start items, while generic deep neural networks ignore explicit graph structure.

In this 6-week project, you will:
1. Build classical baselines (**Item-KNN Collaborative Filtering**) and a **leakage-free Top-K ranking evaluation suite** (`Recall@K`, `Precision@K`, `HitRate@K`, `NDCG@K`) on **MovieLens 100K**.
2. Transition from explicit rating prediction to implicit pairwise ranking via **Matrix Factorization with Bayesian Personalized Ranking (BPR)** and negative sampling in PyTorch.
3. Master **Graph Theory** and **Spectral/Spatial Graph Neural Networks** (Message Passing, Kipf–Welling GCN, self-loops, over-smoothing, over-squashing, and PyTorch Geometric).
4. Implement **LightGCN** from scratch—understanding why stripping feature transformations and nonlinearities dramatically improves collaborative filtering.
5. Build a **Feature-Aware Inductive Bipartite GraphSAGE** model to solve **cold-start item recommendation**, benchmark all models under warm and cold-start splits, and serve real-time Top-K recommendations via **FastAPI**.

---

## 6-Week Curriculum Plan

| Week | Module | Key Topics & Concepts | Assignment Deliverable |
| :--- | :--- | :--- | :--- |
| **[Week 1](week-1/README.md)** | **RecSys Foundations & Ranking Metrics** | NumPy/Pandas vectorization, MovieLens 100K EDA (sparsity, long-tail degree distribution), Explicit vs. Implicit feedback, User/Item-Based Collaborative Filtering, Leakage-free splits, `Recall@K`, `Precision@K`, `HitRate@K`, `NDCG@K` | Vectorized Item-KNN CF (with shrinkage) & scratch Top-K ranking evaluator benchmarking Popularity vs. Item-CF |
| **[Week 2](week-2/README.md)** | **PyTorch, Matrix Factorization & BPR** | PyTorch tensors & autograd, `nn.Embedding`, Latent Factor Models (MF), Pointwise MSE/BCE vs. Pairwise **Bayesian Personalized Ranking (BPR)**, Uniform vs. Hard Negative Sampling | BPR MAP gradient derivation, PyTorch MF-BCE vs. MF-BPR from scratch, negative sampling ablation |
| **[Week 3]** | **Graph Theory & Bipartite Spectral Basics** | Adjacency matrices, Edge lists (COO), Degree matrices, Bipartite user-item block graphs, Graph statistics, Random walks (`node2vec`), Graph Laplacian & symmetric normalization $\hat{A}$ | Bipartite spectral bounds proof, 2-hop CF equivalence via $RR^T$, sparse `BipartiteGraph` class in PyTorch |
| **[Week 4]** | **Message Passing, GCNs & PyTorch Geometric** | Spatial message passing, Kipf & Welling GCN derivation, Self-loops & eigenvalue bounds, $(AX)W$ vs. $A(XW)$ complexity, **Over-smoothing** & **Over-squashing**, PyG (`Data`, `GCNConv`) | Sparse `GCNLayer` from scratch verified against analytical/PyG values, self-loop spectral proof, depth vs. Dirichlet energy over-smoothing study |
| **[Week 5]** | **LightGCN for Graph Collaborative Filtering** | Why standard GCN/NGCF overcomplicates ID-based CF, **LightGCN** linear propagation, Layer combination $\sum \alpha_k e^{(k)}$, BPR training with $E^{(0)}$-only $L_2$ regularization | Theoretical analysis of layer combination, scratch sparse LightGCN + BPR, depth ($K=1\dots4$) & layer-weight ablation vs. MF-BPR |
| **[Week 6]** | **Inductive GraphSAGE, Cold-Start & Capstone** | Transductive vs. Inductive GNNs, **GraphSAGE** neighbor sampling & aggregators, **PinSAGE** importance pooling, Side-feature fusion for **Cold-Start**, FastAPI top-K serving | Feature-aware Bipartite GraphSAGE (BPR), Warm vs. Cold-Start benchmark (MF-BPR vs. LightGCN vs. GraphSAGE), FastAPI inference endpoint |
