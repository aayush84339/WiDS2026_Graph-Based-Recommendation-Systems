# Week 2: PyTorch Foundations, Matrix Factorization & Bayesian Personalized Ranking (BPR)

This week bridges classical linear algebra with deep learning in **PyTorch**. You will learn why rating-regression losses fail for implicit recommendation and implement **Matrix Factorization (MF)** trained with **Bayesian Personalized Ranking (BPR)** and negative sampling.

---

## Learning Objectives

1. Understand **PyTorch** tensors, automatic differentiation (`autograd`), `nn.Embedding`, and `Adam` / L2 regularization.
2. Formulate **Matrix Factorization (MF)** as low-rank latent factor decomposition.
3. Derive and implement **Bayesian Personalized Ranking (BPR)** loss for implicit pairwise preference optimization.
4. Compare **Uniform** vs. **Popularity-Weighted / Semi-Hard Negative Sampling**.

---

## Core Concepts

### 1. Matrix Factorization (Latent Factor Model)
Instead of memorizing an explicit item-item similarity matrix, MF embeds every user $u$ and item $i$ into a shared $d$-dimensional latent space ($\mathbf{p}_u, \mathbf{q}_i \in \mathbb{R}^d$):
$$\hat{y}_{ui} = \mathbf{p}_u^\top \mathbf{q}_i \quad (\text{optionally } + b_u + b_i + \mu)$$
When trained with explicit MSE on observed ratings, MF learns to predict star ratings—but it ignores which items the user *chose* to interact with out of all available items.

### 2. Why Pairwise Ranking? Bayesian Personalized Ranking (BPR)
In implicit feedback, an observed interaction $(u, i)$ means $u$ preferred $i$ over unobserved items $j \notin \mathcal{I}_u^+$ (denoted $i >_u j$). Treating all unobserved $(u, j)$ as strict negative labels ($y_{uj} = 0$) in pointwise BCE/MSE penalizes items the user would actually love once discovered.

**BPR** instead maximizes the posterior probability of the pairwise ordering $i >_u j$ for triplets $(u, i, j) \in \mathcal{D}_S$:
$$p(i >_u j \mid \Theta) = \sigma(\hat{y}_{ui} - \hat{y}_{uj}) = \frac{1}{1 + e^{-(\hat{y}_{ui} - \hat{y}_{uj})}}$$
Assuming independent user-pair preferences and a zero-mean Gaussian prior $\Theta \sim \mathcal{N}(0, \lambda_\Theta^{-1} I)$, minimizing $-\ln p(\Theta \mid >_u)$ yields the **BPR-Opt Loss**:
$$\mathcal{L}_{\text{BPR}} = -\sum_{(u, i, j) \in \mathcal{D}_S} \ln \sigma(\hat{y}_{ui} - \hat{y}_{uj}) + \lambda \|\Theta\|_2^2$$
Notice that BPR does not force $\hat{y}_{ui} \to 1$ or $\hat{y}_{uj} \to 0$; it only pushes the **margin** $\hat{y}_{ui} - \hat{y}_{uj}$ higher, aligning directly with ranking metrics like **AUC** and **NDCG@K**.

### 3. Negative Sampling Strategies
Computing the sum over all unobserved items $j$ is $O(|\mathcal{U}||\mathcal{I}|)$. Instead, for each positive $(u, i)$, we sample $M$ negative items $j \notin \mathcal{I}_u^+$:
* **Uniform Sampling:** Fast and unbiased, though most random negatives are trivially easy once training progresses.
* **Popularity-Biased / Hard Negative Sampling:** Sampling popular un-interacted items more frequently ($p(j) \propto d_j^\alpha$, e.g., $\alpha = 0.75$) or selecting the highest-scoring negative among $C$ random candidates forces sharper decision boundaries.

---

## Curated Resources

### PyTorch & Deep Learning Essentials
* [3Blue1Brown: Neural Networks (Videos 1–4)](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) — Visual intuition for forward passes, gradient descent, and backpropagation.
* [Aladdin Persson: PyTorch Tensor Tutorial](https://www.youtube.com/watch?v=x9JiIFvlUwk) — Practical guide to tensor creation, indexing, broadcasting, and reshaping.
* [PyTorch Official Documentation (`torch.nn.Embedding` & Autograd)](https://pytorch.org/docs/stable/index.html) — Authoritative reference for `Embedding`, `BCEWithLogitsLoss`, and `Adam`.

### Matrix Factorization & BPR
* [Matrix Factorization Techniques for Recommender Systems (Koren et al., 2009)](https://datajobs.com/data-science-repo/Recommender-Systems-%5BKoren%5D.pdf) — Classic paper introducing latent factors, biases, and regularization.
* [Google ML Crash Course: Matrix Factorization](https://developers.google.com/machine-learning/recommendation/collaborative/matrix) — Clear explanation of embedding spaces and SGD vs. WALS.
* [BPR: Bayesian Personalized Ranking from Implicit Feedback (Rendle et al., UAI 2009)](https://arxiv.org/abs/1205.2618) — **Core paper:** Focus on Sections 2, 3, and 4.1.
* [Dive into Deep Learning: Matrix Factorization & Personalized Ranking](https://d2l.ai/chapter_recommender-systems/index.html) — Code-backed walkthrough of MF and BPR loss in deep learning frameworks.

---

**Next:** Complete the [Week 2 Assignment](Assignment.md).
