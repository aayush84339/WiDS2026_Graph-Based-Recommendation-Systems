# Week 2: PyTorch Foundations, Matrix Factorization & Bayesian Personalized Ranking (BPR)

This week bridges classical linear algebra with deep learning in **PyTorch**. You will learn why rating-regression losses fail for implicit recommendation and implement **Matrix Factorization (MF)** trained with **Bayesian Personalized Ranking (BPR)** and negative sampling.

---

## Learning Objectives

1. Understand **PyTorch** tensors, automatic differentiation (`autograd`), `nn.Embedding`, and `Adam` / L2 regularization.
2. Formulate **Matrix Factorization (MF)** as low-rank latent factor decomposition.
3. Derive and implement **Bayesian Personalized Ranking (BPR)** loss for implicit pairwise preference optimization.
4. Compare **Uniform** vs. **Popularity-Weighted / Semi-Hard Negative Sampling**.

---


## Learning Resources

* [3Blue1Brown: Neural Networks (Videos 1–4)](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) — Visual intuition for forward passes, gradient descent, and backpropagation.
* [Aladdin Persson: PyTorch Tensor Tutorial](https://www.youtube.com/watch?v=x9JiIFvlUwk) — Practical guide to tensor creation, indexing, broadcasting, and reshaping.
* [PyTorch Official Documentation](https://pytorch.org/docs/stable/index.html) — For reference
* [Matrix Factorization Techniques for Recommender Systems (Koren et al., 2009)](https://datajobs.com/data-science-repo/Recommender-Systems-[Netflix].pdf) — Classic paper introducing latent factors, biases, and regularization.
* [Google RecSys Crash Course: Matrix Factorization](https://developers.google.com/machine-learning/recommendation/collaborative/matrix)
* [BPR: Bayesian Personalized Ranking from Implicit Feedback (Rendle et al., UAI 2009)](https://arxiv.org/abs/1205.2618) — **Core paper:** Focus on Sections 2, 3, and 4.1.
* [Dive into Deep Learning: Matrix Factorization & Personalized Ranking](https://d2l.ai/chapter_recommender-systems/index.html) — Focus on sections 30.3 and 30.5

---

**Next:** Complete the [Week 2 Assignment](Assignment.md).
