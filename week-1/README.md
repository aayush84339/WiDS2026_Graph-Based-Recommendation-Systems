# Week 1: Data Foundations, Collaborative Filtering & RecSys Evaluation

## Overview

This week establishes the numerical Python foundations and core recommendation system concepts that will be used throughout the project.

You will learn to work with real-world recommendation datasets, understand how users and items interact, and explore traditional recommendation algorithms. You will also learn how to evaluate recommendation systems using Top-K ranking metrics.

By the end of this week, you should be able to perform Exploratory Data Analysis (EDA) on the MovieLens 100K dataset, understand Collaborative Filtering, implement Item-Based Collaborative Filtering (Item-KNN) with similarity shrinkage, and evaluate recommendations using appropriate ranking metrics.

---

## Learning Resources

* [NumPy - Keith Galli](https://www.youtube.com/watch?v=QUT1VHiLmmI) - Focus on arrays, indexing, slicing, broadcasting, vectorization, matrix multiplication, aggregation and top-K operations (argpartition).
* [Pandas - Official Tutorial](https://pandas.pydata.org/docs/user_guide/10min.html) - Focus on DataFrames, reading CSV/TSV files, filtering, handling missing values, groupby(), aggregation, sorting and merging.
* [Recommendation Systems - Sacharidis](https://dsachar.net/course/recsys/) - Focus on explicit vs. implicit feedback, user-item interaction matrices, User-Based and Item-Based Collaborative Filtering, cosine similarity and cold-start problems.
* [Sparse Matrices - SciPy](https://docs.scipy.org/doc/scipy/tutorial/sparse.html) - Understand sparsity, dense vs. sparse matrices, CSR/CSC formats, sparse matrix operations and multiplication.
* [Google Recommendation Systems](https://developers.google.com/machine-learning/recommendation) - Focus on recommendation system architecture, candidate generation, scoring, collaborative filtering, matrix factorization basics and evaluation considerations.
* [Recommendation Evaluation - James Briggs](https://www.youtube.com/watch?v=BD9TkvEsKwM) - Focus on Precision@K, Recall@K, MAP, NDCG@K, ranking quality and the importance of recommendation order. Additionally, understand HitRate@K.
* [Gini Coefficient - Khan Academy](https://www.khanacademy.org/economics-finance-domain/ap-microeconomics/ap-consumer-producer-surplus/inequality/v/gini-coefficient-and-lorenz-curve) - Understand the Gini coefficient, Lorenz Curve, cumulative distributions and how to interpret inequality/popularity concentration.

### Additional References (when implementing)

* [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) - dataset and its documentation
* [Matplotlib - quick start](https://matplotlib.org/stable/users/explain/quick_start.html) - for plotting during EDA
* [LensKit item-item CF](https://java.lenskit.org/documentation/algorithms/item-item/) - for similarity shrinkage and Item-KNN implementation details
---

**Next:** Complete the [Week 1 Assignment](Assignment.md).
