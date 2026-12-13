# Week 1 Assignment: MovieLens EDA, Vectorized Item-CF & Ranking Metrics

**Deliverables:**
* `week1_eda_and_cf.py` (clean, reproducible script)
* `week1_report.md` (concise answers to all analytical questions, plots/figures summary, and benchmark table)

> **Constraint:** Implement similarity computation and all ranking metrics strictly using **NumPy** and **Pandas**—do **not** use `sklearn.metrics.pairwise`, `sklearn.metrics.ndcg_score`, or external RecSys libraries (`surprise`, `recbole`).

---

## Part 1: MovieLens 100K EDA & Long-Tail Analysis

Write a helper that downloads/loads **MovieLens 100K** (`u.data` and `u.item` from GroupLens) and answers the following:
1. Convert ratings into **implicit positive interactions** by keeping only interactions with `rating >= 4` (filter out users with fewer than 5 positive interactions).
2. Compute and report:
   * Number of unique users $|\mathcal{U}|$, unique items $|\mathcal{I}|$, total positive interactions $|\mathcal{E}|$, and **matrix sparsity** ($1 - \frac{|\mathcal{E}|}{|\mathcal{U}| \cdot |\mathcal{I}|}$).
   * Mean, median, and 95th-percentile degree for both users and items.
   * **Gini Coefficient** of item interaction counts (to quantify popularity concentration).
3. Generate a 2-panel plot (`degree_distributions.png`):
   * Left: Log-log histogram/scatter of **item degree vs. rank** (showing power-law / long-tail behavior).
   * Right: Histogram of **user interaction counts**.

---

## Part 2: Leakage-Free Split & Scratch Ranking Evaluation Engine

1. **Per-User Train/Test Split:** For each user $u$, randomly hold out **20%** of their positive interactions (at least 1 item per user) into `test_set`, keeping 80% in `train_set` (seed `42`). Explain in `week1_report.md` why a naive global random split introduces cold-user/cold-item leakage or skewed evaluation compared to a per-user split.
2. **Vectorized Top-K Metrics:** Implement a function `evaluate_ranking(scores_matrix, train_mask, test_dict, k_list=[10, 20])`:
   * **Crucial:** Before taking `top-K`, mask out all training items (`scores[train_mask] = -np.inf`) so already-seen items are never recommended.
   * Use `np.argpartition` (not full `np.argsort`) for $O(|\mathcal{I}|)$ top-K extraction, then sort only the top $K$ items per user.
   * Compute user-averaged **Precision@K**, **Recall@K**, **HitRate@K**, and **NDCG@K** for $K \in \{10, 20\}$.
   * Handle users with `len(test_dict[u]) == 0` gracefully without dividing by zero.

---

## Part 3: Vectorized Item-KNN Collaborative Filtering & Shrinkage Ablation

1. Construct the binary training interaction matrix $R_{\mathrm{train}} \in \{0, 1\}^{|U| \times |I|}$.

2. Implement **Item-Item Cosine Similarity with Shrinkage** in pure NumPy:

$$\mathrm{sim}_{\mathrm{shrunk}}(i, j) = \frac{n_{ij}}{n_{ij} + \beta} \cdot \frac{\mathbf{r}_{:, i}^\top \mathbf{r}_{:, j}}{\|\mathbf{r}_{:, i}\|_2 \, \|\mathbf{r}_{:, j}\|_2 + \epsilon}$$

*(Hint: Notice $n_{ij} = (R_{\mathrm{train}}^\top R_{\mathrm{train}})_{ij}$ can be computed in a single matrix multiplication.)* Zero out the diagonal ($\mathrm{sim}(i, i) = 0$).

3. Keep only the **top-$K_{\mathrm{nbr}}$** neighbors per item (try $K_{\mathrm{nbr}} = 50$) and compute score matrix $\hat{Y} = R_{\mathrm{train}} S_{\mathrm{topK}}$.

4. **Benchmark & Ablation**: Evaluate and report the following table in `week1_report.md`:



| Model | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | HitRate@20 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Popularity Baseline** | | | | | |
| **Item-KNN ($\beta = 0$, Raw Cosine)** | | | | | |
| **Item-KNN ($\beta = 10$, Shrunk)** | | | | | |
| **Item-KNN ($\beta = 25$, Shrunk)** | | | | | |

---

## Part 4: Conceptual Questions (`week1_report.md`)

1. **Shrinkage Intuition:** Did shrinkage ($\beta > 0$) improve `NDCG@10` / `Recall@10` over raw cosine ($\beta = 0$)? Why does raw cosine fail on rare items?
2. **Popularity Bias:** Why can a simple Popularity Baseline achieve surprisingly decent `Recall@20` on MovieLens while failing user personalization? Propose one metric beyond accuracy/NDCG (e.g., Catalog Coverage or Novelty) to detect popularity bias.
3. **Why Graphs?** Explain one fundamental limitation of 1-hop Item-KNN that multi-hop Graph Neural Networks (like LightGCN) solve.
