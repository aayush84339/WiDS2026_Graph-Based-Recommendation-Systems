# Week 2 Assignment: Matrix Factorization, BPR Derivation & Negative Sampling

**Deliverables:**
* `week2_mf_bpr.py` (PyTorch implementation + training & evaluation script)
* `week2_report.md` (mathematical derivations, training curves discussion, and ablation table)

> **Setup:** Reuse the exact same MovieLens 100K implicit dataset (`rating >= 4`, users with $\ge 5$ positives) and 80/20 per-user split (`seed=42`) from Week 1 so every metric is directly comparable!

---

## Part 1: Theoretical Derivation (`week2_report.md`)

1. **MAP Derivation of BPR-Opt:** Starting from Bayes' rule $p(\Theta \mid >_u) \propto p(>_u \mid \Theta)\, p(\Theta)$, derive the BPR objective:
   $$\mathcal{L}_{\text{BPR}} = -\sum_{(u,i,j)\in\mathcal{D}_S} \ln \sigma(\hat{y}_{ui} - \hat{y}_{uj}) + \lambda \|\Theta\|_2^2$$
2. **Exact Gradients:** For dot-product Matrix Factorization $\hat{y}_{ui} = \mathbf{p}_u^\top \mathbf{q}_i$, derive the partial derivatives of $\ell_{\text{BPR}}(u, i, j) = -\ln\sigma(\hat{y}_{ui} - \hat{y}_{uj})$ with respect to $\mathbf{p}_u$, $\mathbf{q}_i$, and $\mathbf{q}_j$. Show how the factor $\sigma(\hat{y}_{uj} - \hat{y}_{ui}) = 1 - \sigma(\hat{y}_{ui} - \hat{y}_{uj})$ acts as an adaptive gradient weight for hard vs. easy triplets.
3. **Why Not Pointwise MSE/BCE?** Explain why training MF with MSE toward $y \in \{0, 1\}$ (or BCE with unweighted random negatives) optimizes calibration over ranking and penalizes true un-interacted positives differently from BPR.

---

## Part 2: PyTorch Matrix Factorization — Pointwise BCE vs. Pairwise BPR

Implement a `MatrixFactorization(nn.Module)` class in PyTorch (`embedding_dim=64`) with `nn.Embedding(num_users, d)` and `nn.Embedding(num_items, d)` (initialized with `nn.init.normal_(std=0.01)` or Xavier).

Train and evaluate **two models** for 40 epochs (`Adam`, tune `lr` and `weight_decay` / explicit $L_2$ penalty):
1. **MF-BCE:** Pointwise `BCEWithLogitsLoss` using 1 (or 4) uniform negative samples per positive pair per epoch.
2. **MF-BPR:** Custom vectorized `bpr_loss(pos_scores, neg_scores)` using `F.softplus(neg_scores - pos_scores).mean()` + explicit $L_2$ regularization on the batch embeddings (`reg * (u_emb.norm(2).pow(2) + pos_emb.norm(2).pow(2) + neg_emb.norm(2).pow(2)) / batch_size`).
   * *Note:* Why use `F.softplus(neg - pos)` instead of `-torch.log(torch.sigmoid(pos - neg))`? Briefly explain the numerical stability benefit!

---

## Part 3: Negative Sampling Ablation

Implement **Semi-Hard Negative Sampling** for MF-BPR:
* For each positive $(u, i)$, sample $C = 10$ candidate negatives $j_1, \dots, j_C \notin \mathcal{I}_u^+$ uniformly, score them with the current model (`torch.no_grad()`), and pick the candidate with the **highest predicted score** (or mix 50% uniform + 50% popularity-weighted $p(j) \propto \text{deg}(j)^{0.75}$).
* Compare **Uniform**, **Popularity-Weighted ($\alpha=0.75$)**, and **Semi-Hard ($C=10$)** sampling on MovieLens 100K:

| Model & Sampling | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | Epochs to Peak |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Week 1 Item-KNN ($\beta=10$)** | | | | | — |
| **MF-BCE (Uniform)** | | | | | |
| **MF-BPR (Uniform)** | | | | | |
| **MF-BPR (Popularity $\alpha=0.75$)** | | | | | |
| **MF-BPR (Semi-Hard $C=10$)** | | | | | |

---

## Part 4: Analysis Questions (`week2_report.md`)

1. Plot training loss and validation/test `NDCG@20` every 5 epochs for `MF-BCE` vs. `MF-BPR`. Which converges better on Top-K ranking?
2. Did Popularity-Weighted or Semi-Hard negative sampling improve `NDCG@20` over Uniform sampling, or did popularity sampling over-penalize popular items (popular-item suppression)? Support your conclusion with your observed numbers.
3. **Bridge to Week 3:** MF only models *direct* user-item dot products (`1-hop`). What happens to users with very few interactions (say 5 movies) in pure MF, and how could propagating across multi-hop user-item paths help?
