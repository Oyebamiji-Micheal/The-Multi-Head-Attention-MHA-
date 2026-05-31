# Multi-Head Attention

This repo is not a tutorial nor an article and I don't expect anyone to treat it as such. They are just for documenting my learning journey of each NLP concept.

---

This repo demonstrates multi-head attention, the core mechanism inside the Transformer architecture. The goal is to understand what it actually does, why it uses multiple heads instead of one, and what each piece of the math is responsible for.

## What is attention?

Before getting to multi-head, it helps to understand plain scaled dot-product attention.

Given a sequence of tokens, attention asks: for each token, how much should it "look at" every other token when building its representation?

This is done with three matrices, Q (query), K (key), and V (value), all derived from the same input:

```
Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V
```

The dot product of Q and K measures similarity between tokens. Dividing by √d_k prevents the scores from getting too large and pushing the softmax into regions where gradients vanish. The softmax turns the scores into weights that sum to 1, and those weights are used to take a weighted sum of V.

The result for each token is a new representation that has gathered information from the rest of the sequence, weighted by relevance.

## Why multiple heads?

A single attention head produces one set of attention weights. The problem is that a sentence can have multiple kinds of relationships at the same time. Syntactic dependencies, coreference, positional proximity, semantic similarity. One head can only capture one pattern at a time.

Multi-head attention runs several attention operations in parallel, each on a lower-dimensional projection of the input:

```
head_i = Attention(Q · W_Qᵢ, K · W_Kᵢ, V · W_Vᵢ)
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_O
```

Each head learns its own projection matrices, so each one can specialize in attending to different things. Their outputs are concatenated and projected back to the original model dimension via W_O.

## Per-head attention weights

<img src="images/attention_heatmaps.png">

This plot shows the attention weight matrices for each head, computed on a toy 6-token sentence: "The cat sat on the mat."

Each matrix is (seq_len × seq_len). The row is the query token doing the attending, the column is the key token being attended to, and each row sums to 1.

The two heads behave differently here. Head 1 spreads its attention relatively evenly, with no single cell dominating. The highest weight it produces is 0.41, where "The" attends to "the". Head 2 is far more decisive. "the" attends to "The" with 0.85, nearly ignoring everything else. "cat" and "mat" also dump most of their weight on "The", at 0.50 and 0.43. Head 2 has essentially fixated on the first token.

These are random weights so there is no linguistic meaning behind it. But this is exactly the kind of divergence we want between heads. In a trained model, one head might track syntactic subjects while another tracks positional neighbors. If both heads learned the same pattern, one of them would be doing nothing useful.

## Architecture

<img src="images/mha_architecture.gif">

This animation builds the full multi-head attention architecture from the bottom up, one stage at a time.

It starts with the input embeddings, a matrix of shape (seq_len × d_model), where each row is a token represented as a vector. These embeddings are then passed through three learned linear projections, W_Q, W_K, and W_V, which map the input into the query, key, and value spaces. Crucially, these projections are split across heads so each head gets its own slice of the projected space rather than the full d_model dimensions. This is what keeps the total computation roughly the same as a single full-dimensional attention operation.

Each head then runs scaled dot-product attention independently on its own Q, K, V slices. Because the projections are different for every head, the attention patterns each head discovers will naturally differ. This is not enforced anywhere in the math. It just happens because the weights are free to specialize during training.

After all heads have computed their outputs, those outputs are concatenated back into a single matrix of shape (seq_len × d_model). This concatenated matrix is then passed through a final linear projection W_O, which mixes the information across all heads and produces the final output that gets passed to the next layer.

The animation steps through each of these stages with a caption, so you can follow exactly where the data is at each point in the forward pass.

## Architecture at a glance

| Component | What it does |
|---|---|
| W_Q, W_K, W_V | Projects input into query, key, value spaces per head |
| Scaled dot-product | Computes token-to-token attention scores |
| Softmax | Turns scores into weights that sum to 1 |
| Concat | Joins all head outputs along the feature dimension |
| W_O | Projects concatenated output back to d_model |

## A note on the implementation

The code uses numpy only, no PyTorch or frameworks. The weights are random and the sentence is a toy example. The point is not to train anything but to see the shapes, the math, and the data flow clearly.

---

Once more, this repo is not a tutorial nor an article. It is just a record of how I understood multi-head attention while learning it.
