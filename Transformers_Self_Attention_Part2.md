# Transformers: Self-Attention — The Engine of Context
### Part 2 of the Transformers Series | Picks up from Tokenization → Embeddings → Positional Encoding

> **Quick orientation:** In Part 1, we solved three problems. Tokenization converted text to integers. Embeddings gave those integers semantic meaning. Positional encoding injected word order. Every token now knows *what* it means and *where* it sits.
>
> That preparation was all for this. **Self-attention is the core computation that makes transformers powerful.** Everything before it was setup.

---

## Where We Left Off

```
"The cat sat on the mat"
         │
  Tokenization → Embedding → Positional Encoding
         │
         ▼
Each token is now a rich vector encoding WHAT it means + WHERE it sits.

But there's still a problem:
"bank" in "I went to the bank to deposit money"
gets the SAME vector as
"bank" in "The river bank was covered in mud"

These vectors are context-free — they represent the word in isolation.
Self-attention is what changes that.
```

---

# PART 1: THE INTUITION OF ATTENTION

---

## 1. What Attention Actually Does

The honest answer is that attention lets every token look at every other token and ask: *"How much should you influence my final meaning?"*

That might sound vague, so let's make it concrete.

When you read the sentence "The animal didn't cross the street because **it** was too tired," your brain instantly knows "it" refers to "animal" — not "street." How? Because you attended to the semantically coherent option: animals get tired, streets don't.

The attention mechanism does exactly this. Each token broadcasts a question into the sequence, reads every other token's answer, and updates its own representation based on the most relevant responses. The result is a new, *context-dependent* representation of each token — one that captures not just what the word means in isolation, but what it means in this specific sentence.

---

## 2. Two Things Attention Accomplishes

### Selective Focus: Filtering What Matters

Not every word in a sentence is equally relevant to understanding any given word. When the model is processing the word "tired," it should pay a lot of attention to "animal" (the subject of tiredness) and less to "the" or "because."

Attention handles this by assigning a unique *importance score* to every pair of words in the sequence. These scores are learned — the model figures out, through training, which relationships matter for which patterns.

```
Processing "tired" in: "The animal didn't cross the street because it was too tired"

High attention:  animal (0.62), it (0.18), cross (0.08)
Low attention:   the (0.02), street (0.04), because (0.03), was (0.02), too (0.01)

"tired" now has a context-aware representation:
mostly colored by "animal", somewhat by "it", a little by "cross"
```

### Reference Resolution: Solving Ambiguity

The second job is resolving what words *point to*. English (and most languages) is full of pronouns, implicit references, and ambiguous phrases. Attention is the mechanism that resolves them.

```
"The bank was closed because it was a holiday"
           ↑                    ↑
           │                    │
           └── "it" attends strongly to "bank"
               (institutions can be closed for holidays; "it" = bank)

"The river bank was flooded because it rained"
             ↑                         ↑
             │                         │
             └── "it" here is impersonal (weather)
                 — attention learns this from surrounding context
```

The word "it" gets a completely different final representation in these two sentences, even though it starts with the same embedding. That's the whole point.

---

## 3. The Database Analogy

Here's an analogy that makes the mechanism click for a lot of people.

Imagine a traditional database query:
```
Query: "Find me all records WHERE genre = 'jazz'"
The database checks each Key. Either it matches or it doesn't.
It returns the exact matching Values.
```

Attention is a *soft* version of this:
```
Instead of "does it match or not?",
attention asks "how much does it match?"

Every Key gets a relevance score (a number between 0 and 1).
The output is a weighted blend of ALL the Values,
weighted by how relevant each one was.

Nothing is completely ignored. Everything contributes a little.
The most relevant tokens just contribute the most.
```

This is why attention is sometimes called *soft retrieval*. You're not looking up one specific thing — you're blending all the information proportional to relevance.

---

# PART 2: THE THREE ROLES EVERY TOKEN PLAYS

---

## 4. Q, K, and V — Every Word Wears Three Hats

When a token participates in attention, it plays three distinct roles simultaneously. Every token generates three vectors — one for each role — by multiplying its embedding through three separate learned matrices.

### The Searcher (Q — Query)

This is the token's *outward-looking* self. The Query vector represents the question a token is asking of the rest of the sequence.

```
"it" asks:  "What noun am I referring to?"
"tired" asks: "What is doing the being-tired?"
"because" asks: "What is the cause I'm connecting?"
```

The Query is used to *search* for relevant information in other tokens. Only the current token's Query is needed for the current step.

### The Label (K — Key)

This is the token's *advertisement* — what it announces to other tokens searching the sequence.

```
"animal" says: "I am an animate noun, capable of actions and states"
"street" says: "I am a location, inanimate"
"tired" says: "I describe a state of fatigue in an animate subject"
```

When "it" searches using its Query, it compares that Query against every other token's Key. The scores from these comparisons determine how much attention "it" pays to each word.

### The Content (V — Value)

This is the token's *actual information* — what it contributes to another token's representation if selected.

```
"animal" says: "Here's my actual semantic content:
               furry, living, capable of action, protagonist of this sentence..."
```

The Value is what gets blended into the output. After the attention weights are computed (from Q·K comparisons), the model takes a weighted sum of all the Values. The tokens with high attention weights contribute more of their content to the output.

### The Three Roles Together

```
Every token simultaneously:
  ← QUERIES the sequence ("What am I looking for?")
  ← KEYS itself for others ("What do I contain?")
  ← VALUES its contribution ("What do I give if selected?")

Q, K, V are three different "projections" of the same token —
three different perspectives on the same word.
```

---

## 5. Computing Q, K, and V — The Projection Matrices

The embedding vector for each token is a 768-dimensional vector. To create Q, K, and V, you multiply this embedding by three separate *learned weight matrices*:

$$Q = X \cdot W_Q \quad K = X \cdot W_K \quad V = X \cdot W_V$$

```
Token embedding X: [0.82, -0.14, 0.33, ...] (768 numbers)

          × W_Q (768 × 96 matrix, learned)
          ↓
Query Q:  [0.21, -0.07, 0.44, ...] (96 numbers)

          × W_K (768 × 96 matrix, learned)
          ↓
Key K:    [0.15,  0.33, -0.12, ...] (96 numbers)

          × W_V (768 × 96 matrix, learned)
          ↓
Value V:  [0.55, -0.22,  0.77, ...] (96 numbers)
```

**Why not just use the embedding directly?** Because the embedding is trying to be everything at once. The projection matrices *specialize* it — W_Q learns to extract "what this token is searching for," W_K learns to extract "what this token advertises," and W_V learns to extract "what this token contributes." These are genuinely different views of the same information.

**W_Q, W_K, and W_V are not fixed.** They're learned during training. The model adjusts them to make the attention mechanism as useful as possible for predicting the next token. That's why attention can be so flexible — it learns what to look for.

---

# PART 3: THE ATTENTION FORMULA

---

## 6. The Famous Equation — Built Up Step by Step

$$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

This formula looks intimidating at first glance. Let's break it into four steps and see what each one is actually doing.

### Step 1: The Dot Product — $QK^T$

Multiply the Query matrix by the transpose of the Key matrix.

```
Q shape: (sequence_length × d_k)   e.g. (6 × 96)
K shape: (sequence_length × d_k)   e.g. (6 × 96)
K^T:     (d_k × sequence_length)   e.g. (96 × 6)

QK^T:    (sequence_length × sequence_length)  e.g. (6 × 6)
```

The result is a **similarity matrix** — every pair of tokens gets a raw score indicating how much they match. High score = "my Query matches your Key well" = you're relevant to me.

```
Result (conceptual, for "The animal didn't cross the street because it was tired"):

              The  animal  didn't  cross  street  because  it  tired
The       [ 0.8,  0.2,    0.1,    0.3,   0.1,    0.2,    0.2,  0.1 ]
animal    [ 0.2,  0.9,    0.3,    0.4,   0.2,    0.2,    0.7,  0.5 ]
...
it        [ 0.1,  0.71,   0.05,   0.08,  0.06,   0.04,   0.07, 0.3 ]
tired     [ 0.1,  0.62,   0.08,   0.15,  0.05,   0.06,   0.18, 0.9 ]
```

Row = "what this token is looking at." Column = "how much attention this token receives."

### Step 2: Scaling — $/ \sqrt{d_k}$

Divide every score by the square root of the key dimension.

```
Why? When d_k is large (e.g. 96), dot products can become very large numbers.
Large numbers → extreme softmax outputs → gradients vanish → training breaks.

√96 ≈ 9.8. Dividing by this keeps scores in a reasonable range.
```

This is pure numerical stability — without it, training becomes unreliable.

### Step 3: Softmax — Converting Scores to Probabilities

Apply softmax to each row of the scaled score matrix.

```
Before softmax (raw scores for "it"):
[ 0.1,  0.71, 0.05, 0.08, 0.06, 0.04, 0.07, 0.3 ]

After softmax (attention weights, sum to 1):
[ 0.03, 0.59, 0.02, 0.02, 0.02, 0.01, 0.02, 0.09 ]
         ↑
    "animal" dominates
```

Softmax converts raw scores into a proper probability distribution over the sequence. Every token now has a non-negative weight, and all weights sum to 1. This is the **attention weight** — how much each other token influences the output.

### Step 4: Weighted Sum of Values — $\times V$

Multiply the attention weights by the Value matrix.

```
output_it = 0.03 × V_The + 0.59 × V_animal + 0.02 × V_didnt + 0.02 × V_cross
            + 0.02 × V_street + 0.01 × V_because + 0.02 × V_it + 0.09 × V_tired

"it" is now mostly "animal" with a touch of "tired" and traces of everything else.
```

The output for each token is a **weighted blend** of all other tokens' content, weighted by relevance. "it" now carries a large chunk of "animal's" semantic features inside it — it has effectively resolved its reference.

### The Full Picture in One Visual

```
INPUT:  Q, K, V matrices (one row per token)
         │
         ▼
STEP 1:  QK^T → raw similarity scores (seq_len × seq_len matrix)
         │
         ▼
STEP 2:  ÷ √d_k → scale down for numerical stability
         │
         ▼
STEP 3:  Softmax → attention weights (probabilities, each row sums to 1)
         │
         ▼
STEP 4:  × V → weighted sum of values
         │
         ▼
OUTPUT: New representations — same tokens, now context-aware
```

---

## 7. A Concrete Walkthrough: Tracking "it" Through Attention

Let's trace the word "it" through every step of the attention mechanism in:

> *"The animal didn't cross the street because **it** was too tired."*

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STARTING POINT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"it" has a static embedding — its context-free meaning.
It could refer to anything. The model doesn't know yet.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 1: THE QUERY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"it" generates a Query vector:
"What noun am I referring to? What is my antecedent?"

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 2: THE MATCH (QK^T + Softmax)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"it" compares its Query to every other token's Key:

The:      0.03  ← article, unlikely antecedent
animal:   0.71  ← animate noun, strong match for pronoun antecedent!
didn't:   0.02  ← verb auxiliary, weak match
cross:    0.05  ← verb, weak match
the:      0.01  ← article
street:   0.06  ← inanimate noun, weaker match
because:  0.02  ← conjunction
it:       0.07  ← self-reference
was:      0.02  ← verb
tired:    0.01  ← adjective

→ "animal" gets the highest weight by far.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 3: THE UPDATE (weighted sum of Values)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"it" blends in the Value vectors proportionally:
71% of "animal's" content flows into "it's" new representation.
Plus smaller contributions from everything else.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STEP 4: THE RESULT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"it" now carries most of "animal's" semantic features.
When downstream layers ask "what does 'it' refer to?",
the answer is embedded in the representation itself.
```

**Now change the sentence:** "The animal didn't cross the street because **it** was too wide."

The word "street" is now the likely referent (streets can be wide; animals usually aren't described as wide in this context). The attention weights shift:

```
animal:  0.14  ← drops significantly
street:  0.63  ← rises to dominance
```

Same word "it." Same starting embedding. Completely different final representation. This is what static embeddings could never do — and why attention is necessary.

---

## 8. Context-Aware Meaning: The "bank" Problem Solved

We introduced the polysemy problem in Part 1. Here's how attention resolves it.

```
"I went to the bank to deposit money"
            ↑
       "bank" embedding: some average of financial + river meanings

Attention weights for "bank":
  deposit: 0.41  ← strongly signals financial context
  money:   0.38  ← confirms financial context
  went:    0.08
  to:      0.02
  ...

"bank" pulls in features from "deposit" and "money".
Its final representation is strongly financial.
```

```
"The river bank was covered in mud"
              ↑
       Same starting embedding

Attention weights for "bank":
  river:   0.54  ← strongly signals geographical context
  mud:     0.29  ← confirms geographical/physical context
  covered: 0.09
  ...

"bank" pulls in features from "river" and "mud".
Its final representation is geographical.
```

The starting vector is identical. The ending vector is completely different. **Attention converts context-free embeddings into context-aware representations.** This is the entire reason it exists.

---

# PART 4: MULTI-HEAD ATTENTION

---

## 9. One Head Isn't Enough

A single attention head can learn one type of relationship at a time — one particular way of asking "what's relevant?" But language has multiple simultaneous relationship types:

- Which word is the subject of this verb?
- What does this pronoun refer to?
- What word did this one modify?
- What is the main topic of this sentence?

You can't learn all of these with one attention head. The relationships are genuinely different — they require looking at different features of the tokens in different ways.

**Multi-head attention** runs several attention operations in parallel, each learning to capture a different type of relationship.

---

## 10. How Multi-Head Attention Works

### The Dimension Split

Instead of one big attention with 768-dimensional Q, K, V vectors, you split into multiple smaller attentions:

```
Single-head attention:
  d_model = 768
  One attention with 768-dim Q, K, V
  Capacity: one perspective on the sequence

Multi-head attention (8 heads):
  d_model = 768, split into 8 heads
  Each head uses 768 ÷ 8 = 96 dimensions
  Each head has its OWN W_Q, W_K, W_V matrices

For each head i:
  Q_i = X @ W_Q_i    (produces 96-dim queries)
  K_i = X @ W_K_i    (produces 96-dim keys)
  V_i = X @ W_V_i    (produces 96-dim values)
  output_i = Attention(Q_i, K_i, V_i)

Final step: concatenate all 8 outputs → project back to 768
  [output_1 | output_2 | ... | output_8] → × W_O → 768-dim output
```

### What Each Head Learns

The heads aren't assigned their specializations by hand — they emerge from training. But interpretability research has found that different heads reliably focus on different patterns:

```
Head 1: Maybe learns syntax relationships
        (subject ↔ verb, noun ↔ adjective)

Head 2: Maybe learns coreference resolution
        ("it" → "animal", "they" → "scientists")

Head 3: Maybe learns local context
        (nearby words, short-range dependencies)

Head 4: Maybe learns topic relationships
        (domain-level associations across long distances)

Head 5: Maybe learns negation scope
        ("not" → which words does it modify?)

Head 6: Maybe learns positional proximity
        (tokens 2-3 positions away)

...

Each head has its own W_Q, W_K, W_V.
Each head sees different patterns.
None of this is programmed — all of it emerges from training.
```

### The Architecture Diagram

```
         Input (token embeddings)
              │
     ┌────────┼────────┐
     │        │        │
  Linear   Linear   Linear
  (W_Q)   (W_K)    (W_V)
     │        │        │
     └────────┼────────┘
              │
  ┌───────────┼──────────────────────┐
  │  Multi-Head Self-Attention       │
  │                                  │
  │  Head 1: Attn(Q1, K1, V1)       │
  │  Head 2: Attn(Q2, K2, V2)  h    │
  │  ...                        heads│
  │  Head h: Attn(Qh, Kh, Vh)      │
  │                                  │
  └───────────────────────────────── ┘
              │
           Concat
         [H1|H2|...|Hh]
              │
           Linear    ← W_O projects back to d_model
              │
           Output
```

---

## 11. Why 8 Heads? The Trade-Off

The number of attention heads is a design choice, and it involves a genuine trade-off.

```
Fewer heads → each head has more dimensions → each can learn more complex patterns
              but fewer simultaneous perspectives on the sequence

More heads → each head has fewer dimensions → each can only capture simpler patterns
             but more simultaneous perspectives

The math:
8 heads  × 96 dims  = 768 total
16 heads × 48 dims  = 768 total
32 heads × 24 dims  = 768 total

Same total capacity, different granularity.
```

The problem at both extremes:

```
Too many heads → each head's 96-dim (or 24-dim) space is too small to capture
                 meaningful relationships. The heads become redundant or noisy.

Too few heads → missing important relationship types entirely.
                One head can't be simultaneously syntax-aware AND coreference-aware.
```

In practice, **8–32 heads** is the standard range. The original Transformer used 8. GPT-3 uses 96 heads with 128 dimensions each (larger model, more capacity per head). The right number depends on the embedding dimension and the task.

---

# PART 5: THE GENERATION FLOW AND THE KV CACHE

---

## 12. How Text Actually Gets Generated

When a model generates text, it works one token at a time — this is called **autoregressive generation**. Each new token requires running attention over the entire context so far.

```
Generating "The cat sat on the mat" one word at a time:

Step 1: Context = ["The"]
        → Run Q, K, V → attention → predict next token → "cat"

Step 2: Context = ["The", "cat"]
        → Run Q, K, V → attention → predict next token → "sat"

Step 3: Context = ["The", "cat", "sat"]
        → Run Q, K, V → attention → predict next token → "on"

Step 4: Context = ["The", "cat", "sat", "on"]
        → Run Q, K, V for ALL 4 tokens → attention → predict → "the"

...and so on.
```

Notice what's happening: each new token requires running attention over the ENTIRE sequence — including all the tokens that were already there in the previous step.

---

## 13. The Waste: Recomputing the Same Thing Repeatedly

Here's where the inefficiency is. When generating "sat", we compute:

```
Q_The, K_The, V_The    ← needed
Q_cat, K_cat, V_cat    ← needed
Q_sat, K_sat, V_sat    ← needed (new token)
```

When generating "on", we compute:

```
Q_The, K_The, V_The    ← SAME AS BEFORE! Nothing changed.
Q_cat, K_cat, V_cat    ← SAME AS BEFORE! Nothing changed.
Q_sat, K_sat, V_sat    ← SAME AS BEFORE! Nothing changed.
Q_on,  K_on,  V_on    ← needed (new token)
```

K_The and V_The for "The" will never change — "The" will always be the same token with the same weights. We're recomputing them from scratch on every single generation step. That's wasted work.

And notice: **we only need Q for the new token.** The Query from "The" isn't needed when generating "on" — "on" asks the questions, and the old tokens answer. Only the current token queries the sequence.

---

## 14. The KV Cache: Stop Recomputing, Start Storing

The solution is conceptually simple: **compute K and V once for each token, then store (cache) them.**

```
Step 1: "The" → compute K_The, V_The → CACHE them
        New Q (for "The"): compute fresh → attention → output "cat"

Step 2: "cat" arrives.
        K_The, V_The: already in cache ← reuse!
        K_cat, V_cat: compute now → CACHE them
        Q_cat: fresh computation → attention over {The, cat} → output "sat"

Step 3: "sat" arrives.
        K_The, V_The: already cached ← reuse!
        K_cat, V_cat: already cached ← reuse!
        K_sat, V_sat: compute now → CACHE them
        Q_sat: fresh → attention over {The, cat, sat} → output "on"

Step 4: "on" arrives.
        K_The, K_cat, K_sat: all cached ← reuse all!
        V_The, V_cat, V_sat: all cached ← reuse all!
        K_on, V_on: compute now → CACHE
        Q_on: fresh → attention → output "the"
```

**The Q for the current token always needs fresh computation** (it depends on the new token's identity). But K and V for all previous tokens are already computed and cached. Each generation step requires only:
- Fresh Q for the new token
- Fresh K, V for the new token
- Reuse all cached K, V from previous tokens

This makes each new token dramatically cheaper than recomputing everything from scratch.

---

## 15. Why the First Token Is Slow — and Subsequent Ones Are Fast

This directly explains something you may have noticed when using ChatGPT: there's a noticeable pause before the first word appears, but then words stream out quickly.

```
FIRST TOKEN (slow — "prefill" phase):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
→ Process your ENTIRE prompt (could be 1,000+ tokens)
→ Compute K, V for EVERY token in the prompt
→ Fill the KV cache from scratch
→ Generate the first response token

If your prompt is "Summarize this 10-page document..." →
every sentence, every word needs Q, K, V computed.
All of that fills the cache.
This is expensive. It takes time.

SUBSEQUENT TOKENS (fast — "decode" phase):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
→ K, V for the entire prompt: already in cache
→ K, V for response tokens so far: already in cache
→ Only compute Q, K, V for the ONE new response token
→ Much less work per token

This is why you see the pause, then streaming text.
```

**These are measured as two separate metrics:**
- **Time to First Token (TTFT):** How long until the first word appears. Dominated by prompt length.
- **Tokens Per Second (TPS):** How fast subsequent words stream. Much faster once the cache is populated.

Now you know why these metrics are different — they're measuring fundamentally different computations.

---

## 16. The KV Cache Memory Problem

The cache doesn't come for free. It consumes memory — and that memory grows with every token of context.

```
Memory required per token in the KV cache:
  2 (K and V)
  × d_model (e.g. 768 dimensions)
  × num_layers (e.g. 96 in GPT-4)
  × num_heads (e.g. 96 in GPT-4)
  × bytes per value (2 bytes for float16)

For a 128K-token context in GPT-4 scale:
This becomes a MASSIVE memory requirement.
```

The practical consequences:

| Context Length | KV Cache Size | Speed |
|---|---|---|
| 100 tokens | Small | Fast |
| 10,000 tokens | Large | Slower |
| 100,000 tokens | Huge | Memory pressure |
| 128K tokens (GPT-4 max) | Enormous | Why long context is expensive |

**This is why long-context models cost more to run.** The KV cache for a 128K-token conversation in GPT-4 (~120 layers) requires holding an enormous amount of data in memory. Each additional token in the context adds to the cache across every layer in the model.

This is also why techniques like **quantization** (using fewer bytes per value) and **grouped query attention** (sharing K and V across multiple heads) exist — they reduce the cache size without dramatically hurting quality.

---

# PART 6: REFERENCE AND REVISION MATERIALS

---

## 17. Key Concepts at a Glance

| Concept | One-Line Definition |
|---|---|
| **Self-attention** | Each token looks at all other tokens and updates its representation based on relevance |
| **Query (Q)** | What a token is looking for — its question to the sequence |
| **Key (K)** | What a token advertises — its answer when others search |
| **Value (V)** | What a token actually contributes when attended to |
| **Attention weight** | A probability (0–1) indicating how much one token influences another |
| **Attention formula** | $\text{Softmax}(QK^T / \sqrt{d_k}) \cdot V$ |
| **Dot product** | $QK^T$ — measures similarity between every Query-Key pair |
| **Scaling** | $/ \sqrt{d_k}$ — prevents dot products from becoming too large (numerical stability) |
| **Softmax** | Converts raw scores into a probability distribution summing to 1 |
| **Weighted sum** | The final step — blend all Value vectors proportional to attention weights |
| **Context-aware representation** | The output of attention — each token now encodes its meaning *in this context* |
| **Multi-head attention** | Running several attention operations in parallel, each learning different relationships |
| **Attention head** | One parallel attention computation with its own W_Q, W_K, W_V matrices |
| **KV Cache** | Storing computed Keys and Values for previous tokens to avoid recomputation |
| **TTFT** | Time to First Token — dominated by prompt length and prefill computation |
| **TPS** | Tokens Per Second — faster once cache is populated |

---

## 18. The Q, K, V Roles in Plain English

```
Q (Query) — "What am I looking for?"
  Each token asks this question. Only the CURRENT token's Q matters at each step.
  Q changes with every new token generated.

K (Key) — "What do I contain? What label do I have?"
  Each token broadcasts this to be found by others' Queries.
  K doesn't change for tokens already in the context → cached.

V (Value) — "What do I contribute if someone attends to me?"
  The actual information that flows into another token's representation.
  V doesn't change for tokens already in the context → cached.
```

---

## 19. Common Misconceptions

| Misconception | What's Actually True |
|---|---|
| "Attention is like human focus" | Attention is a mathematical weighting operation. It's learned, not conscious. It attends to everything simultaneously with different weights. |
| "Higher attention = more important word" | Attention weights reflect relevance for a specific computation, not global importance. A word can have low attention for one task and high for another. |
| "Each head learns a specific predefined role" | Roles emerge from training — nobody assigned "head 3 does syntax." The specializations are discovered, not programmed. |
| "Attention replaces embeddings" | Attention refines embeddings — it builds context-aware representations ON TOP of the static embeddings from Part 1. |
| "The KV Cache is just an optimization" | It's essential. Without caching, generation time would scale quadratically with context length, making long conversations unusable. |
| "More attention heads = always better" | Too many heads means each one has too few dimensions to capture meaningful patterns. There's a genuine trade-off between number of heads and head capacity. |

---

## 20. Interview Self-Test

**Attention Intuition:**
1. Why do transformers need attention if they already have embeddings?
2. Explain the polysemy problem and how attention solves it.
3. What does "context-aware representation" mean, and why does it matter?

**Q, K, V Mechanics:**
4. Explain Q, K, and V in plain language without using "query," "key," or "value."
5. Why does every token need three different vectors (Q, K, V) instead of just using its embedding directly?
6. Why is Q always freshly computed during generation, while K and V can be cached?

**The Attention Formula:**
7. Walk through `Attention(Q,K,V) = Softmax(QKᵀ/√d_k)V` component by component.
8. Why do we divide by √d_k? What goes wrong without it?
9. What does the output of softmax represent, and why must its values sum to 1?

**Multi-Head Attention:**
10. Why do we use multiple attention heads instead of one large one?
11. If we have 8 heads and d_model = 768, what is the dimension of each head's Q, K, V?
12. What happens if you use too many heads? Too few?

**KV Cache:**
13. Explain the "waste" problem in generation without a KV cache.
14. Why does TTFT (Time to First Token) behave differently from TPS (Tokens Per Second)?
15. Why does long-context generation require so much memory?

**Suggested Answers:**

**Q1:** Embeddings represent words in isolation — the same vector regardless of context. "Bank" gets the same embedding whether it means a financial institution or a river edge. Attention builds a new, context-dependent representation by letting each token blend in information from relevant neighbors.

**Q6:** Q represents "what am I looking for?" — and what you're looking for depends on who *you* are (the new token). As each new token is generated, Q must be computed fresh because it belongs to the new token. But K ("what do I contain?") and V ("what do I contribute?") for old tokens don't change — "The" will always have the same K and V because "The" is always the same token in the same position. So they can be computed once and stored.

**Q7:** QKᵀ computes raw similarity scores between every Query-Key pair, producing a (seq_len × seq_len) matrix. Dividing by √d_k scales the scores down to prevent numerical instability. Softmax converts each row into a probability distribution (all positive, summing to 1) representing attention weights. Finally, multiplying by V takes a weighted sum of all Value vectors — blending each token's content proportional to how relevant it was.

**Q14:** The first token requires processing the entire prompt — computing K and V for every single prompt token and filling the KV cache from scratch. This is expensive and takes time. Subsequent tokens only require computing Q, K, V for the ONE new token and reusing everything cached. Dramatically less work per token, so they stream fast.

---

## 21. End-to-End Mental Model: The Full Story

```
Start: "The animal didn't cross the street because it was tired."

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BEFORE ATTENTION:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Each token has a context-free embedding + positional signal.
"it" → [some fixed vector for the word "it"]
       Could refer to anything. No information about which noun.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DURING ATTENTION:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Each token computes Q, K, V from its embedding.
"it" asks: "What noun am I referring to?"
"animal" says: "I'm an animate noun — I match pronoun antecedents"
Q_it · K_animal is high → attention weight for animal is high
"it" blends in most of "animal's" value vector

Simultaneously, 8 attention heads run in parallel:
Head 1 resolves pronoun reference
Head 2 handles subject-verb relationship
Head 3 tracks local context
...each seeing different patterns

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
AFTER ATTENTION:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"it" now carries most of "animal's" semantic features.
Every token in the sentence has been updated similarly.
The representations now encode the sentence's meaning as a whole —
not just each word in isolation.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
REPEATED N TIMES:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
A transformer has many layers — each running attention again.
Early layers: resolve local relationships (nearby words, basic syntax)
Middle layers: resolve longer-range dependencies (coreference, modifiers)
Later layers: build abstract, task-relevant representations

The representations become progressively richer with each layer.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FINAL OUTPUT:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The last token's final representation is projected to vocabulary size.
Softmax converts these scores to probabilities over all possible next tokens.
The highest probability token is selected (or sampled) as the output.
```

---

## 22. One-Page Super Summary

```
┌──────────────────────────────────────────────────────────────┐
│       SELF-ATTENTION: ONE-PAGE RECAP                         │
├──────────────────────────────────────────────────────────────┤
│  WHAT IT DOES                                                │
│  Converts context-free embeddings → context-aware vectors   │
│  "bank" near "money" → financial    "bank" near "river" → geo│
│  Every token updates itself by blending in relevant neighbors│
├──────────────────────────────────────────────────────────────┤
│  Q, K, V — THREE ROLES PER TOKEN                            │
│  Q (Query):  "What am I looking for?"                       │
│  K (Key):    "What do I contain?"                           │
│  V (Value):  "What do I contribute if selected?"            │
│  Created by multiplying embedding × three learned matrices  │
├──────────────────────────────────────────────────────────────┤
│  THE FORMULA                                                 │
│  Attention(Q,K,V) = Softmax(QKᵀ / √d_k) × V               │
│  QKᵀ       → similarity scores for all token pairs         │
│  ÷ √d_k    → numerical stability                            │
│  Softmax   → probabilities (attention weights), sum = 1     │
│  × V       → weighted blend of all token content            │
├──────────────────────────────────────────────────────────────┤
│  MULTI-HEAD ATTENTION                                        │
│  Run h parallel attention heads, each with own W_Q, W_K, W_V│
│  Each head learns a different relationship type             │
│  d_head = d_model / h  (e.g. 768 / 8 = 96 per head)        │
│  Concatenate outputs → project back to d_model              │
│  Typical: 8–32 heads in practice                            │
├──────────────────────────────────────────────────────────────┤
│  KV CACHE                                                    │
│  K and V for old tokens don't change → store them!          │
│  Each new token: only compute Q, K, V for itself            │
│  TTFT slow (fill cache from whole prompt)                   │
│  TPS fast (only one new token's K, V each step)             │
│  Long contexts = large cache = why long context is hard      │
├──────────────────────────────────────────────────────────────┤
│  WHAT'S NEXT                                                 │
│  These context-aware representations enter the              │
│  Feed-Forward Network — the other half of each Transformer  │
│  block. Then residual connections + layer norm. Then the    │
│  whole block repeats N times before the output head.        │
└──────────────────────────────────────────────────────────────┘
```

---

*Part 2 of the Transformers series. All content from slides preserved and significantly expanded with intuitive explanations, step-by-step worked examples, ASCII visual diagrams, and interview preparation material. No code — see companion notebook for implementation.*
