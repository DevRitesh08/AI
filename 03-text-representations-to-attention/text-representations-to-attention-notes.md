# Text Representations to Attention: From Unicode to Position-Aware Vectors

> **Core mental model:** text does not enter a neural network as words. A tokenizer applies a versioned text-processing contract, emits categorical IDs, an embedding table turns those IDs into learned vectors, and a position method supplies order. The result is ready for contextualization, but is not contextual yet.

[Previous: Neural networks](../02-neural-networks-from-scratch/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Companion lab](text-representations-to-attention-lab.ipynb) · [Interview guide](text-representations-to-attention-interview-qna.md) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Self-attention](../04-self-attention-from-scratch/README.md)

## Scope and notation

This module answers one engineering question: **how does raw text become a tensor that a sequence model can process without losing track of content or order?**

It covers Unicode units, sparse text baselines, tokenization, subword learning, batching, embedding lookup, distributional geometry, and absolute position signals. It stops at the tensor handed to the next module. The internal projections, weighting calculation, masks used inside attention, multiple heads, and complete Transformer blocks are deliberately deferred.

Notation used throughout:

| Symbol | Meaning |
|---|---|
| `B` | batch size |
| `T` | padded sequence length |
| `V` | vocabulary size |
| `D` | embedding or model width |
| `N` | number of documents in a corpus |
| `E` | token embedding table, shape `[V,D]` |
| `X_tok` | token vectors returned by lookup, shape `[B,T,D]` |
| `X_0` | representation handed to the first contextual layer |

Prerequisites are Week 01 indexing, shapes, broadcasting, and matrix multiplication, plus Week 02 parameters and gradients.

---

## 1. “Character” is not one precise computer unit

Before choosing tokens, separate four layers that are often collapsed into the word *character*:

| Unit | What it represents | Example consequence |
|---|---|---|
| **Byte** | One 8-bit part of an encoded string | UTF-8 may use several bytes for one Unicode code point. |
| **Unicode code point** | An abstract encoded symbol such as `U+0065` | A visible mark may contain several code points. |
| **Grapheme cluster** | A user-perceived written character | A base letter plus combining marks may behave as one visible unit. |
| **Token** | A model-specific unit mapped to an integer ID | It may be a byte, character-like unit, word, punctuation mark, or subword piece. |

The strings `é` and `e` followed by a combining acute accent can look identical while having different code-point sequences. Devanagari vowel signs and emoji joined with zero-width joiners provide the same warning: **what the user sees, what Unicode stores, and what a tokenizer emits need not have the same length.** [Unicode Standard Annex #29](https://www.unicode.org/reports/tr29/) defines grapheme-cluster boundaries and explains why a user-perceived character may span multiple code points.

The first visual answers: **where can a text-length assumption change?**

![Five parallel views of one text sample as UTF-8 bytes, Unicode code points, grapheme clusters, words, and tokenizer-specific subwords](assets/text-unit-ladder.svg)

*Figure: the same text can have different counts at the grapheme, code-point, byte, and token levels. Original diagram for this module.*

Compare the five rows; do **not** read them as a universal top-to-bottom pipeline. A user sees graphemes and word-like spans, a decoded string contains Unicode code points, UTF-8 is one byte serialization, and a tokenizer applies its own normalization and segmentation rules to its declared input representation. None of those boundaries is automatically one-to-one.

### Normalization can help and can destroy information

Unicode normalization can map canonically equivalent sequences to one form. A tokenizer may also lowercase text, normalize spaces, strip accents, or rewrite characters. These operations can reduce accidental variation, but they may be lossy:

- lowercasing erases case distinctions;
- accent stripping can merge different words or names;
- compatibility normalization can replace presentation distinctions;
- whitespace cleanup can shift spans used by annotation or extraction tasks.

Therefore normalization belongs to the tokenizer contract. Do not “clean” text once in a data pipeline and again inside a tokenizer without knowing whether both transformations agree.

> **Desi intuition — one visible akshar, several stored units:** a Hindi learner may point to one visible written unit on a signboard, while software counts several code points or bytes underneath it. The right count depends on the operation: cursor movement, storage, tokenization, and model input solve different problems.

### Offsets are part of correctness

Many tokenizers return an offset `(start,end)` for each token so predictions can be mapped back to the original string. Ask what coordinate system those offsets use:

- original characters or normalized characters;
- Unicode code points or bytes;
- inclusive or half-open spans;
- whether special tokens have real spans.

For named-entity recognition, highlighting, redaction, and extractive question answering, correct IDs with incorrect offsets are still a broken system.

---

## 2. Sparse representations: useful baselines with visible information loss

Dense embeddings make more sense after seeing what came before them.

### One-hot vectors keep identity, not similarity

For a vocabulary of size `V`, token ID `j` can be represented as a vector in `R^V` with a single `1` at index `j`:

\[
\operatorname{onehot}(j)_k =
\begin{cases}
1 & k=j \\
0 & k\ne j
\end{cases}
\]

Every distinct token is orthogonal to every other distinct token. `chai` is no closer to `coffee` than it is to `railway`. That is appropriate for categorical identity, but it provides no learned notion of related use. A sequence of `T` one-hot tokens has logical shape `[T,V]`, which becomes wasteful when `V` is large.

### Bag of words keeps counts and drops order

A bag-of-words vector has one coordinate per vocabulary item. Entry `x_j` records whether or how often token `j` occurs in the document. This can be a strong, transparent baseline for classification and retrieval, but different sequences can collapse to the same vector:

```text
"Aman called Ravi"  → {Aman:1, called:1, Ravi:1}
"Ravi called Aman"  → {Aman:1, called:1, Ravi:1}
```

The counts match; who called whom does not survive.

> **Desi intuition — grocery bill, not recipe:** a kirana bill can say `atta × 1`, `oil × 1`, `mirchi × 1`. It records ingredients but not whether the instructions were “heat oil, then add mirchi” or the reverse. Bag of words is useful inventory, not sequence structure.

### TF-IDF discounts terms that occur almost everywhere

Raw counts let common words dominate. TF-IDF gives larger weight to a term when it is frequent in one document but uncommon across the collection. One common smoothed convention is

\[
\operatorname{idf}(t)=\log\left(\frac{N+1}{\operatorname{df}(t)+1}\right)+1,
\qquad
\operatorname{tfidf}(t,d)=\operatorname{tf}(t,d)\operatorname{idf}(t).
\]

Here `df(t)` is the number of documents containing term `t`. Libraries differ in smoothing, log base, sublinear term frequency, and normalization, so state the convention when reproducing results. The [Stanford Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/html/htmledition/inverse-document-frequency-1.html) gives the classical motivation for inverse document frequency.

The next visual answers: **what changes when we move from sparse identity/count features to learned dense coordinates?**

![One-hot token identity and bag-of-words counts flowing into a compact learned dense representation while order loss remains explicit](assets/sparse-to-dense-representations.svg)

*Figure: sparse representations expose identity or counts; a learned dense representation compresses useful statistical structure into `D` coordinates. Original diagram for this module.*

Compare the columns rather than reading every box as one computation chain. One-hot vectors preserve exact token identity; bag of words aggregates those identities and loses order; TF-IDF reweights the same sparse document axes. An indexed dense token table is a separate learned path that maps a token ID to `D` features, usually with `D << V`. Dense does not automatically mean contextual, unbiased, or better for every task; it means the coordinates are learned rather than fixed token indicators.

| Representation | Typical shape | Retains | Loses or risks |
|---|---:|---|---|
| One-hot token | `[V]` | exact token identity | no learned similarity; very wide |
| Bag of words | `[V]` per document | occurrence/count | order and local context |
| TF-IDF | `[V]` per document | weighted lexical evidence | order; corpus-dependent weights |
| Dense token vector | `[D]` | learned reusable features | not contextual by itself; opaque coordinates |

Sparse baselines remain valuable. If a complex text model cannot beat a leakage-safe TF-IDF baseline, debug the data, split, objective, and evaluation before celebrating architecture complexity.

---

## 3. A tokenizer is a pipeline, not merely `split()`

A production text-to-ID lifecycle commonly contains several coordinated stages:

1. **Normalization** — optional Unicode, case, accent, or whitespace transformations.
2. **Pre-tokenization** — proposes boundaries such as whitespace, punctuation, or byte-level regions.
3. **Token model** — applies a learned or fixed scheme such as BPE, WordPiece, Unigram, bytes, or characters.
4. **Post-processing** — inserts required special tokens and type/segment metadata.
5. **Numericalization** — maps pieces to IDs and returns offsets or other alignment data.
6. **Batch preparation** — pads or truncates sequences under an explicit policy.
7. **Decoding** — maps IDs back through tokenizer-specific rules.

The [Hugging Face Tokenizers pipeline documentation](https://huggingface.co/docs/tokenizers/main/pipeline) names four encoding stages—normalization, pre-tokenization, model, and post-processing. Its model/encoding supplies IDs and offsets; batching is commonly a downstream model-input step, and decoding is a separate inverse path. SentencePiece is another important design: it can train a subword model directly from raw sentences rather than requiring language-specific word pre-tokenization ([Kudo and Richardson, 2018](https://aclanthology.org/D18-2012/)).

### The tokenizer is part of the checkpoint

A model checkpoint does not merely expect “some BPE.” It expects an exact mapping and exact conventions:

- vocabulary entries and their integer IDs;
- normalization and pre-tokenization rules;
- merge ranks or token-model parameters;
- special-token strings, IDs, and insertion rules;
- byte/character fallback behavior;
- padding side, truncation policy, and maximum supported length;
- decoder behavior and version.

If token ID `417` named one piece during training and names another at inference, embedding row `417` now supplies the wrong learned vector. Even a tokenizer with the same vocabulary size is incompatible when its ID mapping or boundary rules differ.

### Special tokens are protocol fields

Common roles include beginning-of-sequence, end-of-sequence, padding, unknown, mask, and separator tokens. Their presence, spelling, order, and IDs are model-specific. Never assume that `[PAD]` exists, that padding ID is zero, or that beginning and end markers are required.

An unknown token also means different things under different designs. A word-level vocabulary may replace an unseen word with one unknown symbol. A character tokenizer may still encounter an unseen code point. A byte-complete tokenizer can represent arbitrary byte strings without an unknown token, but it may produce longer sequences.

### Encoding and decoding need tests, not faith

For a chosen tokenizer version, test:

```text
text → normalized text → pieces → IDs → decoded text
```

Exact round-trip equality is expected only if the contract promises reversibility. Lowercasing, whitespace cleanup, accent stripping, unknown replacement, and removal of special tokens can make decoding intentionally lossy.

---

## 4. Token granularity is a system trade-off

No unit wins on every axis.

![A comparison of byte, code-point or grapheme-like, word, and subword tokenization across coverage, vocabulary size, sequence length, and linguistic assumptions](assets/token-granularity-tradeoffs.svg)

*Figure: moving toward larger units often shortens common sequences but increases vocabulary and coverage risk. Original diagram for this module.*

Read each row as a bundle of trade-offs:

| Unit | Vocabulary | Sequence length | Coverage | Main engineering cost |
|---|---:|---:|---|---|
| UTF-8 byte | about 256 base values plus specials | usually longest | arbitrary bytes | more time steps; boundaries are not linguistic |
| Code point or character-like | larger than bytes | long | depends on alphabet/fallback | Unicode coverage and grapheme ambiguity |
| Whole word | potentially enormous | short for known words | poor for new/rare forms without fallback | rare words, morphology, names, vocabulary growth |
| Subword | controlled vocabulary | middle ground | depends on base alphabet/fallback | splits are corpus- and algorithm-dependent |

Byte-level models demonstrate that subword tokenization is not a law of nature. ByT5 processes bytes and documents both the robustness benefits and the longer-sequence cost ([Xue et al., 2021](https://arxiv.org/abs/2105.13626)). Whole-word and character systems can also be appropriate under particular data and latency constraints.

“Subword” names a family, not one algorithm:

- **BPE** greedily adds frequent adjacent merges.
- **WordPiece** selects a vocabulary using its own likelihood-inspired training criterion and commonly marks continuation pieces.
- **Unigram** begins with candidate pieces and removes pieces under a probabilistic objective, allowing alternative segmentations during training.

Do not infer the algorithm solely from how one displayed token looks. Boundary markers such as a leading-space encoding, `##`, or `▁` are tokenizer conventions, not universal properties of language.

### Vocabulary size and sequence length pull in opposite directions

A larger vocabulary can keep more strings whole and reduce `T`, but it enlarges the input table `V×D` and often the output vocabulary projection. Rare entries also receive fewer direct training occurrences. A smaller vocabulary reuses more pieces and reduces table size, but lengthens sequences. Later attention work grows strongly with sequence length, so tokenizer choices affect compute as well as linguistics.

The right comparison is measured on the deployment distribution:

- tokens per document and characters or bytes per token;
- rate and location of unknown/fallback pieces;
- tail latency and memory under the resulting lengths;
- task quality by language, script, domain, and input type;
- reversibility and offset correctness.

---

## 5. BPE learns frequent pieces, not guaranteed morphemes

Byte Pair Encoding began as a compression procedure and was adapted to represent rare words as sequences of subword units in neural translation ([Sennrich, Haddow, and Birch, 2016](https://arxiv.org/abs/1508.07909)). Its core training loop is simple:

1. represent each training item with symbols from a base alphabet;
2. count adjacent symbol pairs, weighted by corpus frequency;
3. choose the highest-ranked pair under a deterministic tie rule;
4. replace its occurrences with one merged symbol;
5. record the merge and repeat until the vocabulary or merge budget is reached.

The visual answers: **how does a repeated sequence become one reusable piece?**

![A deterministic toy BPE trace that counts adjacent pairs, chooses a tied pair by a stated rule, merges it, recounts, and grows a reusable chai piece](assets/bpe-merge-trace.svg)

*Figure: toy BPE training on a declared miniature corpus; counts change after every merge. Original diagram for this module.*

Consider a deliberately tiny corpus:

```text
"chai"      × 4
"wala"      × 3
"chaiwala"  × 2
```

With character symbols plus an end marker, the pair `c h` occurs six times: four in `chai` and two in `chaiwala`. Other pairs tie at six. A reproducible implementation must state how ties are broken. With the figure's first-seen rule, it merges `c+h→ch`, then `ch+a→cha`, then `cha+i→chai`, so the piece `chai` becomes reusable in both the standalone word and `chaiwala`.

This example shows frequency reuse, not linguistic proof. Given another corpus or merge budget, the learner might create `chaiw`, split `wala`, or preserve an apparently meaningless fragment. BPE is not a morphology parser.

### Training and encoding are different operations

Training produces an ordered merge table. Encoding new text starts from the same base symbols and applies the learned merge priorities. A merge that was never learned cannot be invented at inference time. The base alphabet and fallback policy decide whether arbitrary input remains representable.

Therefore:

- character-based BPE covers only its base characters unless it has an unknown/fallback route;
- byte-level BPE begins from byte coverage and can reconstruct arbitrary byte sequences;
- “BPE means no unknown tokens” is false without the coverage condition;
- merge pieces may cross intuitive morphological boundaries;
- exact pieces depend on normalization, pre-tokenization, corpus, vocabulary budget, and implementation.

### A tokenizer change is a model change

Adding a token or retraining merges is not a harmless prompt-processing edit. Existing IDs may move, new embedding rows need initialization, output-head alignment may change, and the model has not learned how to use the new segmentation. A safe vocabulary migration requires an explicit mapping, model-weight adaptation, training, and evaluation.

---

## 6. Multilingual and Hinglish tokenization must be measured

Avoid the shortcut “more pieces means the model does not understand the language.” Tokenization efficiency, pretraining coverage, model capacity, task data, orthography, and evaluation all interact.

For one fixed tokenizer, compare meaning-related messages such as:

```text
English:    UPI payment is pending
Hindi:      UPI भुगतान लंबित है
Hinglish:   UPI payment pending hai
```

Record the actual pieces, IDs, token count, characters per token, byte length, unknown/fallback behavior, and decoded result. Do not invent splits from visual intuition. A tokenizer may handle Latin text compactly, split Devanagari differently, or treat Romanized Hindi inconsistently because its vocabulary reflects its training corpus and design.

> **Desi intuition — three ways to report one UPI issue:** the support intent may be similar in English, Hindi, and Hinglish, yet the tokenizer can charge three different sequence-length “fares.” Measure the fares. Do not treat a longer ticket as proof that the downstream model cannot solve the complaint.

Controlled multilingual studies find that tokenizer coverage can materially affect downstream performance, while data and model factors also matter ([Rust et al., 2021](https://aclanthology.org/2021.acl-long.243/)). Treat token fertility—often measured as tokens per word or word-like unit—as a corpus-dependent diagnostic, not a universal language ranking. Word boundaries themselves are language-dependent, so characters or bytes per token may be a fairer companion metric.

Practical checks should include:

- native script, transliteration, code mixing, numbers, currency, emoji, and names;
- formal text versus chat spelling and repeated letters;
- average and high-percentile lengths, not only the mean;
- semantic task quality alongside token counts;
- the same tokenizer version and preprocessing across every comparison.

---

## 7. Batching adds rectangular shape—and explicit data loss risk

Tokenized examples have different lengths, while accelerator batches are rectangular. Choose a target length `T`, then pad shorter examples and possibly truncate longer ones.

```text
tokens:
[BOS, upi, pending, EOS, PAD]
[BOS, chai, kal, milega, EOS]

ids:                 [B,T] = [2,5]
valid-token metadata:[B,T] = [2,5]
```

The validity metadata marks which positions came from real input and which are padding. Some libraries name this field `attention_mask`; here it is only part of the tokenizer/batch contract. How a later layer consumes it belongs to Week 04.

Padding details are not cosmetic:

- left and right padding place real tokens at different position indices;
- a padding embedding being zero does not by itself prevent every downstream effect;
- special tokens may count toward the length budget;
- batching policy can change the amount of compute wasted on padding.

Truncation is semantic data loss. If the system cuts a support ticket before the transaction ID, removes the second half of a document pair, or drops the label-bearing suffix, no later model layer can recover that omitted text. The [Hugging Face padding and truncation documentation](https://huggingface.co/docs/transformers/main/pad_truncation) distinguishes padding and truncation strategies; a production pipeline must also log how often and where truncation occurs.

### Batch-contract checklist

Before sending IDs to a model, assert:

1. integer dtype and shape `[B,T]`;
2. every ID is in `[0,V)`;
3. special-token and padding IDs match the checkpoint;
4. lengths and validity metadata agree;
5. offsets are monotonic and within the intended source string;
6. truncation policy is explicit and measured;
7. decode behavior is understood for normal, unknown, and special tokens.

---

## 8. Embedding lookup: IDs choose rows; they are not measurements

Token ID `900` is not larger, closer, or more meaningful than token ID `12`. IDs are categorical addresses into a trainable table:

\[
E\in\mathbb{R}^{V\times D}.
\]

For IDs `I` with shape `[B,T]`, lookup gathers one row per ID:

\[
X_{tok}[b,t,:]=E[I[b,t],:] \,\in\mathbb{R}^{D},
\qquad
X_{tok}\in\mathbb{R}^{B\times T\times D}.
\]

Worked shape example:

```text
I       [B,T]   = [2,5]
E       [V,D]   = [12,4]
X_tok   [B,T,D] = [2,5,4]
parameters in E = V×D = 48
```

![Token IDs selecting rows from a V by D embedding table, producing B by T by D vectors, followed by two contexts that still share the same token-row component](assets/embedding-lookup-context-gap.svg)

*Figure: lookup changes categorical addresses into dense vectors but does not yet mix surrounding tokens. Original diagram for this module.*

Read the first half by following each ID to exactly one table row. The output adds a feature axis `D`; it does not alter `B` or `T`. The second half shows the limitation: repeated occurrences of the same ID retrieve the same token-row component before position and contextual processing are applied.

> **Desi intuition — PNR versus passenger record:** a PNR is an address used to fetch a record. PNR `900` is not “more passenger” than PNR `12`. Likewise, a token ID selects a row; the row contains the learned features.

### Lookup equals one-hot multiplication—without building the one-hot tensor

If `O` is the conceptual one-hot representation of IDs with shape `[B,T,V]`, then

\[
X_{tok}=OE.
\]

The equality is useful for reasoning: a one-hot row selects one row of `E`. Implementations use indexing because materializing `[B,T,V]` would waste memory and arithmetic. PyTorch describes `nn.Embedding` as a lookup table with `V` entries of width `D` ([PyTorch 2.6 `nn.Embedding`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Embedding.html)).

### Gradient flow through a lookup

During backpropagation through the lookup operation, gradient contributions accumulate into rows selected by the batch. Repeated IDs add contributions to the same row. A configured padding row can be excluded from lookup updates. Two qualifications matter:

- optimizers may store the gradient densely unless sparse gradients are explicitly supported and enabled;
- if the table is tied to an output projection, its output-side use can send gradient information beyond rows selected on the input side.

The table is normally initialized without human-readable meaning. It becomes useful through the training objective and surrounding model. “Embedding lookup” describes the operation; “semantic geometry” describes a possible learned result, not an initialization guarantee.

---

## 9. Distributional geometry: useful structure, not a coordinate mythology

Words or tokens used in related predictive contexts can acquire related vectors. Classic word-vector work demonstrated that learned spaces can capture useful semantic and syntactic regularities ([Mikolov et al., 2013](https://arxiv.org/abs/1301.3781)). That finding motivates geometric inspection, but it does not imply that every Transformer input table is a clean dictionary of meanings.

### Counts can also produce dense geometry

A transparent route from corpus statistics to dense vectors is:

1. build a word-context co-occurrence matrix `C`;
2. reweight associations with positive pointwise mutual information;
3. apply a truncated singular-value decomposition.

\[
\operatorname{PMI}(w,c)=\log\frac{p(w,c)}{p(w)p(c)},
\qquad
\operatorname{PPMI}(w,c)=\max(0,\operatorname{PMI}(w,c)).
\]

For PPMI matrix `M`, a rank-`D` factorization

\[
M\approx U_D\Sigma_D V_D^T
\]

provides compact coordinates such as `U_D Σ_D^(1/2)`. Exact weighting and factor choice vary. This construction is valuable because every stage can be inspected on a tiny local corpus; it also connects count-based and predictive embeddings. Levy and Goldberg show a formal relationship between skip-gram with negative sampling and factorization of a shifted PMI matrix ([NeurIPS 2014](https://proceedings.neurips.cc/paper_files/paper/2014/hash/feab05aa91085b7a8012516bc3533958-Abstract.html)).

### Cosine similarity compares direction

For nonzero vectors `x` and `y`,

\[
\cos(x,y)=\frac{x\cdot y}{\lVert x\rVert_2\lVert y\rVert_2}.
\]

Cosine removes vector magnitude and compares direction. That is sometimes useful, but it is a modeling choice—not a universal definition of semantic similarity. Dot product, Euclidean distance, learned metrics, normalization, layer choice, and task can change neighbor rankings.

The localized illustration below gives a historical geometric intuition.

![A two-dimensional illustration of country and capital vectors with approximately parallel relation arrows](assets/word-embedding-illustration.svg)

*Figure: idealized country–capital relationships by Fschwarzentruber, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Word_embedding_illustration.svg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). It is an illustration, not evidence that real Transformer token embeddings have two clean axes or exact vector equations.*

### Four caveats prevent bad conclusions

1. **A 2D plot is a projection.** PCA, t-SNE, or another method can distort global distance, density, and cluster separation.
2. **Analogy arithmetic is approximate and model-dependent.** A celebrated offset in one classic word space is not a law that every embedding table must satisfy.
3. **Individual dimensions usually lack simple names.** Useful information is distributed across directions and subspaces.
4. **The corpus leaves fingerprints.** Frequency, genre, historical patterns, and social bias affect the learned geometry. Word embeddings can encode harmful stereotypes rather than objective facts ([Bolukbasi et al., 2016](https://arxiv.org/abs/1607.06520)).

Use nearest neighbors and projections as diagnostics. Confirm any claim with task evaluation and subgroup analysis rather than treating an attractive plot as proof.

---

## 10. Static token rows are not contextual representations

Keep these representations separate:

| Representation | What stays fixed? | What can vary by context? |
|---|---|---|
| Token ID | vocabulary address | nothing; it is categorical |
| Transformer input token row | one learned row per token ID | token component is the same for every occurrence |
| Classic static word vector | one learned vector per word/item | no sentence-specific change |
| Position-aware input | token component plus a position signal | varies by position, not yet by surrounding meaning |
| Contextual hidden state | produced by learned sequence layers | varies with surrounding tokens and layer |

Suppose the same tokenizer emits the same token ID for `kal` in:

```text
kal gaya tha      # yesterday, inferred from past-tense context
kal jaunga        # tomorrow, inferred from future-tense context
```

The token-table lookup for `kal` begins from the same row. Position may change its input vector if the occurrence sits at another index, but position alone does not choose “yesterday” or “tomorrow.” A learned context mixer must combine surrounding evidence into later hidden states.

> **Desi intuition — the same `kal`, reconstructed from its neighbours:** the dictionary card is shared; `gaya tha` and `jaunga` provide different evidence. The contextual representation should differ even when the starting token row is the same.

Contextual layers make context dependence possible; they do not guarantee correct disambiguation. Training data, objective, capacity, and evaluation still decide whether the system learns the distinction. Contextual language representations became central in systems such as BERT, whose outputs depend on the full input sequence ([Devlin et al., 2019](https://aclanthology.org/N19-1423/)).

---

## 11. Content alone does not declare sequence order

Consider a sequence matrix `X:[T,D]` containing only token content. An **unmasked, content-only self-attention layer** applies the same learned rule at every position and compares content without an independent position label. If `P` is a permutation matrix that reorders tokens, the layer is permutation-equivariant:

\[
F(PX)=PF(X).
\]

This does not mean the output is numerically unchanged at every row. It means reordering inputs produces the corresponding reordering of outputs. The operation has no separate fact saying which row was first, fifth, or adjacent.

```text
Aman called Ravi
Ravi called Aman
```

The same token contents appear in a different order, and the event roles change. Content-only processing needs an order signal to distinguish them. A causal constraint can itself introduce directional structure, but that mechanism is separate and begins in Week 04; do not use it to blur the position contract.

The original diagram below answers: **what information changes when position is supplied?**

![Two sequences with the same content tokens, first treated as content-only rows and then combined with distinct position vectors so their ordered representations differ](assets/positional-order-signal.svg)

*Figure: position information breaks the ambiguity of a content-only sequence while leaving tensor width unchanged. Original diagram for this module.*

---

## 12. Absolute position methods: learned rows or fixed sinusoids

### Learned absolute positions

A learned table stores one vector per supported position:

\[
P_{learned}\in\mathbb{R}^{T_{max}\times D},
\qquad
X_0[b,t,:]=X_{tok}[b,t,:]+P_{learned}[t,:].
\]

It is simple and trainable, but its declared maximum length and checkpoint rows are part of the model contract. A model does not automatically know how to use unseen position IDs.

### Sinusoidal positions

The original Transformer proposed fixed sine and cosine waves at multiple frequencies ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)):

\[
PE(pos,2i)=\sin\left(\frac{pos}{10000^{2i/D}}\right),
\]

\[
PE(pos,2i+1)=\cos\left(\frac{pos}{10000^{2i/D}}\right).
\]

Here `pos` is the sequence index and `i` indexes a sine/cosine dimension pair. Small `i` changes faster across positions; larger `i` changes more slowly. The result has shape `[T,D]` and broadcasts across the batch:

```text
X_tok   [B,T,D]
PE      [T,D]
X_0     [B,T,D]   # X_tok + PE
```

The heatmap below gives a second view of the multi-frequency pattern.

![Heatmap of sinusoidal absolute position values across sequence positions and vector dimensions](assets/absolute-positional-encoding.png)

*Figure: absolute positional-encoding heatmap by Nils Blümer, via [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Absolute_positional_encoding.png), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Read the equations above as canonical; the heatmap only visualizes changing frequencies and phases, not token meaning or guaranteed long-context behavior.*

Why use paired waves?

- They add no learned position parameters.
- Different frequencies provide a structured signature for each position in the intended range.
- Angle-addition identities make a fixed offset expressible as a linear transformation within each sine/cosine pair.
- The function can be evaluated at indices beyond those seen in training.

The last point is often overstated. **Being mathematically evaluable at a longer position does not guarantee that a trained model will behave well at that length.** Data range, learned layers, numerical behavior, and evaluation still matter.

| Property | Learned absolute | Sinusoidal absolute |
|---|---|---|
| Parameters | `T_max×D` learned values | none |
| Where it enters | usually added to token vectors | added to token vectors |
| Maximum declared rows | fixed table | function can generate more rows |
| Long-length behavior | unseen rows require a strategy | computable, not guaranteed to generalize |
| Main appeal | flexible learned codes | fixed structured multi-frequency signal |

Modern architectures may instead place relative information in the later matching calculation or transform internal vectors according to position. RoPE, relative biases, and ALiBi belong to that later comparison. The only Week 03 takeaway is: **do not assume every model adds a position vector; inspect the checkpoint’s actual position method.**

---

## 13. The complete Week 03 tensor contract

For an additive absolute-position model, the whole handoff is:

```text
raw strings
   ↓ tokenizer contract
pieces + offsets + special-token metadata
   ↓ numericalization, padding, explicit truncation policy
token IDs                         [B,T]
valid-token metadata              [B,T]
   ↓ embedding lookup in E       E:[V,D]
token vectors X_tok               [B,T,D]
   + absolute position signal     [T,D]
position-aware inputs X_0         [B,T,D]
   ↓
next module: learned contextual mixing
```

At this boundary:

- text coverage and boundaries were chosen by the tokenizer;
- IDs are valid categorical addresses for this checkpoint;
- padding and truncation decisions are recorded;
- every position has a dense width-`D` vector;
- order information is available under the model’s declared method;
- the token component is still not a sentence-specific meaning;
- no attention score, contextual blend, or next-token probability has been computed yet.

### Debug from the outside inward

| Symptom | First checks |
|---|---|
| Garbled text or mismatched highlights | encoding, normalization, grapheme assumptions, offset coordinate system |
| Surprising pieces | tokenizer version, normalization, pre-tokenizer, merge/model files |
| Excessive length in one script | measured fertility/compression, training vocabulary coverage, normalization—not stereotypes |
| Index error in embedding lookup | ID dtype, minimum/maximum ID, vocabulary/checkpoint mismatch |
| Important suffix or transaction ID missing | truncation rate, side, maximum length, special-token budget |
| Padding appears as real content | padding ID, validity metadata, downstream mask contract |
| Same word sense assumed everywhere | static token row confused with contextual hidden state |
| Reordered sentence not represented correctly | absent or misaligned position IDs/method |
| Beautiful but misleading clusters | projection method, metric, corpus, layer, bias, and task validation |

### One-screen recall

```text
Visible character ≠ code point ≠ byte ≠ token.
Sparse counts are strong baselines, but bag of words loses order.
A tokenizer is a versioned pipeline, not a generic split rule.
BPE learns frequent adjacent merges; it does not promise morphemes or universal coverage.
Measure Hindi, English, and Hinglish behavior with the actual tokenizer.
IDs are addresses: [B,T] indexes E:[V,D] to produce [B,T,D].
Learned geometry is approximate, corpus-dependent, and capable of carrying bias.
Token rows are static starting components; contextual hidden states come later.
Content-only unmasked self-attention is permutation-equivariant, not invariant.
Absolute position can be learned or sinusoidal; computable length is not guaranteed usable length.
Week 03 ends at position-aware [B,T,D].
```

## Further learning

- [CS224N: Natural Language Processing with Deep Learning](https://web.stanford.edu/class/cs224n/) — structured reinforcement for word vectors and neural NLP.
- [The Illustrated Word2vec](https://jalammar.github.io/illustrated-word2vec/) — approachable visual intuition; keep the geometry caveats from §9 beside it.
- [Learning Word Embedding](https://lilianweng.github.io/posts/2017-10-15-word-embedding/) — compact bridges among count-based and prediction-based methods.
- [Hugging Face Tokenizers pipeline](https://huggingface.co/docs/tokenizers/main/pipeline) — implementation-oriented reference for the four encoding stages.

## Primary references

- [Unicode Standard Annex #29: Unicode Text Segmentation](https://www.unicode.org/reports/tr29/)
- [Introduction to Information Retrieval: Inverse document frequency](https://nlp.stanford.edu/IR-book/html/htmledition/inverse-document-frequency-1.html)
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
- [SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer](https://aclanthology.org/D18-2012/)
- [ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models](https://arxiv.org/abs/2105.13626)
- [How Good Is Your Tokenizer?](https://aclanthology.org/2021.acl-long.243/)
- [PyTorch 2.6 `nn.Embedding`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Embedding.html)
- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- [Neural Word Embedding as Implicit Matrix Factorization](https://proceedings.neurips.cc/paper_files/paper/2014/hash/feab05aa91085b7a8012516bc3533958-Abstract.html)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/)

---

[Previous: Neural networks](../02-neural-networks-from-scratch/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Companion lab](text-representations-to-attention-lab.ipynb) · [Interview guide](text-representations-to-attention-interview-qna.md) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Self-attention](../04-self-attention-from-scratch/README.md)
