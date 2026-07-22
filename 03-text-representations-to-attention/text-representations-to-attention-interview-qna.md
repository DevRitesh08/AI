# Text Representations to Attention — Interview Q&A

[Previous: Neural networks](../02-neural-networks-from-scratch/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Notes](text-representations-to-attention-notes.md) · [Lab](text-representations-to-attention-lab.ipynb) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Self-attention](../04-self-attention-from-scratch/README.md)

Use this file for active recall. Start with the **Short answer**, then expand through **Build the answer** only if asked. The boundary is deliberate: this guide ends with position-aware, still context-free vectors. Week 04 owns the mechanism that mixes information across positions.

---

## 1. What is the difference between a byte, a Unicode code point, a grapheme cluster, and a token?

**Short answer:** A byte is a storage unit, a Unicode code point is an abstract numbered symbol, a grapheme cluster approximates one user-perceived character, and a token is a model-specific text unit chosen by a tokenizer. None of these boundaries is guaranteed to match the others.

**Build the answer:** UTF-8 represents a Unicode scalar value with one to four bytes. A code point is written like U+0915. A visible character may contain several code points joined by combining marks or joiners, so user-facing operations should reason about grapheme clusters rather than assume one code point equals one character. A tokenizer may then group or split text according to its vocabulary and algorithm; byte-based tokenization may even begin below code-point boundaries. The Unicode Consortium defines grapheme clusters as a best-effort approximation to user-perceived characters and gives Indic and emoji examples in [Unicode Standard Annex #29](https://unicode.org/reports/tr29/); its [Unicode glossary](https://unicode.org/glossary/) defines UTF-8's one-to-four-byte encoding.

**Layman's answer:** The same message has several rulers: storage counts bytes, Unicode labels symbols, a reader sees characters, and a model sees its own learned pieces.

**Desi hook:** The visible Devanagari cluster `क्षि` is treated as one extended grapheme cluster in the Unicode standard, but it contains four code points: `क + ् + ष + ि`. “Four code points” and “one visible unit” can both be correct.

**Common trap:** “A Python string character, a Unicode character, and a visible character are always the same.” Iterating a string commonly exposes code points, not grapheme clusters.

**Implementation check:** For a test string, print `len(text)`, `len(text.encode("utf-8"))`, every `ord(ch)`, and grapheme-cluster boundaries from a Unicode-aware segmenter. Explain why the counts differ.

---

## 2. How do one-hot vectors, bag of words, and TF-IDF differ?

**Short answer:** A one-hot vector identifies one vocabulary item; bag of words summarizes a document with token counts or presence; TF-IDF reweights those document features using corpus rarity. All are usually `V`-dimensional and sparse, and bag-of-words variants discard token order.

**Build the answer:** For vocabulary size `V`, token `i` has one-hot vector `e_i \in \mathbb{R}^{V}`. It preserves identity but gives distinct tokens equal orthogonality and no learned similarity. A bag-of-words vector aggregates token occurrences into one document vector, so “Mary is quicker than John” and “John is quicker than Mary” can collide. TF-IDF changes feature weights, not the representation's order blindness. The [Stanford Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/html/htmledition/term-frequency-and-weighting-1.html) explicitly defines bag of words as retaining occurrence counts while ignoring exact order.

**Layman's answer:** One-hot points to one dictionary entry. Bag of words makes a grocery list with quantities. TF-IDF highlights list items that are unusual across many such lists.

**Common trap:** “TF-IDF understands meaning.” It can be an excellent lexical baseline, but reweighting counts does not create context, synonymy, or word order.

**Likely follow-up:** N-grams recover some local order by making phrases features, but they increase vocabulary size and sparsity and still have a fixed context window.

---

## 3. How is TF-IDF computed, and where can leakage enter?

**Short answer:** A common form is `\operatorname{tfidf}(t,d)=\operatorname{tf}(t,d)\log(N/\operatorname{df}(t))`, with implementation-specific smoothing and normalization. Fit the vocabulary and document frequencies on the training split only; fitting them on validation or test documents leaks corpus information.

**Build the answer:** Term frequency measures how much term `t` occurs in document `d`. Document frequency `\operatorname{df}(t)` counts training documents containing `t`, and inverse document frequency downweights terms common across the training corpus. Exact formulas vary: raw or log-scaled term frequency, smoothed IDF, and L1/L2 normalization are all legitimate variants, so state the convention. The [Stanford TF-IDF chapter](https://nlp.stanford.edu/IR-book/html/htmledition/tf-idf-weighting-1.html) explains why weights rise for locally frequent but corpus-rare terms; [`TfidfVectorizer`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) documents smoothing, sublinear TF, n-grams, and normalization.

If `fit_transform` sees the full dataset before splitting, test-set vocabulary and document frequencies influence training features. The safe flow is `fit(train_text)`, then `transform(train_text)`, `transform(validation_text)`, and `transform(test_text)`.

**Layman's answer:** First learn which words are ordinary or unusual from the practice papers only. Looking at the final exam before assigning rarity scores gives away information.

**Desi hook:** If “UPI” appears in every payment-support ticket, it is not very discriminative. A rare merchant-error code may carry more IDF weight, but rarity alone still does not prove relevance.

**Implementation check:** Put the vectorizer inside a training pipeline or fold so that every cross-validation split learns its own vocabulary and IDF.

---

## 4. When would you choose word-, character-, subword-, or byte-level tokenization?

**Short answer:** Choose by measured trade-offs among vocabulary size, sequence length, coverage, robustness, language mix, latency, and task. Words give short sequences but poor open-vocabulary coverage; characters and bytes improve coverage but lengthen sequences; subwords are a practical compromise, not a universal optimum.

**Build the answer:**

| Unit | Main advantage | Main cost or risk |
|---|---|---|
| Word | Short, readable sequences for known words | Large vocabulary, morphology duplication, unknown words |
| Code point / character | Fine-grained coverage and spelling signal | Longer sequences; “character” is Unicode-sensitive |
| Subword | Frequent strings stay compact while rare strings decompose | Fragmentation varies by corpus and need not follow morphology |
| UTF-8 byte | Fixed 256-symbol base can represent arbitrary encoded text | Non-ASCII text may use multiple bytes per code point, increasing length |

Subword methods address the open-vocabulary problem by representing rare forms as smaller units, as shown by [Sennrich, Haddow, and Birch](https://aclanthology.org/P16-1162/). Byte-level models can simplify preprocessing and improve noise robustness, but their sequences are longer and have training/inference trade-offs, as measured in [ByT5](https://aclanthology.org/2022.tacl-1.17/). “Byte-level BPE” is not the same as pure byte tokenization: it begins with byte coverage and then learns larger merged pieces.

**Layman's answer:** Whole words are large tiles, characters are tiny tiles, subwords use common medium tiles, and bytes are universal raw building blocks. Finer tiles fit anything but require more pieces.

**Common trap:** “Subword means no unknown token.” That is guaranteed only when the base alphabet, byte fallback, or another coverage mechanism can represent every input after normalization.

**Likely follow-up:** Compare token counts and task accuracy on the actual traffic distribution rather than declaring one granularity best in the abstract.

---

## 5. Walk through BPE, and state what it does not guarantee.

**Short answer:** Byte-pair encoding starts from base symbols, repeatedly counts adjacent pairs in the training corpus, and merges a selected frequent pair until it reaches a merge or vocabulary budget. It learns frequent chunks; it does not guarantee morphemes, semantic units, balanced multilingual efficiency, or unknown-free coverage.

**Build the answer:** Suppose the weighted corpus contains `low`, `lower`, and `lowest`. Start from base symbols, count adjacent pairs, merge the most frequent pair, update counts, and repeat. Training produces an ordered merge list. Encoding starts from the same base segmentation and applies only learned merges in rank order. Deterministic tie-breaking matters for reproducibility. The adapted BPE algorithm and its rare-word motivation are described in [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/).

The algorithm optimizes frequency/compression behavior, not linguistic analysis. A piece may resemble a prefix or root because frequent patterns often align with morphology, but that is an observed outcome, not a contract. Coverage still depends on the starting alphabet and fallback behavior.

**Layman's answer:** Keep stapling the adjacent symbol pair that appears most often. Useful chunks emerge from repetition, but the stapler does not understand grammar.

**Desi hook:** A corpus containing `chai`, `chaiwala`, and `chaipatti` may learn `chai` as a piece. If a different pair is more frequent, BPE will merge that instead; it is counting, not consulting a Hindi dictionary.

**Common trap:** Expanding “BPE” as byte-pair encoding does not imply every modern BPE tokenizer begins from raw bytes; implementations may start from characters or use byte-level preprocessing.

**Implementation check:** Test deterministic tie-breaking, unseen text, empty text, repeated spaces, Unicode normalization variants, and `decode(encode(text))` under the tokenizer's declared normalization contract.

---

## 6. What stages belong to a production tokenizer pipeline?

**Short answer:** A tokenizer is more than a split function: it commonly performs normalization, pre-tokenization, a trained tokenization model, post-processing with special tokens, ID mapping, and decoding while tracking offsets back to source text.

**Build the answer:** The Hugging Face [tokenization pipeline](https://huggingface.co/docs/tokenizers/main/pipeline) separates four encoding stages:

1. normalization of raw text;
2. pre-tokenization into preliminary spans;
3. a model such as BPE, WordPiece, Unigram, or WordLevel that creates pieces and IDs;
4. post-processing such as adding boundary tokens.

Encoding then exposes IDs and may retain alignment metadata such as offsets. Decoding is a separate inverse path from IDs or pieces toward text; it is not a fifth encoding stage.

This separation matters because normalization can be lossy. Lowercasing, accent removal, compatibility normalization, or whitespace rewriting may prevent exact reconstruction of the original string even when token decoding is correct. [SentencePiece](https://aclanthology.org/D18-2012/) shows that a subword model can instead train directly from raw sentences without assuming whitespace-delimited words.

**Layman's answer:** It is an assembly line: clean carefully, mark initial boundaries, cut with learned rules, attach required labels, number the pieces, and keep a map back to the original package.

**Common trap:** “Round-trip succeeded, so offsets must be correct.” Decoding normalized text and mapping predictions to the user's original characters are separate tests.

**Likely follow-up:** Offset mappings are essential when a token-level prediction must highlight the exact original span, such as an entity in a support message.

---

## 7. Why must a tokenizer be versioned with its model checkpoint?

**Short answer:** Model row `i` was trained for the token assigned ID `i` by one exact tokenizer pipeline. Changing vocabulary order, merge rules, normalization, or special-token IDs changes what those rows mean, even when vocabulary size stays unchanged.

**Build the answer:** The checkpoint's input embedding matrix is indexed by token IDs. Therefore, the serving contract includes at least:

- token-to-ID mapping and vocabulary;
- normalization and pre-tokenization rules;
- BPE merge ranks or the equivalent trained tokenizer model;
- post-processing and special-token IDs;
- padding/truncation policy and artifact version or checksum.

The [Hugging Face custom-tokenizer guide](https://huggingface.co/docs/transformers/custom_tokenizers) notes that `tokenizer.json` captures vocabulary, merges, and the full pipeline configuration. If a tokenizer assigns ID 42 to a different piece, row 42 does not acquire the new meaning automatically. Adding tokens may also require resizing the embedding table and training the new rows.

**Layman's answer:** The ID is an address, not a meaning. Keeping the building but replacing its address directory sends every delivery to the wrong resident.

**Desi hook:** An IRCTC seat number is useful only with the matching coach chart. Seat 42 under another chart can name a different passenger; the number alone is not the contract.

**Implementation check:** Load model and tokenizer as one versioned artifact; assert vocabulary size, key special IDs, normalization tests, and a tokenizer checksum before serving.

---

## 8. How should special tokens, padding, truncation, and offsets be handled?

**Short answer:** Treat them as explicit data contracts. Special tokens have declared roles and IDs, padding makes variable sequences rectangular, truncation irreversibly removes content, and offsets map model pieces back to source spans. None should rely on an unexplained default.

**Build the answer:** A batch of variable-length ID lists becomes `[B,T]` after choosing a padding side and a maximum `T`. Keep original lengths or equivalent padding metadata for later computation. Record whether truncation keeps the left, right, or a task-specific window, because the discarded text cannot influence the result. Special tokens may mark boundaries or task roles, but their names and IDs are model-specific.

In PyTorch, [`nn.Embedding`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Embedding.html) can designate `padding_idx` so that the padding row receives no gradient contribution from that lookup. That does **not** by itself exclude padded positions from every later operation or from a task loss; those are separate responsibilities. Attention-mask mechanics are intentionally deferred to Week 04.

**Layman's answer:** Padding fills empty seats so every row has equal length; truncation closes the gate after a limit; offsets keep the claim ticket for each original text span.

**Common trap:** Assuming zero is always the padding ID or that right-padding is always correct. Both are checkpoint and architecture contracts.

**Implementation check:** For every encoded sample, verify special-token placement, valid ID range, retained offsets, original length, padded length, and an explicit record of any truncated span.

---

## 9. How would you evaluate a tokenizer for multilingual and code-mixed traffic?

**Short answer:** Evaluate it on representative production text using coverage, round-trip behavior, token expansion, truncation rate, latency, and downstream quality—reported per language, script, and code-mixed slice, including tail cases.

**Build the answer:** Useful diagnostics include tokens per byte, code point, grapheme cluster, and word-like span; unknown or fallback rate; average and percentile sequence length; fraction truncated at the model limit; encode/decode latency; and offset correctness. Slice by script, transliteration, emoji, URLs, names, numbers, code, spelling noise, and combinations seen in traffic. Weight the aggregate by expected traffic, but keep worst-slice metrics so a large English slice cannot hide severe fragmentation elsewhere.

Byte-level coverage can remove unknown characters, yet non-ASCII scalar values require multiple UTF-8 bytes and may still produce longer sequences. [ByT5](https://aclanthology.org/2022.tacl-1.17/) documents this broader coverage-versus-sequence-cost trade-off rather than claiming byte models are free.

**Layman's answer:** Do not test a road only with sedans on a sunny day. Measure the vehicles and weather your road will actually carry.

**Desi hook:** Compare `Kal ₹500 UPI se bhej dena yaar`, its Devanagari version, merchant handles, pin codes, and misspelled delivery addresses. Report how many tokens each needs; do not use Hinglish as one decorative demo.

**Likely follow-up:** For an intrinsic comparison, run each tokenizer on the same held-out corpus. For end-to-end quality, use separately trained or correctly adapted compatible models under matched data, context, and compute budgets—never swap an incompatible tokenizer into one frozen checkpoint.

---

## 10. Why are token IDs addresses rather than numerical features?

**Short answer:** Token IDs are arbitrary categorical indices. ID 900 is not “larger,” closer, or more meaningful than ID 12; arithmetic on raw IDs imposes a false ordinal structure.

**Build the answer:** A tokenizer's bijection between pieces and IDs can be permuted without changing the symbolic problem, provided the corresponding embedding rows are permuted identically. That invariance proves that numeric magnitude is not semantic. Feeding a scalar ID directly into a linear layer makes the model assume differences such as `900-12` carry meaning. Use one-hot representation conceptually or an embedding lookup operationally.

**Layman's answer:** Library card 900 is not a bigger book than library card 12. The number tells you where to look.

**Common trap:** Sorting tokens by ID and interpreting nearby IDs as similar. Any local pattern is an artifact of how that tokenizer assigned indices, not a reliable semantic metric.

**Likely follow-up:** Frequency-based vocabulary construction may correlate some ID ranges with frequency, but that still does not make ID distance a valid feature.

---

## 11. Derive embedding lookup shapes, parameter count, and one-hot equivalence.

**Short answer:** With vocabulary `V` and width `D`, an embedding table `E` has shape `[V,D]` and `VD` trainable values. IDs `[B,T]` index rows to produce `[B,T,D]`. Looking up ID `i` equals `e_i^\top E`, but gathering a row avoids materializing the `V`-dimensional one-hot vector.

**Build the answer:** Let `I` be integer IDs:

\[
E \in \mathbb{R}^{V\times D},\qquad
I \in \{0,\ldots,V-1\}^{B\times T},\qquad
X=E[I]\in\mathbb{R}^{B\times T\times D}.
\]

For one position with ID `i`,

\[
\operatorname{Embedding}(i)=E_{i,:}=e_i^\top E.
\]

If `V=32{,}000` and `D=768`, the table has `24{,}576{,}000` parameters. Batch size and sequence length change activation memory and lookup work, not the parameter count. PyTorch documents [`nn.Embedding`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Embedding.html) as a lookup table with weight shape `(V,D)`.

**Layman's answer:** The ID selects one row from a table. A one-hot vector would scan every row with zeros except the chosen one; lookup goes directly to it.

**Common trap:** Using a floating-point ID tensor. Embedding indices must be an integer index dtype and satisfy `0 <= i < V`.

**Implementation check:** Compare `embedding(ids)` with `one_hot(ids, V).float() @ embedding.weight` on a tiny vocabulary and assert equal values and shape `[B,T,D]`.

---

## 12. Which embedding rows receive gradients?

**Short answer:** Selected rows whose lookup outputs influence the loss receive gradient contributions; repeated IDs accumulate contributions. Unselected rows receive no lookup-derived contribution, and a configured `padding_idx` is excluded from those gradients.

**Build the answer:** Embedding lookup is row selection, so backward routes each nonzero upstream gradient to its source row. If ID 7 appears five times and all five outputs affect the loss, those contributions sum into row 7 according to the loss reduction; an ignored or disconnected occurrence can contribute zero. With the usual dense gradient representation, `weight.grad` may still have shape `[V,D]`, but untouched rows are zero. Setting `sparse=True` can produce a sparse gradient, although only a limited set of optimizers supports it. The exact `padding_idx` and sparse-gradient behavior are documented by [PyTorch](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Embedding.html).

**Layman's answer:** Only dictionary entries opened during this batch receive correction notes; opening the same entry repeatedly stacks its notes.

**Common trap:** “Only one row updates per sequence.” The number of affected rows is the number of distinct non-padding IDs that influence the loss, not the batch size.

**Implementation check:** Use IDs `[[1,2,2,0]]` with `padding_idx=0`, sum the outputs, call backward, and inspect gradient norms. Rows 1 and 2 should be nonzero, row 0 and unseen rows zero; row 2's gradient reflects two occurrences.

---

## 13. Distinguish a token-table row, a static word embedding, and a contextual hidden state.

**Short answer:** A token-table row is a learned input parameter selected solely by token ID; a static word embedding is one fixed learned vector per vocabulary item, often trained separately; a contextual hidden state is computed for one token occurrence from its surrounding sequence and can differ across contexts and layers.

**Build the answer:** The same token ID always retrieves the same input row at a fixed checkpoint, regardless of sentence. A pretrained static model such as classic Word2Vec or GloVe similarly gives one vector per listed word or piece. A contextual representation is an activation, not a permanent vocabulary row: its value depends on the context permitted by the architecture and mask, plus position, model parameters, and layer. [ELMo](https://aclanthology.org/N18-1202/) explicitly motivates contextual representations as a way to model how word use varies across linguistic contexts, including polysemy.

**Layman's answer:** The token row is a person's saved contact card. A contextual state is what that person says in this particular meeting after hearing the room.

**Desi hook:** Romanized Hindi `kal` can refer to yesterday or tomorrow depending on the sentence. The lookup row for the token does not decide the sense; context-dependent processing must do that later.

**Common trap:** Calling the raw output of `nn.Embedding` contextual because it appears inside a larger language model.

**Likely follow-up:** During training, the table row changes across optimizer steps; during one forward pass, it still does not change merely because neighboring tokens differ.

---

## 14. How do dense embeddings acquire useful geometry?

**Short answer:** Geometry is learned from an objective and data, not supplied by token IDs. Tokens that must behave similarly to reduce the loss can acquire useful directions and neighborhoods, but the result reflects the objective, corpus, capacity, and optimization.

**Build the answer:** The distributional idea is that linguistic items used in similar contexts often support similar representations. Count-based approaches derive geometry from co-occurrence statistics; [GloVe](https://nlp.stanford.edu/projects/glove/) learns from aggregated global word-word co-occurrence. Prediction-based approaches such as [Word2Vec](https://arxiv.org/abs/1301.3781) learn vectors useful for predicting a word from context or context from a word. In a neural language model, the token table can instead be trained jointly with the network and its sequence objective; [Bengio et al.](https://www.jmlr.org/papers/v3/bengio03a.html) describe learning a distributed word representation together with a word-sequence probability function.

Randomly initialized rows contain no earned semantics. Similarity is also task-relative: antonyms can be close because they occur in similar syntactic contexts, and rare items may be poorly estimated.

**Layman's answer:** A map becomes useful because training repeatedly pulls items into arrangements that help solve a task. The original row numbers do not draw the map.

**Common trap:** “Every nearby pair is synonymous.” Embeddings can encode topical relatedness, syntax, frequency effects, stereotypes, or task-specific interchangeability—not one pure notion of meaning.

---

## 15. When should you use cosine similarity rather than a dot product or Euclidean distance?

**Short answer:** Cosine compares direction after removing scale, dot product combines direction and norm, and Euclidean distance measures absolute displacement. Choose the metric that matches the training objective and application; none is automatically the semantic metric.

**Build the answer:** For nonzero vectors `x` and `y`,

\[
\cos(x,y)=\frac{x^\top y}{\lVert x\rVert_2\lVert y\rVert_2}.
\]

Cosine is useful when vector magnitude is nuisance variation. If vectors are L2-normalized, ranking by cosine equals ranking by dot product. Raw dot products may favor large-norm vectors, while Euclidean distance is sensitive to scale; for unit vectors, squared Euclidean distance equals `2-2\cos(x,y)`. A zero vector has undefined cosine similarity and needs explicit handling. Scikit-learn documents the normalized-dot-product relationship in its [cosine-similarity API](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html).

**Layman's answer:** Cosine asks whether two arrows point the same way. Dot product also rewards arrow length. Euclidean distance asks how far apart their tips are.

**Common trap:** Normalizing “because embeddings use cosine” without checking whether vector norms carry signal or whether the model was trained for that comparison.

**Implementation check:** Normalize database and query vectors once, guard near-zero norms, and compare top-k results against an unnormalized dot-product baseline.

---

## 16. What can 2D projections, vector analogies, and embedding bias legitimately tell you?

**Short answer:** They are diagnostic evidence, not literal explanations. Projections distort high-dimensional geometry, analogy arithmetic is approximate and model-dependent, and learned neighborhoods can reproduce corpus biases.

**Build the answer:**

- **Projection:** PCA preserves directions of greatest linear variance, not every pairwise distance or neighborhood. A 2D cluster is a view of the data, not proof of a clean semantic axis.
- **Analogy:** Relations such as `king-man+woman\approx queen` can emerge in some static embeddings, as studied in the [Word2Vec work](https://arxiv.org/abs/1301.3781), but success depends on corpus, objective, vocabulary, normalization, search method, and exclusions. It is not an algebraic law of language.
- **Bias:** Distributional learning also captures unwanted associations present in text. [Bolukbasi et al.](https://papers.nips.cc/paper/2016/hash/a486cd07e4ac3d270571622f4f316ec5-Abstract.html) demonstrate gender stereotypes in widely used word embeddings and show why blind reuse can amplify them.

Individual dense coordinates usually do not have stable human labels such as “royalty dimension.” Interpret geometry through controlled tests and downstream impact, not a pretty scatter plot.

**Layman's answer:** A folded tourist map, a successful word puzzle, and a biased neighborhood each reveal something about the terrain—but none is the terrain itself.

**Likely follow-up:** Audit both intrinsic associations and downstream errors by relevant population slices; a debiasing score alone does not establish application fairness.

---

## 17. What does permutation equivariance mean for a content-only sequence mixer?

**Short answer:** If a sequence operation has no position-dependent signal and applies the same rule at every position, permuting input rows permutes output rows in the same way: `F(PX)=P\,F(X)`. That is equivariance, not invariance.

**Build the answer:** Let `P` be a permutation matrix over the sequence dimension. A content-only self-attention layer without positional signals or position-dependent masks is permutation-equivariant: it can compare content, but it cannot assign an intrinsic meaning to “first,” “previous,” or “three places away.” If a symmetric pooling operation later collapses the sequence, that pooled result may become permutation-invariant. The original Transformer therefore injects position information because it contains neither recurrence nor convolution; see section 3.5 of [Attention Is All You Need](https://proceedings.neurips.cc/paper/7181-attention-is-all-you-need.pdf).

**Layman's answer:** Shuffle numbered-free cards before applying the same card rule and the answers shuffle with the cards. Nothing says which card was originally first.

**Common trap:** Saying a shuffled sentence produces identical per-position outputs. The stronger precise statement is that outputs reorder consistently; an order-insensitive aggregate may then be identical.

**Likely follow-up:** Adding absolute position vectors breaks this symmetry because row content now includes which position it occupies.

---

## 18. Compare sinusoidal and learned absolute position representations.

**Short answer:** Sinusoidal positions are fixed multi-frequency vectors with zero learned parameters; learned absolute positions use a trainable `[T_{\max},D]` table. Both provide position-specific input, but they differ in flexibility, parameter cost, and behavior beyond trained lengths.

**Build the answer:** For even model width `D`, the original fixed encoding is

\[
\operatorname{PE}(p,2i)=\sin\!\left(\frac{p}{10000^{2i/D}}\right),\qquad
\operatorname{PE}(p,2i+1)=\cos\!\left(\frac{p}{10000^{2i/D}}\right).
\]

Low-index pairs change faster; high-index pairs change more slowly. For a batch, `PE[:T]` has shape `[T,D]` or `[1,T,D]` and broadcasts over `B` when added to token vectors `[B,T,D]`. A learned absolute table adds `T_{\max}D` parameters and can adapt its positions to training data, but it has no row beyond `T_{\max}` without an extension strategy. Fixed sinusoids can be evaluated at unseen indices; that mathematical availability does not guarantee good long-context generalization.

Even `D` gives complete sine/cosine pairs. A robust odd-width implementation can fill every even channel and only the available odd partners, or reject odd widths with a clear contract; it must not overrun a slice silently.

The original paper reports similar results for learned and sinusoidal versions and selected sinusoids partly for possible length extrapolation; see [section 3.5](https://proceedings.neurips.cc/paper/7181-attention-is-all-you-need.pdf).

**Layman's answer:** Fixed positions use a preprinted coordinate grid. Learned positions give every seat a trainable name tag. The second adapts, while the first can be calculated at new coordinates.

**Common trap:** Claiming each sinusoidal position is guaranteed unique for arbitrary floating-point lengths or that sinusoids guarantee extrapolation quality.

**Implementation check:** Assert shape `[1,T,D]`, correct device and dtype, `\sin(0)=0` on even channels, `\cos(0)=1` on odd channels, faster variation at lower channel indices, and an explicit test or error contract for odd `D`.

---

## 19. Trace the full shape path and debug a broken text-to-vector pipeline.

**Short answer:** Variable text becomes pieces and offsets, then padded IDs `[B,T]`, embedding output `[B,T,D]`, and position-aware input `[B,T,D]`. Debug each boundary by checking artifact version, IDs, dtype, shapes, padding/truncation metadata, and broadcasting.

**Build the answer:** With `B=2`, padded length `T=6`, vocabulary `V=10{,}000`, and width `D=64`:

1. raw strings: two variable-length values;
2. tokens and offsets: variable lists per value;
3. IDs: `[2,6]` integer tensor with `0 <= id < 10,000`;
4. table: `E:[10{,}000,64]`;
5. lookup: `X=E[IDs]:[2,6,64]`;
6. absolute positions: `P:[1,6,64]`;
7. sum: `X+P:[2,6,64]`.

If lookup raises an index error, inspect tokenizer/checkpoint mismatch and ID range. If addition fails, inspect whether position and batch axes were reversed. If output silently looks wrong, check a broadcast that passed syntactically, padding metadata, truncation, Unicode normalization, and special-token placement. [`nn.Embedding`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.Embedding.html) supplies the lookup contract; the [tokenizer pipeline](https://huggingface.co/docs/tokenizers/main/pipeline) supplies the text-to-ID boundary.

**Layman's answer:** Check every transfer receipt: original parcel, cut pieces, numbered bins, selected table rows, and added seat coordinates. A valid final box shape does not prove the right parcel travelled.

**Common trap:** Checking only `tensor.shape`. A tensor can have the expected shape while IDs use the wrong vocabulary or offsets point into normalized rather than original text.

**Implementation check:** Add assertions for tokenizer version/hash, integer dtype, ID bounds, expected special IDs, output shape, finite values, padding-row behavior, and position broadcasting.

---

## 20. After token embeddings and position information are added, what is still missing?

**Short answer:** Each position has token identity features and an absolute location, but its vector has not yet been updated using the other token occurrences in this sequence. It remains unable to resolve context-dependent senses or relationships by itself.

**Build the answer:** At a fixed checkpoint, the same token ID at the same absolute position starts with the same `token\ row + position\ vector` across sentences. Neighboring tokens are present in other rows, but no cross-position computation has yet changed this row. The remaining need is a learned, differentiable context mixer that lets each position construct a sequence-conditioned hidden state. That is why a raw embedding row and a contextual representation are different; [contextual word-representation work](https://aclanthology.org/N18-1202/) makes this distinction explicit.

Week 04 begins exactly here. It will define how positions exchange information and verify that mechanism from scratch. This guide intentionally stops before its projections, scoring, normalization, masks, or multiple-head variants.

**Layman's answer:** Every person now has a name badge and seat number, but nobody has heard the conversation. Context appears only after information can move across the room.

**Common trap:** “Positional encoding makes embeddings contextual.” It distinguishes locations; it does not inspect neighboring content.

**Likely follow-up:** Position-align the ambiguous token—for example, “the river bank” and “the money bank.” Its lookup row and absolute-position addition match; only later context mixing can make the two occurrence states sentence-specific.

---

## High-recall closing map

```text
raw Unicode
  -> declared normalization and segmentation
  -> tokens + offsets
  -> token IDs [B,T]          # categorical addresses
  -> embedding lookup [B,T,D] # learned row features
  -> + absolute position      # identity plus location
  -> still missing: sequence-conditioned interaction
```

The interview spine is: **units → information retained → tokenizer contract → lookup shapes → learned geometry → position symmetry → precise remaining gap**.

[Back to module guide](README.md) · [Read the notes](text-representations-to-attention-notes.md) · [Run the lab](text-representations-to-attention-lab.ipynb) · [Continue to self-attention](../04-self-attention-from-scratch/README.md)
