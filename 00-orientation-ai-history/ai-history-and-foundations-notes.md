# AI Fundamentals: Learning, Machine Learning, Transformers, and LLMs

These notes build one continuous mental model:

```mermaid
flowchart TD
    A["Intelligence: achieve goals and adapt"] --> B["Artificial intelligence"]
    B --> C["Hand-written rules, search, and planning"]
    B --> D["Machine learning: learn from data"]
    D --> E["Classical machine learning"]
    D --> F["Deep learning"]
    F --> G["Language representations"]
    G --> H["RNNs and sequence models"]
    H --> I["Transformers and attention"]
    I --> J["Large language models"]
    J --> K["Instruction tuning and preference alignment"]
    K --> L["Multimodal systems and agents"]
```

The central theme is not that each newer method makes the older one useless. Each method handles a different kind of uncertainty, scale, and structure.

---

## 1. Learning, knowledge, and intelligence

### What it is

**Learning** is a change in a system caused by experience that improves its performance on a task. Tom Mitchell's operational definition separates three pieces:

- **Task, (T):** what the system must do.
- **Performance measure, (P):** how success is measured.
- **Experience, (E):** the data or interactions from which it learns.

A spam filter learns if experience with email examples improves its performance on previously unseen email. `Better recall on the training examples alone is not enough` the system must generalize to new data, not just memorize the training set.

**Knowledge** is information or skill that can guide action. It may be explicit, such as a tax rule, or tacit, such as recognizing a familiar face. Explicit knowledge can often be written as symbols. Tacit knowledge is usually easier to demonstrate than to enumerate.

**Intelligence** is the capacity to select and adapt actions that achieve goals across situations. It is not one capability. Perception, memory, reasoning, learning, planning, and transfer can all contribute.

“Narrow AI” describes systems built or trained for bounded task families. **Artificial general intelligence (AGI)** usually means much broader, human-comparable competence and transfer, but no single technical definition or accepted test exists. Modern general-purpose models can perform many tasks without thereby settling whether they are general intelligence.

### Why it exists

These distinctions stop three common mistakes:

1. Storing examples is not automatically learning.
2. Producing one correct output is not evidence of broad intelligence.
3. A system can behave intelligently on a narrow task without possessing general intelligence.

AI needs learning because much useful knowledge cannot be captured as a complete rulebook. A person can recognize thousands of chairs without being able to write rules that cover every angle, material, lighting condition, and unusual design.

### How it actually works

Most learning systems implement some version of an error-correction loop:

```mermaid
flowchart LR
    X["Input or state"] --> M["Current model or policy"]
    M --> Y["Prediction or action"]
    Y --> E["Error, feedback, or reward"]
    E --> U["Update"]
    U --> M
```

For supervised learning, a parameterized model $f_w(x)$ predicts $\hat y$ from input $x$. A loss function compares $\hat y$ with target $y$, and an optimizer changes parameters $w$ to reduce average loss:

$$w \leftarrow w - \alpha \nabla_w \mathcal{L}(w)$$

Here, α is the learning rate. The important outcome is **generalization**: useful performance on data that did not participate in parameter updates. Google defines generalization as correct prediction on new, previously unseen data and contrasts it with overfitting ([Google ML glossary](https://developers.google.com/machine-learning/glossary/fundamentals)).

Transfer is one useful sign of breadth: can a capability learned in one setting help in a different setting? It is evidence about generality, not a complete intelligence test.

> **In plain English:** Memorization is keeping an answer key. Learning is discovering a method that still works when the exam questions change.

### Where it is used in practice

- Classification systems learn mappings from features to labels.
- Recommendation systems learn preferences from interactions.
- Language models learn distributions over token sequences.
- Reinforcement-learning agents adapt actions from rewards and penalties.

---

## 2. Artificial intelligence, rule-based systems, and machine learning

### What it is

**Artificial intelligence** is the broader science and engineering of constructing systems that perform tasks associated with intelligent behavior. AI includes learning and non-learning methods .

**Rule-based AI** represents knowledge explicitly, often as `IF condition THEN conclusion/action` rules. An inference engine matches facts against rules to derive conclusions.

**Machine learning** is a a family of methods in which a model's behavior is fitted from data or interaction rather than exhaustively specified for every input. so the model can generalize to new inputs. 
interactions in ml mean that the system can learn from feedback, rewards, or other signals that indicate how well it is performing.

The terms form a hierarchy of scope:

```text
Artificial intelligence
├── Rule-based systems, search, and planning
└── Machine learning
    ├── Classical ML: linear models, trees, SVMs, k-NN, Naive Bayes
    └── Deep learning: multilayer neural networks
        └── Large language models: large neural language models, usually Transformers
```

### Why it exists

Rule-based systems are a good match when rules are stable, complete, and auditable. They break down when the domain contains ambiguity, continuous variation, or too many interacting exceptions. This is the **knowledge-acquisition bottleneck**: experts must state and maintain every relevant rule.

Machine learning addresses that bottleneck by fitting statistical regularities from examples. It does not remove the need for human engineering. Humans still define the objective, collect data, choose representations and model families, evaluate failures, and decide whether the result is safe to deploy.

### How it actually works

A rule-based system separates a **knowledge base** from an **inference procedure**:

This means that the system can reason about new situations without having seen them before, as long as the rules cover the relevant conditions. The inference procedure applies logical reasoning to derive conclusions from the known facts and rules.

```text
Facts + rules -> matching/inference -> conclusion or action
```

An ML system instead estimates parameters:

Here in ML, the model is a function with parameters(ex. weights and biases) that are adjusted based on training data. The optimization process minimizes a loss function that measures how well the model's predictions match the training data. Once trained, the model can make predictions on new inputs.

```text
Training data + objective + optimization -> fitted model
Fitted model + new input -> prediction
```

This difference changes the failure mode. A faulty rule can often be traced directly. A learned model spreads behavior across many parameters, so failures are usually diagnosed statistically using data slices, metrics, and error analysis.

MYCIN is a historical expert-system example: it used explicit rules to reason about bacterial infections and treatments. Its narrow-domain performance showed the value of encoded expertise, while deployment and maintenance concerns illustrated why a strong demonstration does not automatically become a robust operational system.

Classical ML algorithms use different assumptions rather than forming a simple best-to-worst ranking:

| Algorithm | Core idea | Common fit |
|---|---|---|
| Logistic regression | Linear score converted to class probability | Interpretable classification baseline |
| Decision tree | Recursive feature splits | Nonlinear, rule-like tabular decisions |
| Random forest | Average many decorrelated trees | Strong general tabular baseline |
| Support vector machine | Find a high-margin decision boundary | Medium-sized, engineered feature spaces |
| Naive Bayes | Apply Bayes' rule with conditional-independence assumptions | Fast text and count-feature baselines |
| k-nearest neighbors | Predict from nearby examples | Small datasets with meaningful distance |

> **In plain English:** Rule-based AI receives a handbook. Machine learning receives worked examples and infers a strategy. The handbook is easier to audit; examples handle situations too varied to write down one by one.

### Where it is used in practice

- Rule engines: eligibility checks, configuration validation, compliance workflows.
- Classical ML: credit risk, churn prediction, tabular forecasting, spam detection.
- Deep learning: vision, speech, raw text, and multimodal inputs.
- Hybrid systems: learned perception followed by deterministic business rules.

---

## 3. Learning paradigms and generalization

### What it is

| Paradigm | Learning signal | Typical task |
|---|---|---|
| Supervised learning | Labeled input-output pairs | Classification or regression |
| Unsupervised learning | No target labels | Clustering or structure discovery |
| Self-supervised learning | Targets constructed from the data itself | Masked-token or next-token prediction |
| Reinforcement learning | Delayed scalar rewards from interaction | Sequential decision-making |

Self-supervised learning is not simply another name for unsupervised learning. It creates a supervised-style prediction task without manual labels. In next-token prediction, earlier tokens are the input and the next observed token is the target.

### Why it exists

Different problems expose different feedback. Medical diagnosis may provide labels. Customer exploration may have no agreed labels. Web text contains huge amounts of structure but little manual annotation. Robotics produces consequences over time rather than a correct label for every action.

Generalization is the shared goal because real systems operate on future data. Optimizing only training performance can produce **overfitting**, where the model learns noise or dataset-specific shortcuts. Too little capacity or optimization can produce **underfitting**.

### How it actually works

Data is usually split by role:

- **Training set:** updates parameters.
- **Validation set:** selects hyperparameters, thresholds, and stopping points.
- **Test set:** estimates performance after choices are fixed.

Leakage occurs when information from validation, test, or the future influences training. A random split can itself be wrong for time series, users with repeated records, or duplicated documents.

A useful diagnosis compares training and validation behavior:

| Pattern | Likely diagnosis | Typical response |
|---|---|---|
| Both losses high | Underfitting | Better features/model, longer training, fix optimization |
| Training loss low, validation loss high | Overfitting | More representative data, regularization, simpler model |
| Offline good, production poor | Distribution shift or leakage | Revisit split, features, monitoring, and sampling |

> **In plain English:** Practice and final exams must contain different questions. If the answer sheet leaks into practice, the score measures access to the sheet, not understanding.

### Where it is used in practice

Every deployed ML model needs a split strategy and a metric tied to the actual cost of errors. Accuracy alone is weak for imbalanced tasks; spam filtering, fraud detection, and medical screening often need precision, recall, or cost-sensitive evaluation.

---

# PART 4: THE ROAD TO MODERN AI

---

## 6. Early ML: Wins, Limits, and the Two AI Winters

### What Early ML Got Right (1990s–2000s)

Early ML delivered genuine value in narrow, well-defined domains: spam filtering via Naive Bayes, product recommendations via collaborative filtering, handwriting recognition (USPS was using ML for ZIP code reading in the 1990s), credit card fraud detection, basic speech recognition.

### What Still Didn't Work

| Hard Problem | Why ML Struggled |
|---|---|
| Open-ended conversation | Requires world knowledge, topic tracking, and contextual reasoning |
| Paragraph-level comprehension | Meaning is compositional and depends on long-range context |
| Robust object recognition | Millions of variables in lighting, angle, occlusion, and deformation |
| Commonsense reasoning | "Can you cut a car in half with scissors?" — trivial for humans, opaque for machines |

### The Three Bottlenecks

**Bottleneck 1: Data.** Most powerful ML methods are data-hungry. The internet existed but was a fraction of its eventual scale. High-quality labeled datasets were small and expensive to produce.

**Bottleneck 2: Compute.** Training deep neural networks requires enormous matrix multiplication — billions of operations per training step. CPUs of the 1990s were far too slow, and the hardware that would change everything (GPUs) hadn't yet been repurposed for ML.

**Bottleneck 3: Algorithms.** Backpropagation was known but training deep networks reliably was extremely difficult due to vanishing gradients and poor initialization. Key techniques — ReLU, dropout, batch normalization, residual connections — hadn't been invented yet.

### How it actually works

Forward propagation computes a prediction. A loss measures error. Backpropagation applies the chain rule from the loss to every parameter. Repeated updates make internal representations useful for the objective.

AlexNet was an important demonstration, not the birth of deep learning. Its convolutional network trained on GPUs achieved a large improvement in the ImageNet classification challenge and helped convince the vision community that large learned representations could outperform hand-engineered pipelines ([AlexNet paper](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)).

The two historical AI winters are best understood as expectation-and-funding contractions, not periods when research stopped. Narrow demonstrations were mistaken for near-term general solutions; technical and economic limits then became visible.

| Period | Main disappointment |
|---|---|
| Roughly mid-1970s | Early symbolic systems did not meet broad promises; compute and data were limited |
| Roughly late 1980s to early 1990s | Expert-system cost, brittleness, and market contraction weakened investment |

> **In plain English:** Neural-network ideas existed for years, but the recipe lacked enough ingredients. Large datasets, suitable hardware, and trainable architectures finally arrived in the same kitchen.

### Where it is used in practice

Deep learning dominates many high-dimensional perception and generation tasks: image recognition, speech recognition, translation, language modeling, and multimodal systems. Classical models remain strong baselines for smaller tabular datasets because they can be cheaper, easier to inspect, and less data-hungry.

---

## 5. Why language is difficult for machines

### What it is

Natural language processing converts human language into representations and operations a computer can use. Language is discrete at the surface but depends on syntax, semantics, discourse, pragmatics, and world knowledge.

### Why it exists

A lookup table cannot resolve meaning by word identity alone:

- **Lexical ambiguity:** `bank` may refer to finance or a river edge.
- **Structural ambiguity:** “I saw the person with the telescope” has two parses.
- **Long-range dependency:** a subject and its verb may be separated by a clause.
- **Pragmatics:** intended meaning can differ from literal wording.

Each generation of NLP representation addressed one limitation and revealed another.

```mermaid
flowchart LR
    A["Rules and dictionaries"] -->|"coverage and ambiguity"| B["N-grams"]
    B -->|"fixed short context and sparsity"| C["Static embeddings"]
    C -->|"one vector per word type"| D["RNNs and contextual sequences"]
    D -->|"long gradient paths and sequential training"| E["Transformers"]
```

### How it actually works

#### Dictionary and rule-based representations

Handwritten lexicons and grammars attach explicit meanings and rules to symbols. They are interpretable but struggle with coverage, ambiguity, and language change.

#### N-gram language models

An n-gram model estimates the next word using only the previous (n-1) words:

\[
P(w_t \mid w_{t-n+1},\ldots,w_{t-1})
\]

Counts are easy to estimate, but the context is fixed and sparse. Longer n-grams create many sequences never observed during training.

#### Static word embeddings

An embedding maps a token to a dense vector:

\[
e: \text{token} \rightarrow \mathbb{R}^{d}
\]

Word2Vec learns vectors from local context. Its continuous bag-of-words and skip-gram objectives make words appearing in similar contexts acquire similar representations ([Mikolov et al., 2013](https://arxiv.org/abs/1301.3781)). Some relationships appear as approximately consistent vector offsets, but the famous analogy arithmetic is neither exact nor universal.

Static embeddings assign one vector to each word type, so both meanings of `bank` share a vector. Contextual models instead compute a different representation for each occurrence.

> **In plain English:** A dictionary gives every word a card. A static embedding gives each word a coordinate on a meaning map. A contextual model redraws that coordinate after reading the surrounding sentence.

### Where it is used in practice

- N-grams still appear in lightweight language identification and smoothing components.
- Static embeddings remain useful when compute and data are limited.
- Contextual embeddings support search, classification, extraction, translation, and modern language generation.

---

## 6. Recurrent neural networks and their limits

### What it is

A recurrent neural network processes a sequence one element at a time while carrying a hidden state:

\[
h_t = \tanh(W_hh_{t-1}+W_xx_t+b)
\]

The same weights are reused across positions. LSTMs and GRUs add gates that regulate what information is written, retained, and exposed.

### Why it exists

Bag-of-words and static embeddings do not encode order. “Dog bites person” and “Person bites dog” contain the same words but describe different events. Recurrence provides a state that depends on sequence order and supports variable-length inputs.

### How it actually works

Training unfolds the RNN across time and backpropagates through the resulting computation graph. Repeated multiplication by derivatives can make gradients shrink or grow exponentially. Vanishing gradients make early information hard to learn; exploding gradients make optimization unstable.

LSTM gates create paths along which information and gradients can persist more reliably. They improve long-range learning but do not remove the second bottleneck: position (t) still depends on position (t-1), so sequence positions cannot all be computed simultaneously during training.

> **In plain English:** An RNN reads a sentence while repeatedly rewriting one notebook page. An LSTM adds better erase and keep controls, but it still has to read from left to right.

### Where it is used in practice

RNNs remain useful for compact streaming and time-series systems. Transformers replaced them in much large-scale NLP because parallel training and direct token-to-token interactions fit modern accelerator hardware better.

---

## 7. Transformers and self-attention

### What it is

A Transformer is a neural sequence architecture built from attention, position information, feed-forward networks, residual connections, and normalization. The original encoder-decoder architecture removed recurrence from machine translation and was more parallelizable than recurrent alternatives ([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)).

**Self-attention** lets every token construct a context-dependent representation by taking a learned weighted combination of token value vectors.

### Why it exists

RNNs create two practical problems:

1. Information and gradients must traverse many sequential steps to connect distant tokens.
2. Training cannot parallelize across sequence positions.

Self-attention shortens the path between positions and computes all pairwise interactions with matrix operations. It does not make context unlimited or free. Standard attention has quadratic score-memory and compute growth in sequence length.

### How it actually works

Given input matrix $X \in \mathbb{R}^{n \times d_{model}}$, learned projections create queries, keys, and values:

\[
Q=XW_Q, \qquad K=XW_K, \qquad V=XW_V
\]

Scaled dot-product attention is:

\[
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
\]

- $QK^\top$ contains pairwise compatibility scores.
- Dividing by $\sqrt{d_k}$ keeps score variance controlled as the key dimension grows. Without it, softmax tends to become very sharp and gradients small.
- $M$ is an optional mask. A causal mask assigns $-\infty$ to future positions so a decoder cannot train by looking ahead.
- Softmax converts each row to non-negative weights that sum to one.
- Multiplying by (V) forms a weighted mixture of information.

For batch size (B), sequence length (n), model width (d), (h) heads, and head width (d_k=d/h), common tensor shapes are:

```text
X:                 [B, n, d]
Q, K, V:           [B, h, n, d_k]
attention scores:  [B, h, n, n]
head outputs:      [B, h, n, d_k]
concatenated:      [B, n, d]
```

**Multi-head attention** performs several attention operations in learned subspaces, concatenates their outputs, and projects the result. Heads are not guaranteed to correspond cleanly to human labels such as “syntax head”; specialization is learned and often distributed.

A Transformer block also needs:

- **Position information:** because attention alone does not encode order.
- **Feed-forward network:** applies the same nonlinear transformation independently at each position.
- **Residual connections:** preserve an identity path for information and gradients.
- **Layer normalization:** stabilizes activation scale.

```mermaid
flowchart TD
    T["Token IDs"] --> E["Token embeddings + position information"]
    E --> A["Multi-head self-attention"]
    A --> R1["Residual connection + normalization"]
    R1 --> F["Position-wise feed-forward network"]
    F --> R2["Residual connection + normalization"]
    R2 --> N["Repeat for N blocks"]
    N --> O["Task or vocabulary output head"]
```

> **In plain English:** Each token writes a search request (query), advertises what it can match (key), and carries content to share (value). Attention matches requests to advertisements and mixes the corresponding content.

### Where it is used in practice

Transformers support translation, text classification, retrieval representations, autoregressive generation, vision, audio, and multimodal models. Their parallel training is a major advantage, while long-sequence cost remains an engineering constraint.

---

## 8. BERT-style encoders and GPT-style decoders

### What it is

| Architecture | Attention access | Training style | Typical strengths |
|---|---|---|---|
| BERT-style encoder | Bidirectional within the input | Masked-token representation learning | Classification, extraction, contextual representations |
| GPT-style decoder | Causal: current and earlier tokens | Next-token prediction | Completion and open-ended generation |

### Why it exists

Understanding an existing sequence and generating future tokens require different information access. A classifier can benefit from both left and right context. An autoregressive generator must not see the token it is supposed to predict.

### How it actually works

A BERT-style encoder uses bidirectional self-attention to produce contextual input representations. BERT pretrained deep bidirectional representations and then adapted them to tasks with a small task-specific output layer ([BERT paper](https://arxiv.org/abs/1810.04805)). Its masked-language-model objective hides selected tokens and predicts them using visible context on both sides.

A GPT-style decoder uses a triangular causal mask. During training, all positions can still be processed in parallel because the full sequence is known, but each position's attention is restricted. During inference, generation is sequential because each new token becomes input to the next step.

> **In plain English:** BERT reads the surrounding page to fill a blank. GPT writes from left to right with future words covered.

### Where it is used in practice

- BERT-style encoders: sentiment analysis, named-entity recognition, and document classification.
- GPT-style decoders: chat, code completion, and free-form generation.

---

## 9. From a base language model to a chat assistant

### What it is

A large language model is a high-capacity neural model trained to assign probabilities to token sequences. A chat assistant is a full system built around a model and post-training process. Exact commercial training recipes are not public, so the correct interview answer is a general pipeline rather than a claim about every product.

```mermaid
flowchart LR
    A["Text and other training data"] --> B["Tokenization"]
    B --> C["Pretraining"]
    C --> D["Base language model"]
    D --> E["Supervised instruction tuning"]
    E --> F["Preference and safety post-training"]
    F --> G["Assistant model"]
    G --> H["Autoregressive decoding"]
```

### Why it exists

Pretraining teaches broad sequence patterns but does not directly teach the model to answer requests helpfully. A base model may continue a prompt rather than follow it. Instruction and preference post-training reshape behavior toward demonstrations and human judgments.

### How it actually works

#### Tokenization

A tokenizer maps text to token IDs from a fixed vocabulary. Subword and byte-level schemes balance vocabulary size with the ability to represent uncommon strings. Token boundaries affect context use, multilingual efficiency, spelling tasks, and cost. Not all modern models use exactly the same BPE implementation or vocabulary, so avoid memorizing one vocabulary size as universal.

#### Pretraining

A causal language model minimizes negative log-likelihood:

\[
\mathcal{L}_{LM}=-\sum_{t=1}^{T}\log P_\theta(x_t\mid x_{<t})
\]

The objective directly teaches conditional token prediction. Useful grammatical, factual, and task representations can arise because they help prediction, but this does not guarantee truth, reasoning faithfulness, or a human-like world model.

#### Supervised fine-tuning

The model trains on prompt-response demonstrations using the same token-prediction machinery, usually applying loss to the desired response. This teaches instruction format and behavior represented in the demonstrations.

#### Preference alignment and RLHF

A classic RLHF pipeline collects rankings between candidate responses, trains a reward model to predict preferences, and optimizes the policy against that learned reward while penalizing excessive drift from a reference model. InstructGPT is a documented example of this approach ([Ouyang et al., 2022](https://arxiv.org/abs/2203.02155)).

One simplified objective is:

\[
\mathbb{E}_{y\sim\pi_\theta(\cdot|x)}[r_\phi(x,y)]
-\beta D_{KL}(\pi_\theta\|\pi_{ref})
\]

The reward model is only a proxy for a sampled group of raters and guidelines. Optimizing it can amplify its blind spots. RLHF improves preference alignment; it does not prove factuality or solve alignment completely.

#### Autoregressive generation

At inference, the model produces logits for the next token, a decoding rule selects a token, and the token is appended to the context. The loop repeats until a stop condition.

| Method | Main effect | Main tradeoff |
|---|---|---|
| Greedy decoding | Picks maximum-probability token | Stable but can be repetitive |
| Temperature | Rescales logits before softmax | Higher values increase randomness |
| Top-k sampling | Samples from the $k$ highest-probability tokens | Fixed candidate count |
| Top-p sampling | Samples from the smallest set above cumulative mass $p$ | Candidate count adapts to uncertainty |
| Beam search | Tracks several high-scoring sequences | More compute; often better for constrained sequence tasks than chat |

> **In plain English:** Pretraining teaches the model to continue text. Instruction tuning shows it examples of useful responses. Preference training supplies comparisons between responses. Decoding is the moment-by-moment process of choosing what comes next.

### Where it is used in practice

This pipeline underlies general-purpose assistants, code models, and domain-adapted language systems. Product behavior also depends on prompts, tools, retrieval, filters, and application logic outside the model weights.

---

## 10. Hallucination and reliability

### What it is

A hallucination is generated content that is unsupported, false, or inconsistent with available evidence while being presented as if it were valid. Fluency and factual correctness are separate properties.

### Why it exists

The language-model objective rewards likely continuation, not verified truth. Training data can be incorrect or contradictory, rare facts may be weakly represented, prompts can be underspecified, and decoding must still choose tokens even when the model is uncertain.

### How it actually works

Model weights encode distributed statistical regularities, not a database with explicit source records. Token probabilities are conditional plausibility estimates. A high probability relative to other tokens is not the same thing as calibrated confidence that a claim is true.

Mitigations already present in this topic include:

- ground generation in retrieved or supplied evidence;
- call tools for current or exact information;
- train abstention and uncertainty behavior;
- verify claims with a separate pass or system;
- evaluate by task and error severity rather than fluency alone.

No single mitigation guarantees correctness. Retrieval can return bad evidence, tools can fail, and a verifier can share the generator's blind spots.

> **In plain English:** The model is an excellent sentence completer, not a librarian checking each sentence against a catalog. Give it trustworthy material and still verify important claims.

### Where it is used in practice

Reliability design matters most in medicine, finance, law, research, and any workflow that triggers actions. Low-stakes brainstorming can tolerate more uncertainty than a cited factual report.

---

## 11. Scaling laws, emergent abilities, and foundation models

### What it is

**Scaling laws** are empirical power-law relationships connecting model loss with parameters, data, and training compute over a tested regime.

A **foundation model** is trained on broad data at scale and adapted to many downstream tasks. The term emphasizes reuse and the fact that downstream systems inherit both capabilities and defects from the shared base ([Bommasani et al., 2021](https://arxiv.org/abs/2108.07258)).

**Emergent ability** usually refers to a capability whose measured performance appears to rise sharply as model scale increases.

### Why it exists

Scaling laws help allocate a fixed compute budget. Foundation models replace the older pattern of building a separate model from scratch for every task. Claims about emergence try to explain why some benchmark abilities seem absent in smaller models and visible in larger ones.

### How it actually works

Chinchilla experiments found that many large models were undertrained for their parameter count. Under the paper's setup, compute-optimal scaling increased model size and training tokens together; a 70B-parameter Chinchilla trained on much more data outperformed larger models at comparable training compute ([Hoffmann et al., 2022](https://arxiv.org/abs/2203.15556)). Treat this as an empirical result under assumptions, not a timeless universal constant for every architecture or inference budget.

Foundation-model adaptation methods already in this scope include prompting, fine-tuning, parameter-efficient adapters, retrieval grounding, and tool use. They trade off data, compute, freshness, and how much model behavior changes.

Emergence needs cautious wording. Some apparent sharp jumps depend on discontinuous metrics such as exact match; continuous metrics can reveal smoother underlying improvement ([Schaeffer et al., 2023](https://arxiv.org/abs/2304.15004)). It is reasonable to say that useful abilities become visible at scale, but not that every ability appears through a proven phase transition.

> **In plain English:** Scaling laws are budgeting curves. Foundation models are reusable base engines. “Emergence” may sometimes be a real capability threshold and sometimes a scoreboard that hides gradual improvement until it crosses a pass line.

### Where it is used in practice

Organizations use scaling analysis to plan training runs and use foundation models to support many products from one base. Adaptation is chosen based on whether the need is new behavior, private/current knowledge, output format, or external action.

---

## 12. Multimodal models, reasoning, agents, and alignment

### What it is

- **Multimodal models** accept or produce more than one modality, such as text, images, or audio.
- **Reasoning-oriented models** spend additional inference computation before returning an answer or are post-trained to perform better on multi-step tasks.
- **Agents** place a model in a control loop that can select tools, observe results, update state, and continue toward a goal.
- **Alignment and safety** concern whether behavior remains useful, controllable, and acceptable under expected and adversarial conditions.

### Why it exists

Text alone cannot represent every user task. One-shot generation cannot complete work that requires external information or actions. More inference computation can help on problems where an immediate answer is unreliable. Greater capability also expands the consequences of errors and misuse.

### How it actually works

Multimodal systems convert each modality into representations a shared or connected model can process; implementations differ, so “everything becomes text tokens” is too strong.

An agentic loop can be summarized as:

```mermaid
flowchart LR
    G["Goal"] --> P["Choose next step"]
    P --> T["Call tool or generate output"]
    T --> O["Observe result"]
    O --> C["Check progress and constraints"]
    C -->|"continue"| P
    C -->|"done"| R["Return result"]
```

The model is one component. Tool permissions, state management, stopping rules, validation, and human approval determine whether the complete agent is reliable.

Safety work uses data curation, post-training, evaluations, red teaming, access controls, and monitoring. Preference alignment can reduce unwanted behavior, but jailbreaks, bias, hallucination, and evaluation coverage remain open engineering problems.

> **In plain English:** A model answers from what it can compute in context. A multimodal model can inspect more kinds of input. An agent can also act and check what happened, so its surrounding control system matters as much as its words.

### Where it is used in practice

Multimodal assistants analyze documents, images, and audio. Reasoning-oriented systems handle harder math and coding tasks. Agents support research, coding, and operational workflows where tools and verification are available.

---

## 13. Comparison tables

### Rule-based AI vs. classical ML vs. deep learning

| Aspect | Rule-based | Classical ML | Deep learning |
|---|---|---|---|
| Knowledge source | Human-written rules | Data plus often hand-designed features | Data plus learned representations |
| Training data | Not required for the rules themselves | Usually moderate | Often large |
| Interpretability | Usually high | Varies | Usually lower |
| Best fit | Stable explicit logic | Structured/tabular prediction | High-dimensional unstructured data |
| Main failure | Rule explosion and missing cases | Feature or distribution mismatch | Data/compute demands and opaque failures |

### Static embeddings vs. RNNs vs. Transformers

| Aspect | Static embeddings | RNN/LSTM | Transformer |
|---|---|---|---|
| Context-sensitive | No | Yes | Yes |
| Sequence order | Not by itself | Built into recurrence | Added through position information |
| Parallel training by position | Yes, as a lookup | No | Yes |
| Long-distance path | None | Grows with distance | Direct attention edge per layer |
| Main limitation | One vector per word type | Sequential bottleneck | Quadratic full-attention cost |

### Language-model stages

| Stage | Signal | What it mainly changes |
|---|---|---|
| Pretraining | Tokens predict other tokens | Broad language and task representations |
| Supervised instruction tuning | Desired prompt-response examples | Instruction-following behavior |
| Preference post-training | Rankings, rewards, or preference pairs | Which acceptable responses are favored |
| Decoding | Logits plus selection rule | The particular output sampled at inference |

---

## 14. Equation sheet

| Concept | Equation | Meaning |
|---|---|---|
| Gradient descent | $\theta \leftarrow \theta-\alpha\nabla_\theta\mathcal L$ | Move parameters in a locally loss-reducing direction |
| RNN state | $h_t=\tanh(W_hh_{t-1}+W_xx_t+b)$ | Combine previous state with current input |
| Softmax | $p_i=e^{z_i}/\sum_j e^{z_j}$ | Convert logits to a categorical distribution |
| Attention | $\operatorname{softmax}(QK^T/\sqrt{d_k}+M)V$ | Mix values using query-key compatibility |
| LM loss | $-\sum_t\log P(x_t\mid x_{<t})$ | Penalize low probability on observed next tokens |
| Simplified RLHF | $\mathbb E[r]-\beta D_{KL}(\pi_\theta\Vert\pi_{ref})$ | Seek reward without drifting too far from a reference |

---

## 15. Final mental model

1. Intelligence concerns adaptive goal achievement; learning is improvement from experience.
2. Rule-based AI encodes explicit knowledge. ML estimates behavior from data when rules are incomplete or too numerous.
3. Training performance is not the goal. Generalization to representative unseen data is.
4. Deep learning jointly learns representations and predictions. Its modern success depended on data, compute, and trainable architectures.
5. NLP moved from explicit lexicons to local statistics, dense embeddings, recurrent context, and attention-based contextual representations.
6. Transformers replace recurrence with parallel attention during training, but full attention has quadratic sequence cost.
7. Encoder, decoder, and encoder-decoder models differ mainly in what context each position may access.
8. A base LLM predicts tokens. Instruction and preference post-training shape it into an assistant; neither guarantees truth.
9. Hallucination follows from generating plausible text without mandatory fact verification.
10. Scaling and reuse created foundation models. Larger scale helps, but data, objectives, evaluation, and system design still determine usefulness.

## Core references

- [Machine Learning Crash Course, Google](https://developers.google.com/machine-learning/crash-course/)
- [ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)
- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [BERT](https://arxiv.org/abs/1810.04805)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155)
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
- [On the Opportunities and Risks of Foundation Models](https://arxiv.org/abs/2108.07258)
- [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004)
