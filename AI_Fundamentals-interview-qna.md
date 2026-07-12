# AI Fundamentals: Interview Questions and Answers

These questions stay within the concepts covered in the companion fundamentals notes. The set favors questions that repeatedly appear in AI/ML and LLM interviews: definitions and boundaries, generalization, representation learning, attention mechanics, Transformer variants, language-model training, decoding, hallucination, scaling, and agent reliability.

---

## 1. What is the difference between AI, machine learning, deep learning, and an LLM?

### Technical answer

Artificial intelligence is the broad field of building systems that exhibit capabilities associated with intelligence. It includes non-learning methods such as rules, search, and planning. Machine learning is a subset of AI in which model behavior is fitted from data or interaction. Deep learning is a subset of ML based on multilayer neural networks that learn hierarchical representations. An LLM is a large neural language model, usually Transformer-based, trained on token-sequence objectives and often adapted through instruction and preference post-training.

The hierarchy is `AI ⊃ ML ⊃ deep learning`, while LLMs are one family within deep learning. “Foundation model” describes a reuse paradigm and may cover language, vision, audio, or multiple modalities.

### Layman's answer

AI is the whole toolbox. ML is the part that learns from examples. Deep learning uses large layered neural networks, and an LLM is one of those networks specialized for token sequences at large scale.

---

## 2. What does it mean for a machine-learning model to learn?

### Technical answer

A model learns when experience improves a measurable task performance. In Mitchell's (T,P,E) framing, (T) is the task, (P) the performance measure, and (E) the experience. For a supervised model, optimization changes parameters to reduce a loss over training examples. The real criterion is generalization: performance on representative unseen data, not just lower training loss.

### Layman's answer

Learning is not remembering the practice answers. It is changing your method so you can solve new questions.

---

## 3. Why can't we encode intelligence as a complete set of rules?

### Technical answer

Rules work when domain knowledge is explicit, stable, and enumerable. Open-ended perception and language have continuous variation, ambiguity, interacting exceptions, and tacit expertise. The number of rules grows, conflicts appear, and knowledge maintenance becomes the bottleneck. ML replaces exhaustive rule writing with statistical estimation from examples, although objectives, data, constraints, and evaluation still require human design.

I would not say rule-based AI is obsolete. It is often the right choice for auditable business logic and can be combined with learned components.

### Layman's answer

A rulebook works for a board game. It fails for recognizing every possible chair because nobody can list every valid shape, angle, and lighting condition.

---

## 4. Compare supervised, unsupervised, self-supervised, and reinforcement learning.

### Technical answer

Supervised learning uses labeled input-target pairs and commonly solves classification or regression. Unsupervised learning receives no target labels and seeks structure such as clusters. Self-supervised learning derives prediction targets from the data itself; masked-token and next-token prediction are examples. Reinforcement learning optimizes a policy from rewards produced through sequential interaction, so credit may need to propagate across actions and time.

The categories describe the training signal, not necessarily different model architectures.

### Layman's answer

Supervised learning has an answer key. Unsupervised learning groups material without one. Self-supervision hides part of the material and makes its own quiz. Reinforcement learning learns from consequences.

---

## 5. What is generalization, and how do you detect overfitting?

### Technical answer

Generalization is performance on new data drawn from the deployment-relevant distribution. Overfitting occurs when the model fits training-specific noise or shortcuts, producing low training error but worse validation or test error. I detect it with held-out data, learning curves, slice analysis, and a split that respects time, entities, and duplicates. Remedies include more representative data, regularization, early stopping, reduced capacity, augmentation, or a better split. The correct remedy depends on the cause.

### Layman's answer

If practice scores rise while final-exam scores fall, the model learned the practice sheet too specifically.

---

## 6. Why did deep learning outperform many hand-engineered pipelines on images, speech, and text?

### Technical answer

Deep networks learn representations jointly with the task, so they can build nonlinear hierarchical features from raw high-dimensional inputs. Hand-engineered pipelines depend on humans anticipating useful features. Deep learning became practical when data scale, accelerator compute, and optimization techniques aligned. Its advantage is not universal: on small structured datasets, classical models can be more efficient and competitive.

### Layman's answer

Instead of telling the system which patterns to measure, deep learning learns both the measurements and the final decision from examples.

---

## 7. Why was AlexNet important?

### Technical answer

AlexNet was a large convolutional network trained on GPUs that achieved a major ImageNet error reduction in 2012. It demonstrated that learned deep visual features, sufficient labeled data, GPU computation, ReLU activations, and regularization could outperform dominant hand-engineered computer-vision approaches. It was an inflection point in adoption, not the origin of neural networks or backpropagation.

### Layman's answer

The ingredients already existed, but AlexNet was the public experiment that showed the full recipe worked far better at ImageNet scale.

---

## 8. What is a word embedding, and what does Word2Vec learn?

### Technical answer

A word embedding is a learned dense vector representation. Word2Vec learns vectors from distributional context using continuous bag-of-words or skip-gram objectives. Words appearing in similar contexts tend to have nearby vectors, and some semantic or syntactic relations appear as approximate vector offsets. Static Word2Vec assigns one vector per word type, so it cannot represent different senses of `bank` separately without additional context.

The `king - man + woman ≈ queen` example is illustrative, not a guaranteed algebraic law.

### Layman's answer

Word2Vec places words on a map based on the company they keep. Similar neighborhoods suggest similar usage, but each spelling receives only one fixed address.

---

## 9. Why are n-gram language models limited?

### Technical answer

An n-gram model estimates a token from only the previous (n-1) tokens. Increasing (n) expands context but causes data sparsity because most long sequences are rare or unseen. The model has no learned mechanism for compressing variable-length context or sharing structure across different sequences, so long-range dependencies and semantic generalization remain weak.

### Layman's answer

An n-gram model reads through a very short window. Widening the window creates so many exact phrases that most have never appeared before.

---

## 10. How does an RNN process a sequence, and why are long dependencies hard?

### Technical answer

An RNN updates hidden state $h_t=f(h_{t-1},x_t)$ using shared parameters at every time step. Training uses backpropagation through time. Gradients repeatedly multiply by recurrent Jacobians, which can make them vanish or explode. LSTMs and GRUs add gates and more stable memory paths, improving long-range learning. However, recurrence remains sequential: state $t$ cannot be computed before state $t-1$, limiting training parallelism.

### Layman's answer

An RNN keeps rewriting one memory page as it reads. Early details fade, and it cannot jump ahead because every step depends on the previous page.

---

## 11. Why did Transformers replace RNNs for large-scale NLP?

### Technical answer

Transformers provide direct attention paths between positions and parallel computation across input positions during training. RNNs must propagate information and gradients through sequential steps and cannot parallelize over time. Transformers therefore scale much better on accelerator hardware and usually model long-range interactions more effectively.

I would add two qualifications. Autoregressive inference is still sequential across generated tokens, and full self-attention has (O(n^2)) score complexity in sequence length. Transformers improve long-context access; they do not make it unlimited or cost-free.

### Layman's answer

An RNN passes a message word by word. A Transformer lets every word consult every relevant word at once during training, though the consultation table gets expensive for very long text.

---

## 12. Derive scaled dot-product attention and explain every term.

### Technical answer

For input (X), learned projections produce (Q=XW_Q), (K=XW_K), and (V=XW_V). Attention is

\[
\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V.
\]

$QK^T$ gives pairwise compatibility scores. Dividing by $\sqrt{d_k}$ controls their variance; without scaling, larger key dimensions produce larger dot products, saturated softmax distributions, and weak gradients. $M$ encodes restrictions such as causal masking. Row-wise softmax creates weights, and multiplication by $V$ returns a weighted content mixture for each query.

For $Q,K,V\in\mathbb R^{n\times d_k}$, the score matrix is $n\times n$, giving full attention quadratic sequence complexity.

### Layman's answer

Queries ask questions, keys advertise matches, and values carry the information. Similar questions and advertisements receive more weight.

---

## 13. Why use multiple attention heads instead of one?

### Technical answer

Each head has its own learned projections and computes attention in a lower-dimensional subspace. This lets the block represent several interaction patterns simultaneously before concatenating and mixing the outputs. With total model width fixed, multi-head attention is not just many full-size copies; dimensions are partitioned across heads.

I would avoid claiming each head has a clean human-interpretable role. Some specialization appears, but functions can be mixed, redundant, or distributed across heads and layers.

### Layman's answer

It is like examining the same sentence through several learned filters, then combining their reports. The filters are useful even when we cannot give each one a neat label.

---

## 14. Why do Transformers need positional information?

### Technical answer

Self-attention without position information is permutation-equivariant: reordering input vectors reorders outputs but does not itself encode sequence order. Token embeddings are therefore combined with positional information before or within attention. This lets the network distinguish sequences containing the same tokens in different orders.

### Layman's answer

Attention knows which words are related, but it needs seat numbers to know who came first.

---

## 15. How do BERT-style and GPT-style Transformers differ?

### Technical answer

BERT-style models are encoder-only and use bidirectional self-attention over visible input. Their masked-token pretraining supports contextual representations, classification, and extraction. GPT-style models are decoder-only and use causal self-attention, so a position cannot see future tokens. Their next-token objective supports autoregressive generation.

The key distinction is information access, not that one model “understands” while the other does not. Architecture does not rigidly determine every use case, but its attention pattern creates a strong fit.

### Layman's answer

BERT reads around a blank. GPT writes from left to right without seeing future words.

---

## 16. How can decoder-only training be parallel if generation is autoregressive?

### Technical answer

During training, the complete target sequence is available. The model processes all positions in one forward pass, while a causal mask prevents position (t) from attending to future positions. The shifted observed tokens supply targets for every position simultaneously. During inference, the next token is unknown, so the model must select it, append it, and run the next decoding step. Training parallelism across positions and sequential generation are therefore compatible.

### Layman's answer

During training, the full answer sheet exists but each row is covered from seeing future rows. During generation, future rows do not exist yet, so they must be written one at a time.

---

## 17. What does next-token pretraining actually teach an LLM?

### Technical answer

It minimizes negative log-likelihood of observed next tokens conditioned on prior tokens. Any representation that improves that prediction can be useful, so models learn syntax, semantic associations, factual regularities, formatting, and patterns that support some tasks. The objective itself does not require truth, calibrated uncertainty, or faithful reasoning. Saying it “forces understanding” is stronger than the evidence; it forces useful predictive representations.

### Layman's answer

To become very good at completing varied text, the model must learn many patterns behind the text. But the exam rewards likely continuation, not independently checked truth.

---

## 18. What is the difference between pretraining, supervised fine-tuning, and RLHF?

### Technical answer

Pretraining learns broad sequence representations from large-scale token prediction. Supervised fine-tuning trains on desired prompt-response demonstrations and teaches instruction-following behavior. In classic RLHF, humans rank candidate responses, a reward model learns those preferences, and reinforcement learning optimizes the assistant to increase predicted reward while a KL penalty limits drift from a reference policy.

RLHF aligns behavior to a preference dataset and guidelines. It does not guarantee truth or represent all human values.

### Layman's answer

Pretraining studies the library. Fine-tuning practices worked answers. RLHF compares several answers and teaches which styles and choices people prefer.

---

## 19. Explain temperature, top-k, and top-p sampling.

### Technical answer

Temperature divides logits before softmax. Values below one sharpen the distribution; values above one flatten it. Top-k restricts sampling to the (k) most probable tokens. Top-p selects the smallest candidate set whose cumulative probability reaches (p). Top-p adapts set size to model uncertainty, while top-k fixes it. These methods change sampling, not the model's learned knowledge.

At temperature approaching zero, decoding approaches argmax. Raising temperature does not create knowledge or necessarily improve creativity; it increases randomness in token choice.

### Layman's answer

Temperature changes how adventurous the choice is. Top-k gives a fixed shortlist. Top-p makes the shortlist longer only when probability is spread out.

---

## 20. Why do LLMs hallucinate, and how would you reduce it?

### Technical answer

The objective models conditional token likelihood rather than factual verification. Training data can conflict, rare knowledge can be weakly encoded, the prompt may lack evidence, and decoding still emits tokens under uncertainty. Model probabilities are not automatically calibrated truth probabilities.

I would reduce risk with evidence grounding, tools for exact or current facts, domain-specific evaluation, abstention behavior, claim verification, and human review proportional to impact. I would test retrieval quality and verifier independence because mitigations can fail too. The target is a measured reduction in task-specific error, not a claim that hallucination has been eliminated.

### Layman's answer

The model is trained to continue plausibly, not to check a ledger before speaking. Give it trusted evidence, let it use tools, and verify important claims.

---

## 21. What are scaling laws, and what did Chinchilla change?

### Technical answer

Scaling laws empirically relate validation loss to parameters, data, and compute across a tested range. Chinchilla showed that several prominent LLMs were undertrained relative to their parameter count. Under its compute-optimal experiments, model parameters and training tokens should increase together; a smaller model trained on substantially more data could outperform a much larger model at similar training compute.

The practical lesson is to balance capacity and data rather than maximize parameter count alone. The exact optimum depends on architecture, data quality, training setup, and whether inference cost matters.

### Layman's answer

A bigger brain with too little study material is wasteful. Chinchilla showed that model size and training data need to grow together.

---

## 22. Are emergent abilities really sudden?

### Technical answer

Some benchmark scores appear flat and then jump at larger scale. That may reflect a genuine threshold for composing subskills, but it can also result from a discontinuous metric such as exact match. Research has shown cases where a continuous metric reveals smooth improvement underneath an apparent jump. I would describe emergence as an empirical observation sensitive to model family, task, prompting, and metric, not as a settled universal phase-transition law.

### Layman's answer

A pass/fail scoreboard can show a sudden jump even when the underlying skill improved one point at a time.

---

## 23. What is a foundation model?

### Technical answer

A foundation model is trained on broad data at scale and can be adapted to many downstream tasks. Its value is reuse through prompting, fine-tuning, retrieval grounding, or tool integration. Its systemic risk is also reuse: bias, security weaknesses, and other defects can propagate to every downstream application built on the same base.

“Foundation model” is a deployment and adaptation paradigm, not a synonym for LLM. A foundation model can be multimodal or centered on another modality.

### Layman's answer

It is a shared base engine used in many products. Improvements spread widely, and so do defects.

---

## 24. What turns an LLM into an agent?

### Technical answer

An LLM becomes part of an agentic system when it participates in a loop that selects actions or tools, observes results, maintains task state, checks progress, and continues until a stopping condition. The model alone is not the agent. Reliability depends on tool permissions, state handling, validation, error recovery, budgets, and human approval boundaries.

For production design, I would ask what actions are reversible, how tool outputs are treated as untrusted input, how success is verified, and when the system must stop for a person.

### Layman's answer

A chatbot only replies. An agent can take a step, inspect what happened, and decide the next step. The guardrails around that loop determine how safe it is.

---

## 25. What safety and alignment limitations remain for modern AI systems?

### Technical answer

I would mention hallucination, harmful or biased patterns inherited from data, jailbreaks that bypass intended behavior, and incomplete evaluations. Preference post-training can reduce unwanted behavior but optimizes a proxy built from particular raters and guidelines. It cannot represent every human preference or prove safety. For agents, model errors can become actions, so permissions and verification are part of alignment at the system level.

A strong answer connects each limitation to a mitigation and a test: grounded evidence for factuality, targeted data and audits for bias, adversarial testing for jailbreaks, and restricted tools plus approval gates for consequential actions.

### Layman's answer

Models inherit patterns from data and optimize imperfect objectives. Safety work tests the gaps and limits what failures can affect.

---

## Rapid-recall table

| Prompt | One-line anchor |
|---|---|
| Learning vs. memorization | Generalization on unseen data is the test |
| Rules vs. ML | Explicit handbook vs. patterns inferred from examples |
| Overfitting | Training improves while held-out performance degrades |
| Embedding | Dense learned coordinate representing usage similarity |
| RNN weakness | Long gradient path plus sequential computation |
| Transformer advantage | Direct interactions plus parallel training |
| Attention | Query-key scores weight value mixtures |
| $\sqrt{d_k}$ | Controls dot-product variance and softmax saturation |
| Position encoding | Attention alone does not know token order |
| Encoder vs. decoder | Bidirectional understanding vs. causal generation |
| Pretraining vs. SFT | Learn broad token patterns vs. desired response behavior |
| RLHF | Learn preference reward, optimize policy, constrain drift |
| Temperature | Rescales logits; it does not add knowledge |
| Hallucination | Plausibility objective without mandatory verification |
| Scaling | Balance model capacity, data, and compute |
| Agent | Model inside an observe-act-check loop |

## Question-selection references

Question themes were cross-checked against current AI/ML interview guides and reported interview prompts, then restricted to the companion notes' scope:

- [LLMs and Transformers interview themes](https://www.datainterview.com/blog/llms-and-transformers-interview-questions)
- [Transformer, decoding, RLHF, evaluation, and optimization interview prompt](https://prachub.com/interview-questions/explain-transformers-attention-decoding-rl-and-evaluation)
- [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course/)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [BERT](https://arxiv.org/abs/1810.04805)
- [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155)
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
- [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004)
