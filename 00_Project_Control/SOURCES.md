# Sources Register

## Source policy

This register separates curriculum authority, technical references, and visual licensing. A source appearing here is not automatically endorsed: its claim relevance, version, license, and accessibility must be checked before use.

For future work:

- prefer original papers, official documentation, standards, model cards, and primary engineering reports;
- use secondary tutorials for intuition only when the underlying technical claim is independently supported;
- record source title, author/organization, URL, access date, module, claims supported, and visual license where applicable;
- cite a claim near the relevant prose as well as registering reusable sources here;
- do not infer proprietary model details from unsourced diagrams or social posts;
- create original visuals when a usable license or faithful attribution cannot be established.

## Authoritative curriculum input

| Source | Role | Accessed | Notes |
|---|---|---|---|
| `C:\Users\Admin\AppData\Local\Temp\codex-clipboard-954b051e-f138-4dac-8673-443f6db5ae46.png` | User-supplied syllabus image | 2026-07-21 | Authoritative for topic order, 20 numbered teaching items, four projects, and listed resources. The image itself does not label calendar weeks. |
| `C:\Users\Admin\.codex\attachments\0351f60e-4d59-4ad7-9e5f-b3fdd9e532f0\pasted-text.txt` | User-supplied execution specification | 2026-07-21 | Authoritative for safety constraints, audit/control-file requirements, workflow phases, and approval checkpoint. |

Local attachment paths are control evidence, not portable learner-facing links.

## Resources named in the syllabus image

These were transcribed from the image. They have **not yet been evaluated or assigned to modules** during Phase 1.

| Title | URL | Source type | Potential module | Why it may be used | Accessed / status |
|---|---|---|---|---|---|
| Coursera (free) | Not specified | Course platform | Unassigned | Possible structured supplementary learning | 2026-07-21; exact course and access terms needed |
| Cognition blog | <https://cognition.ai/blog/1> | Company engineering/product blog | Project 03 | Possible primary product context for a scoped Devin-style coding-agent project | 2026-07-21; user-specified, not yet evaluated |
| Anthropic Engineering | <https://www.anthropic.com/engineering> | Company engineering blog | 07, 09–14, 18 | Possible primary engineering reports on agents, context, tooling, and evaluation | 2026-07-21; user-specified, evaluate article by article |
| Andrej Karpathy YouTube channel | Not specified | Educational videos | 00, 01, 04, 05 | Possible intuition and implementation support | 2026-07-21; canonical channel/video URLs needed |
| 3Blue1Brown | Not specified | Educational visual explanations | 01, 04 | Possible mathematical intuition and visual references | 2026-07-21; canonical topic/video URLs needed |
| LangChain blog | <https://blog.langchain.com/> | Framework/company engineering blog | 07, 09–12, 18 | Possible framework, memory, agent, observability, and evaluation context | 2026-07-21; user-specified, evaluate claim by claim |

## Existing repository-source audit

- 76 real external URLs were extracted from the current Markdown and notebooks, plus one intentional `example.com` tokenizer-demo URL that is not a citation.
- A basic reachability check returned HTTP 200 for 55 URLs.
- One DataInterview page returned HTTP 429, which indicates rate limiting rather than a confirmed dead link.
- Twenty arXiv checks failed because the local environment could not verify the TLS certificate; those links are **unverified**, not classified as broken.
- The raw Tiny Shakespeare data URL used by the training notebook was reachable, but the notebook does not yet pin or checksum the input.
- No broad gap-filling web research was performed in Phase 1. Existing URLs will be deduplicated, evaluated, and assigned claim-by-claim during the relevant module.

## Existing visual-source audit

| Visual | Current source state | Decision gate |
|---|---|---|
| Six root PNG files | No creator, source URL, license, or embedded repository metadata found | Recreate as original diagrams or establish permission before canonical use. |
| Transformer architecture visual in end-to-end notes | Attribution/license appears present | Re-verify source page and license before release. |
| Backpropagation SVG in tensor notes | CC BY 4.0 attribution appears adequate | Verify exact creator/source and retain attribution. |
| Small-model workflow visual | Commons-based source appears present but creator/editor attribution is incomplete | Complete attribution or recreate. |
| Modern attention-head visual | Source exists but author credit needs strengthening | Complete attribution or recreate. |

## Module research register

Sources below were opened directly and selected claim by claim during module work.

### Week 01 — Tensors and PyTorch Foundations

| Title | URL | Source type | Relevant topic/week | Why used | Accessed |
|---|---|---|---|---|---|
| Tensor Attributes | <https://docs.pytorch.org/docs/stable/tensor_attributes.html> | Official PyTorch documentation | Week 01 — dtype, device, layout | Defines standard tensor metadata and device behavior. | 2026-07-21 |
| Tensor Views | <https://docs.pytorch.org/docs/stable/tensor_view.html> | Official PyTorch documentation | Week 01 — storage, stride, contiguity | Supports view-sharing, non-contiguous transpose, and `reshape` nuance. | 2026-07-21 |
| Broadcasting Semantics | <https://docs.pytorch.org/docs/stable/notes/broadcasting.html> | Official PyTorch documentation | Week 01 — broadcasting | Supports right-alignment and logical expansion without operand copies. | 2026-07-21 |
| Autograd Mechanics | <https://docs.pytorch.org/docs/stable/notes/autograd.html> | Official PyTorch documentation | Week 01 — reverse-mode autodiff | Supports leaves/non-leaves, graph behavior, and grad modes. | 2026-07-21 |
| Build the Neural Network | <https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html> | Official PyTorch tutorial | Week 01 — `nn.Module` state | Supports parameter/module registration and managed forward calls. | 2026-07-21 |
| Reproducibility | <https://docs.pytorch.org/docs/stable/notes/randomness.html> | Official PyTorch documentation | Week 01 — seeds/determinism | Qualifies reproducibility across versions, devices, and platforms. | 2026-07-21 |
| Numerical Accuracy | <https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html> | Official PyTorch documentation | Week 01 — floating-point behavior | Supports non-associativity and non-bitwise-equivalent computations. | 2026-07-21 |
| Attention Is All You Need | <https://arxiv.org/abs/1706.03762> | Primary research paper | Week 01 — attention shape preview | Supports the scaled dot-product attention equation; detailed attention remains Week 04. | 2026-07-21 |
| Machine Learning Interviews — About the Questions | <https://huyenchip.com/ml-interviews-book/contents/0-about-the-questions.html> | Interview collection methodology | Week 01 — question selection | Supports selecting recurring, implementation-oriented interview themes from a documented question pool. | 2026-07-21 |
| Deep Learning Interviews | <https://arxiv.org/abs/2201.00650> | Open interview-preparation book/paper | Week 01 — question selection | Cross-checks foundational deep-learning and implementation question coverage. | 2026-07-21 |
| Back Propagation Example | <https://commons.wikimedia.org/wiki/File:Back_Propagation_Example.svg> | Licensed external visual | Week 01 — autograd visual | Separates forward evaluation from reverse derivative paths. Authors: Andreas Maier, Christopher Syben, Tobias Lasser, Christian Riess. CC BY 4.0; unmodified local copy; SHA-1 verified. | 2026-07-21 |

### Week 02 — Neural Networks from Scratch

| Title | URL | Source type | Relevant topic/week | Why used | Accessed |
|---|---|---|---|---|---|
| Learning representations by back-propagating errors | <https://www.nature.com/articles/323533a0> | Primary research paper | Week 02 — backpropagation | Historical primary description of learning internal representations by propagating error derivatives. | 2026-07-21 |
| Understanding the difficulty of training deep feedforward neural networks | <https://proceedings.mlr.press/v9/glorot10a.html> | Primary research paper | Week 02 — initialization/gradient scale | Supports Xavier/Glorot initialization and saturation/gradient-scale discussion. | 2026-07-21 |
| Delving Deep into Rectifiers | <https://openaccess.thecvf.com/content_iccv_2015/html/He_Delving_Deep_into_ICCV_2015_paper.html> | Primary research paper | Week 02 — ReLU initialization | Supports Kaiming/He initialization for rectifier networks. | 2026-07-21 |
| Adam: A Method for Stochastic Optimization | <https://arxiv.org/abs/1412.6980> | Primary research paper | Week 02 — optimization | Defines Adam's adaptive first/second-moment update. | 2026-07-21 |
| Decoupled Weight Decay Regularization | <https://arxiv.org/abs/1711.05101> | Primary research paper | Week 02 — AdamW/regularization | Supports the distinction between adaptive-optimizer L2 penalties and decoupled weight decay. | 2026-07-21 |
| Dropout: A Simple Way to Prevent Neural Networks from Overfitting | <https://jmlr.org/papers/v15/srivastava14a.html> | Primary research paper | Week 02 — generalization | Supports dropout's training-time stochastic masking and evaluation distinction. | 2026-07-21 |
| Batch Normalization | <https://proceedings.mlr.press/v37/ioffe15.html> | Primary research paper | Week 02 — train/eval behavior | Supports mini-batch/running-statistic behavior; notes qualify the original explanatory story. | 2026-07-21 |
| `BCEWithLogitsLoss` | <https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html> | Official PyTorch documentation | Week 02 — stable binary loss | Verifies the fused sigmoid/BCE contract and log-sum-exp stability. | 2026-07-21 |
| `CrossEntropyLoss` | <https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html> | Official PyTorch documentation | Week 02 — multiclass loss | Verifies raw-logit and class-index target contracts. | 2026-07-21 |
| `torch.autograd.gradcheck` | <https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.html> | Official PyTorch documentation | Week 02 — gradient verification | Supports centered numerical checks and double-precision expectations. | 2026-07-21 |
| Optimizing Model Parameters | <https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html> | Official PyTorch tutorial | Week 02 — training loop | Supports gradient clearing, backward, and optimizer-step responsibilities. | 2026-07-21 |
| Representing XOR with a feed-forward network | <https://www.cs.toronto.edu/~axgao/cs486686_s19/slides/act06_neural_network_sol.pdf> | University exercise/solution | Week 02 — XOR capacity | Independent verification that two hidden units can represent XOR; canonical notes use an original constructive proof. | 2026-07-21 |
| CS231n Neural Networks, Part 1 | <https://cs231n.github.io/neural-networks-1/> | University notes | Week 02 — supplementary intuition | Concise supplementary treatment of affine units, activations, architecture, and representational power. | 2026-07-21 |
| 3Blue1Brown — Neural networks | <https://www.3blue1brown.com/topics/neural-networks> | Reputable visual explanation | Week 02 — further learning | Optional geometric and backpropagation intuition; no external visual was copied. | 2026-07-21 |
| Neural Networks and Deep Learning | <http://neuralnetworksanddeeplearning.com/> | Open educational book | Week 02 — further learning | Optional derivation-led reinforcement; not used as sole authority for claims. | 2026-07-21 |
| TensorFlow Playground | <https://playground.tensorflow.org/> | Interactive educational tool | Week 02 — further learning | Lets learners inspect hidden features and decision boundaries interactively. | 2026-07-21 |

### Week 03 — Text Representations to Attention-Ready Inputs

| Title | URL | Source type | Relevant topic/week | Why used | Accessed |
|---|---|---|---|---|---|
| Unicode Text Segmentation (UAX #29) | <https://unicode.org/reports/tr29/> | Unicode standard annex | Week 03 — code points, graphemes, boundaries | Defines default grapheme- and word-boundary rules and supports distinguishing visible graphemes from code points. | 2026-07-22 |
| Term frequency and weighting | <https://nlp.stanford.edu/IR-book/html/htmledition/term-frequency-and-weighting-1.html> | University-hosted textbook chapter | Week 03 — bag-of-words | Supports count and log-frequency baselines. | 2026-07-22 |
| TF–IDF weighting | <https://nlp.stanford.edu/IR-book/html/htmledition/tf-idf-weighting-1.html> | University-hosted textbook chapter | Week 03 — TF–IDF | Supports inverse-document-frequency weighting and its document-frequency basis. | 2026-07-22 |
| Dot products | <https://nlp.stanford.edu/IR-book/html/htmledition/dot-products-1.html> | University-hosted textbook chapter | Week 03 — sparse vector geometry | Supports cosine-normalized comparison in the vector-space model and its limits as a lexical representation. | 2026-07-22 |
| `TfidfVectorizer` | <https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html> | Official scikit-learn documentation | Week 03 — implementation contract | Verifies fit/transform behavior, vocabulary learning, IDF, normalization, and token-pattern defaults. | 2026-07-22 |
| Neural Machine Translation of Rare Words with Subword Units | <https://aclanthology.org/P16-1162/> | Primary research paper | Week 03 — BPE | Establishes the iterative pair-merge subword procedure used in the module’s toy implementation. | 2026-07-22 |
| SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing | <https://aclanthology.org/D18-2012/> | Primary research paper | Week 03 — raw-text subword models | Supports learning BPE or unigram subword models directly from raw sentences and treating whitespace explicitly. | 2026-07-22 |
| ByT5: Towards a Token-Free Future with Pre-trained Byte-to-Byte Models | <https://aclanthology.org/2022.tacl-1.17/> | Primary research paper | Week 03 — byte-level trade-offs | Supports the byte-level alternative and its robustness/sequence-length trade-offs without claiming universal superiority. | 2026-07-22 |
| Hugging Face Tokenizers — The tokenization pipeline | <https://huggingface.co/docs/tokenizers/main/pipeline> | Official library documentation | Week 03 — tokenizer contract | Defines normalization, pre-tokenization, model, and post-processing as separate pipeline stages. | 2026-07-22 |
| Hugging Face Transformers — Padding and truncation | <https://huggingface.co/docs/transformers/main/pad_truncation> | Official library documentation | Week 03 — batching | Verifies padding/truncation controls and the distinction between sequence content and batch-shape policy. | 2026-07-22 |
| How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models | <https://aclanthology.org/2021.acl-long.243/> | Primary research paper | Week 03 — multilingual tokenization | Supports evaluating tokenizer quality and language-specific vocabulary allocation instead of assuming equal efficiency across languages. | 2026-07-22 |
| A Neural Probabilistic Language Model | <https://www.jmlr.org/papers/v3/bengio03a.html> | Primary research paper | Week 03 — distributed representations | Early primary basis for jointly learned distributed word features in a neural language model. | 2026-07-22 |
| `torch.nn.Embedding` (PyTorch 2.6) | <https://docs.pytorch.org/docs/2.6/generated/torch.nn.Embedding.html> | Official PyTorch documentation | Week 03 — embedding lookup | Verifies table shapes, integer-index lookup, `padding_idx`, sparse-gradient option, and parameter behavior for the installed runtime. | 2026-07-22 |
| Efficient Estimation of Word Representations in Vector Space | <https://arxiv.org/abs/1301.3781> | Primary research paper | Week 03 — predictive static embeddings | Historical basis for efficient predictive word-vector learning; examples are presented as approximate learned regularities, not laws. | 2026-07-22 |
| GloVe: Global Vectors for Word Representation | <https://nlp.stanford.edu/projects/glove/> | Primary project/paper page | Week 03 — count-based dense embeddings | Supports learning dense vectors from global word-word co-occurrence statistics. | 2026-07-22 |
| Deep contextualized word representations | <https://aclanthology.org/N18-1202/> | Primary research paper | Week 03 — contextual-representation gap | Supports the distinction between one fixed word vector and representations that vary with sentence context. | 2026-07-22 |
| Man is to Computer Programmer as Woman is to Homemaker? Debiasing Word Embeddings | <https://papers.nips.cc/paper/2016/hash/a486cd07e4ac3d270571622f4f316ec5-Abstract.html> | Primary research paper | Week 03 — embedding bias | Demonstrates that distributional geometry can encode harmful social associations and should not be treated as neutral semantics. | 2026-07-22 |
| Attention Is All You Need | <https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html> | Primary research paper | Week 03 — sinusoidal position | Defines the original sinusoidal equations and motivates representability of fixed relative offsets. Attention mechanics remain Week 04. | 2026-07-22 |
| Neural Machine Translation by Jointly Learning to Align and Translate | <https://arxiv.org/abs/1409.0473> | Primary research paper | Week 03 — historical handoff | Provides the historical bridge to learned alignment; mechanics are deliberately deferred to Week 04. | 2026-07-22 |
| Machine Learning Interviews — NLP questions | <https://huyenchip.com/ml-interviews-book/contents/8.2.1-natural-language-processing.html> | Documented interview-question collection | Week 03 — interview selection | Cross-checks recurring tokenization, representation, and language-model interview themes. | 2026-07-22 |
| CS224N: Natural Language Processing with Deep Learning | <https://web.stanford.edu/class/cs224n/> | University course materials | Week 03 — supplementary learning | Optional structured reinforcement for word vectors and neural NLP; not used as sole claim authority. | 2026-07-22 |
| The Illustrated Word2vec | <https://jalammar.github.io/illustrated-word2vec/> | Reputable visual explanation | Week 03 — supplementary intuition | Optional visual intuition for lookup vectors, training objectives, and approximate geometry; technical claims are checked against primary sources. | 2026-07-22 |
| Learning Word Embedding | <https://lilianweng.github.io/posts/2017-10-15-word-embedding/> | Reputable technical explainer | Week 03 — supplementary intuition | Optional derivation-oriented overview of count- and prediction-based embeddings. | 2026-07-22 |
| Word embedding illustration | <https://commons.wikimedia.org/wiki/File:Word_embedding_illustration.svg> | Licensed external visual | Week 03 — embedding intuition | Fschwarzentruber, 2025; CC BY-SA 4.0; unmodified local copy; SHA-1 verified. Used only with metric/corpus/projection caveats. | 2026-07-22 |
| Absolute positional encoding | <https://commons.wikimedia.org/wiki/File:Absolute_positional_encoding.png> | Licensed external visual | Week 03 — position visual | Nils Blümer, 2025; CC BY 4.0; unmodified local copy; SHA-1 verified. The local notebook separately implements and checks its own convention. | 2026-07-22 |

### Week 04 — Self-Attention from Scratch

| Title | URL | Source type | Relevant topic/week | Why used | Accessed |
|---|---|---|---|---|---|
| Attention Is All You Need | <https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html> | Primary research paper | Week 04 — scaled dot-product and multi-head attention | Defines the attention equation, linear projections, parallel heads, concatenation/`W_O`, and the unit-variance score-scaling argument. | 2026-07-22 |
| `torch.nn.functional.scaled_dot_product_attention` (PyTorch 2.6) | <https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.scaled_dot_product_attention.html> | Official PyTorch documentation | Week 04 — SDPA parity and masks | Verifies tensor shapes, Boolean `True=allow` semantics, additive float masks, scaling, causal behavior, and the requirement to pass zero dropout during evaluation. | 2026-07-22 |
| `torch.nn.MultiheadAttention` (PyTorch 2.6) | <https://docs.pytorch.org/docs/2.6/generated/torch.nn.MultiheadAttention.html> | Official PyTorch documentation | Week 04 — MHA parity and masks | Verifies batch-first shapes, `key_padding_mask`, `attn_mask`, per-head returned weights, and Boolean `True=block` semantics. | 2026-07-22 |
| Transformer building blocks | <https://docs.pytorch.org/tutorials/intermediate/transformer_building_blocks.html> | Official PyTorch tutorial | Week 04 — implementation context | Cross-checks padding-mask use and SDPA-oriented building-block conventions without importing full-block mechanics into this week. | 2026-07-22 |
| What Does BERT Look at? An Analysis of BERT's Attention | <https://aclanthology.org/W19-4828/> | Primary research paper | Week 04 — head interpretation | Supports the qualified observation that some trained heads correlate with positional, syntactic, or coreference patterns. | 2026-07-22 |
| Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned | <https://aclanthology.org/P19-1580/> | Primary research paper | Week 04 — head specialization and redundancy | Supports presenting interpretable specialization as model-specific and emergent while noting that many heads can be pruned. | 2026-07-22 |
| Are Sixteen Heads Really Better than One? | <https://papers.nips.cc/paper_files/paper/2019/hash/2c601ad9d2ff9bc8b282670cdd54f69f-Abstract.html> | Primary research paper | Week 04 — head redundancy | Further guards against the claim that more heads or one unique role per head is universally better. | 2026-07-22 |
| Attention is not Explanation | <https://arxiv.org/abs/1902.10186> | Primary research paper | Week 04 — interpretation caveat | Provides evidence that attention magnitudes should not be treated as generally faithful explanations of model decisions. | 2026-07-22 |
| Machine Learning Interviews — About the Questions | <https://huyenchip.com/ml-interviews-book/contents/0-about-the-questions.html> | Interview collection methodology | Week 04 — interview selection | Supports prioritizing recurring why/how/when, edge-case, and implementation questions over definition-only recall. | 2026-07-22 |
| Deep Learning Interviews | <https://arxiv.org/abs/2201.00650> | Open interview-preparation book/paper | Week 04 — interview selection | Cross-checks deep-learning, tensor-shape, numerical, and implementation interview coverage. | 2026-07-22 |
| 3Blue1Brown — Attention in transformers, step by step | <https://www.3blue1brown.com/lessons/attention/> | Reputable visual explanation | Week 04 — supplementary intuition | Optional animation-led intuition; no image was copied and technical claims were independently checked. | 2026-07-22 |
| The Illustrated Transformer | <https://jalammar.github.io/illustrated-transformer/> | Reputable visual explanation | Week 04 — supplementary intuition | Optional popular visual walkthrough; no image was copied into the repository. | 2026-07-22 |
| The Annotated Transformer | <https://nlp.seas.harvard.edu/annotated-transformer/> | University-hosted implementation explainer | Week 04 — supplementary implementation | Optional line-by-line implementation companion; local API and mask contracts use official PyTorch documentation. | 2026-07-22 |

### Week 05 — Transformers End to End

| Title | URL | Source type | Relevant topic/week | Why used | Accessed |
|---|---|---|---|---|---|
| Attention Is All You Need | <https://arxiv.org/abs/1706.03762> | Primary research paper | Week 05 — vanilla block and encoder–decoder architecture | Grounds post-norm residual sublayers, position-wise FFN, decoder masking, cross-attention, and the original architecture without treating later variants as original. | 2026-07-22 |
| Layer Normalization | <https://arxiv.org/abs/1607.06450> | Primary research paper | Week 05 — LayerNorm | Grounds per-example feature normalization, learned gain/bias, and identical train/eval statistics. | 2026-07-22 |
| On Layer Normalization in the Transformer Architecture | <https://proceedings.mlr.press/v119/xiong20b.html> | Primary research paper | Week 05 — pre-norm versus post-norm | Supports the qualified gradient/optimization comparison without claiming universal pre-norm superiority. | 2026-07-22 |
| BERT | <https://arxiv.org/abs/1810.04805> | Primary research paper | Week 05 — encoder-only family | Canonical bidirectional encoder example and basis for the family-selection contrast. | 2026-07-22 |
| Improving Language Understanding by Generative Pre-Training | <https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf> | Primary research paper | Week 05 — decoder-only family | Canonical early multi-layer Transformer-decoder language-model example and next-token output path. | 2026-07-22 |
| Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer | <https://www.jmlr.org/papers/v21/20-074.html> | Primary research paper | Week 05 — encoder–decoder family | Canonical text-to-text encoder–decoder example used for task/information-flow selection. | 2026-07-22 |
| Using the Output Embedding to Improve Language Models | <https://arxiv.org/abs/1608.05859> | Primary research paper | Week 05 — weight tying | Supports reusing the input embedding as the output projection and the parameter-saving explanation. | 2026-07-22 |
| Tying Word Vectors and Word Classifiers | <https://arxiv.org/abs/1611.01462> | Primary research paper | Week 05 — weight tying | Independent primary basis for the tied input/output representation design. | 2026-07-22 |
| `torch.nn.Transformer` | <https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html> | Official PyTorch documentation | Week 05 — reference block contract | Cross-checks model width, heads, FFN, dropout, pre/post-norm option, masks, and source/target shape conventions. | 2026-07-22 |
| `torch.nn.LayerNorm` | <https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html> | Official PyTorch documentation | Week 05 — implementation contract | Verifies normalized axes, `eps`, affine parameters, shape preservation, and train/eval behavior. | 2026-07-22 |
| Hugging Face — Caching | <https://huggingface.co/docs/transformers/main/cache_explanation> | Official library documentation | Week 05 — cache semantics | Cross-checks per-layer K/V storage, cache update logic, attention-mask length, position handling, and inference-only warning. | 2026-07-22 |
| Hugging Face — Cache strategies | <https://huggingface.co/docs/transformers/kv_cache> | Official library documentation | Week 05 — cache boundary | Confirms dynamic/static cache trade-offs and provides an official bridge to later optimized serving work. | 2026-07-22 |
| Hugging Face — Generation strategies | <https://huggingface.co/docs/transformers/generation_strategies> | Official library documentation | Week 05 — decoding | Cross-checks greedy, sampling, top-k/top-p, beam, stopping, and generation-configuration behavior. | 2026-07-22 |
| TensorRT-LLM serving benchmark metrics | <https://nvidia.github.io/TensorRT-LLM/commands/trtllm-serve/run-benchmark-with-trtllm-serve.html> | Official NVIDIA documentation | Week 05 — TTFT/TPOT/ITL | Grounds metric definitions while the notes qualify queueing, transfer, scheduling, and workload effects. | 2026-07-22 |
| Machine Learning Interviews — About the Questions | <https://huyenchip.com/ml-interviews-book/contents/0-about-the-questions.html> | Interview collection methodology | Week 05 — interview selection | Supports how/why/when, ambiguity correction, failure diagnosis, and systems reasoning over definition-only recall. | 2026-07-22 |
| Deep Learning Interviews | <https://arxiv.org/abs/2201.00650> | Open interview-preparation book/paper | Week 05 — interview selection | Cross-checks block, architecture, computation, and implementation interview coverage. | 2026-07-22 |
| The Illustrated Transformer | <https://jalammar.github.io/illustrated-transformer/> | Reputable visual explanation | Week 05 — optional visual companion | Popular architecture walkthrough; no image copied and all local claims independently checked. | 2026-07-22 |
| The Annotated Transformer | <https://nlp.seas.harvard.edu/annotated-transformer/> | University-hosted implementation explainer | Week 05 — optional implementation companion | Connects the paper to code; Week 05 remains prose-only by deliberate lab ownership. | 2026-07-22 |

### Orientation — AI History and Foundations

| Title | URL | Source type | Relevant topic/week | Why used | Accessed |
|---|---|---|---|---|---|
| Explanatory memorandum on the updated OECD definition of an AI system | <https://www.oecd.org/en/publications/explanatory-memorandum-on-the-updated-oecd-definition-of-an-ai-system_623da898-en.html> | Intergovernmental technical memorandum | Orientation — practical AI-system definition | Supports the output-, objective-, autonomy-, and adaptiveness-oriented system framing while avoiding a philosophical claim about intelligence. | 2026-07-21 |
| Computing Machinery and Intelligence | <https://academic.oup.com/mind/article/LIX/236/433/986238> | Primary historical paper | Orientation — 1950 milestone | Supports Turing's imitation-game reframing and the caution that it is not a complete engineering definition. | 2026-07-21 |
| A Proposal for the Dartmouth Summer Research Project on Artificial Intelligence | <https://www-formal.stanford.edu/jmc/history/dartmouth/dartmouth.html> | Primary historical proposal | Orientation — 1955/1956 milestone | Supports the term, organizers, and ambitious research agenda. | 2026-07-21 |
| Our Story | <https://ai.dartmouth.edu/our-story> | Institutional history | Orientation — Dartmouth context | Corroborates the 1956 project and John McCarthy's organizing role. | 2026-07-21 |
| The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain | <https://doi.org/10.1037/h0042519> | Primary research paper | Orientation — early neural learning | Anchors the 1958 perceptron milestone without conflating it with a modern deep network. | 2026-07-21 |
| Some Studies in Machine Learning Using the Game of Checkers | <https://doi.org/10.1147/rd.33.0210> | Primary research paper | Orientation — early machine learning | Anchors Samuel's 1959 learning-through-experience milestone. | 2026-07-21 |
| Language and Machines: Computers in Translation and Linguistics | <https://www.nationalacademies.org/publications/20813> | Primary committee report | Orientation — evaluation/funding history | Supports the 1966 ALPAC milestone and the link between technical evidence, economics, and expectations. | 2026-07-21 |
| AI in the UK: ready, willing and able? — history section | <https://publications.parliament.uk/pa/ld201719/ldselect/ldai/100/10005.htm> | Official parliamentary report | Orientation — Lighthill/AI-winter nuance | Supports a cautious, UK-specific account of the 1973 review and explicitly notes uncertainty about its funding effect. | 2026-07-21 |
| A Short History of AI | <https://ai100.stanford.edu/2016-report/appendix-i-short-history-ai> | University study-panel history | Orientation — historical scaffold | Cross-checks parallel symbolic, learning, robotics, and expert-system developments; the notes retain the source's warning that the account is partial. | 2026-07-21 |
| An Evaluation of MYCIN's Advice | <https://doi.org/10.1016/0010-468X%2879%2990022-9> | Primary evaluation paper | Orientation — expert systems | Supports describing MYCIN as a controlled narrow evaluation rather than deployment proof. | 2026-07-21 |
| Learning representations by back-propagating errors | <https://www.nature.com/articles/323533a0> | Primary research paper | Orientation — 1986 backprop milestone | Supports the internal-representation result; wording qualifies popularization versus sole invention. | 2026-07-21 |
| Gradient-Based Learning Applied to Document Recognition | <https://leon.bottou.org/papers/lecun-98h> | Primary research paper/author archive | Orientation — practical CNN evidence | Demonstrates useful gradient-trained convolutional systems before the 2012 adoption inflection. | 2026-07-21 |
| ImageNet: A Large-Scale Hierarchical Image Database | <https://doi.org/10.1109/CVPR.2009.5206848> | Primary research paper | Orientation — data/benchmark enabler | Supports ImageNet's role as a large labeled benchmark. | 2026-07-21 |
| ImageNet Classification with Deep Convolutional Neural Networks | <https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html> | Primary research paper | Orientation — 2012 catalyst | Supports AlexNet's large-scale GPU-trained CNN result without calling it the birth of deep learning. | 2026-07-21 |
| Efficient Estimation of Word Representations in Vector Space | <https://arxiv.org/abs/1301.3781> | Primary research paper | Orientation — learned word representations | Supports the 2013 scalable dense-representation milestone. | 2026-07-21 |
| Neural Machine Translation by Jointly Learning to Align and Translate | <https://arxiv.org/abs/1409.0473> | Primary research paper | Orientation — attention milestone | Establishes learned neural attention before the 2017 Transformer. | 2026-07-21 |
| Attention Is All You Need | <https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html> | Primary research paper | Orientation — Transformer milestone | Supports the recurrence-free Transformer architecture and parallel-training claim at survey depth. | 2026-07-21 |
| BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding | <https://aclanthology.org/N19-1423/> | Primary research paper | Orientation — contextual pretraining/reuse | Supports the 2018/2019 broadly pretrained contextual-representation milestone. | 2026-07-21 |
| On the Opportunities and Risks of Foundation Models | <https://crfm.stanford.edu/report.html> | Primary research report | Orientation — foundation-model definition | Supports broad training plus downstream adaptation as a reuse pattern and emphasizes shared risks. | 2026-07-21 |
| Machine Learning | <https://www.cs.cmu.edu/~tom/files/MachineLearningTomMitchell.pdf> | Author-hosted textbook excerpt | Orientation — operational learning definition | Supports the task/performance/experience framing, used as one operational definition rather than a philosophical absolute. | 2026-07-21 |
| Rules of Machine Learning | <https://developers.google.com/machine-learning/guides/rules-of-ml> | Official engineering guidance | Orientation — baselines and lifecycle | Supports early metrics, simple baselines, trustworthy pipelines, and training-serving discipline. | 2026-07-21 |
| Production ML Systems: Monitoring Pipelines | <https://developers.google.com/machine-learning/crash-course/production-ml-systems/monitoring> | Official engineering guidance | Orientation — monitoring | Supports schemas, feature checks, slice monitoring, and live-quality discipline. | 2026-07-21 |
| Artificial Intelligence Risk Management Framework 1.0 | <https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10> | Official risk framework | Orientation — system reliability/risk | Supports lifecycle-wide governance, mapping, measurement, management, and contextual trustworthiness. | 2026-07-21 |
| Machine Learning Interviews — question methodology and workflow chapters | <https://huyenchip.com/ml-interviews-book/contents/0-about-the-questions.html> | Documented interview-question collection | Orientation — interview selection | Supports prioritizing recurring why/how/when, workflow, data, leakage, metric, and system-design judgment. | 2026-07-21 |
| Deep Learning Interviews | <https://arxiv.org/abs/2201.00650> | Open interview-preparation book/paper | Orientation — interview selection | Cross-checks broad foundational coverage and prevents a Transformer-only interview guide. | 2026-07-21 |

| Module | Primary sources selected | Official docs selected | Secondary intuition | Visual/license record | Review status |
|---|---|---|---|---|---|
| Week 01 — Tensors and PyTorch | Attention Is All You Need; Deep Learning Interviews | PyTorch tensor attributes, views, broadcasting, autograd, modules, reproducibility, numerical accuracy | ML Interviews methodology; Annotated Transformer and MicroGPT listed only as optional intuition | One external SVG: CC BY 4.0, creators/source/access/hash recorded; remaining visuals original | Complete |
| Week 02 — Neural Networks from Scratch | Backpropagation, Glorot, He, Adam, AdamW, Dropout, BatchNorm | PyTorch losses, autograd/gradcheck, Linear, optimization loop | Toronto XOR exercise; CS231n; Nielsen; 3Blue1Brown; TensorFlow Playground | Six original accessible SVGs and three notebook plots; no external image reused | Complete |
| Orientation | Turing; Dartmouth proposal; Rosenblatt; Samuel; ALPAC; MYCIN; backprop; LeCun; ImageNet/AlexNet; Word2Vec; Bahdanau attention; Transformer; BERT; foundation-model report | OECD definition; UK Parliament history; Google ML engineering guidance; NIST AI RMF | Stanford AI100 history; ML Interviews methodology; Deep Learning Interviews | Four original accessible SVGs; no external visual copied; manifest and content-source basis recorded | Complete |
| Week 03 — Text Representations to Attention-Ready Inputs | BPE; SentencePiece; ByT5; multilingual-tokenizer study; Bengio distributed representations; Word2Vec; GloVe; ELMo; embedding-bias study; Transformer position equations | Unicode UAX #29; PyTorch 2.6 `Embedding`; Hugging Face tokenizer pipeline and padding/truncation; scikit-learn TF–IDF | Stanford IR book; CS224N; Illustrated Word2vec; Lilian Weng; ML Interviews NLP list | Six original accessible SVGs; two verified Creative Commons local copies; three deterministic notebook plots; per-file manifest | Complete |
| Week 04 — Self-Attention from Scratch | Transformer; BERT-head analysis; Voita/Michel head-pruning studies; attention-interpretability study; Deep Learning Interviews | PyTorch 2.6 SDPA and `MultiheadAttention`; official Transformer-building-block tutorial | ML Interviews methodology; 3Blue1Brown; Illustrated Transformer; Annotated Transformer | Seven original accessible SVGs and two deterministic notebook plots; no external image copied; per-file manifest | Complete |
| Week 05 — Transformers End to End | Transformer; LayerNorm/pre-LN; BERT; GPT generative pretraining; T5; weight tying; Deep Learning Interviews | PyTorch Transformer/LayerNorm; Hugging Face caching/generation; TensorRT-LLM metrics | ML Interviews methodology; Illustrated Transformer; Annotated Transformer | Eight original accessible SVGs; no external image copied; per-file manifest and native-render QA | Complete |
| Weeks 06–07 | Pending per sequential module pass | Pending | Pending | Pending | Not started |
| Later syllabus and Projects 01–04 | Outside approved authoring scope | Outside approved authoring scope | Outside approved authoring scope | Outside approved authoring scope | Audit-only backlog |
