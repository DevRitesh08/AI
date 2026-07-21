# Syllabus Coverage Matrix

## Reading the matrix

The supplied image has no calendar-week labels. “Module” in the full audit matrix follows the image's order: one inferred orientation module, then numbered Modules 01–20. Status is conservative: no module is marked complete until its content, notebook, sources, links, and visuals pass the repository QA gates.

## Approved active build scope

The user approved work only through the existing `Training first model` material, described as approximately Week 7. The active teaching order is:

| Active week | Topic | Source material |
|---:|---|---|
| 00 | AI history and foundations | `00-orientation-ai-history/ai-history-and-foundations-*` |
| 01 | Tensors and PyTorch foundations | `01-tensors-and-pytorch/tensors-and-pytorch-*` |
| 02 | Neural networks from scratch | Canonical neural pair, legacy neural note, neural notebook, local visuals |
| 03 | Text representations to attention | `from_text_to_attention.ipynb` plus corrected Transformer foundations |
| 04 | Self-attention from scratch | `04-self-attention-from-scratch/self-attention-from-scratch-lab.ipynb` plus reconciled prose |
| 05 | Transformers end to end | `05-transformers-end-to-end/transformers-end-to-end-*` plus corrected unique legacy material |
| 06 | Modern Transformer upgrades | `06-modern-transformer-upgrades/modern-transformer-upgrades-*` |
| 07 | Training first model | `07-training-first-model/small-modern-llm-training-*` |

Everything after that semantic boundary is **audit-only backlog**. No later module, project, or empty folder will be created without explicit future authorization. Optional RNN/CNN material also remains backlog rather than being auto-authored in this pass.

## Orientation re-audit before writing

| Orientation concept | Existing coverage | Required improvement | Planned evidence / check | Status |
|---|---|---|---|---|
| Scope and navigation | Broad 694-line survey with broken numbering and a second H1 | Reframed as a concise prerequisite map for Weeks 01–07; added reciprocal navigation and an explicit no-notebook decision | One H1; four Markdown artifacts; zero broken local links | Complete |
| AI taxonomy | AI/ML/DL/LLM hierarchy appeared several times | Defined AI as the umbrella; distinguished symbolic, statistical, neural, and hybrid traditions; separated generative, foundation, task-specific, and system labels | Original paradigm map plus interview recall checks | Complete |
| Historical narrative | Started abruptly in the 1990s and implied a replacement ladder | Built a sourced, multi-lane history from Turing/Dartmouth through attention and broadly reusable pretrained models; qualified regional funding contractions | Primary/institutional sources and rendered original timeline | Complete |
| Rules, learned parameters, and hybrids | Useful comparison mixed with categorical interpretability and capability claims | Explained when explicit rules, classical ML, deep learning, and hybrids fit without a universal winner | UPI fraud hybrid example and decision table | Complete |
| Training, inference, model, and system | Concepts were scattered and post-training appeared as one universal recipe | Separated parameter-changing stages, held-out evaluation, fixed-parameter inference, and the deployed socio-technical system | Rendered lifecycle diagram with a governed revision/retraining loop | Complete |
| Learning paradigms | Supervised, unsupervised, self-supervised, and RL were treated as disjoint and uniformly error-correcting | Defined each by its learning signal; noted taxonomy overlap and immediate or delayed rewards | Compact comparison table and scenario checks | Complete |
| Generalization and evaluation | Train/validation/test coverage repeated and overstated static random splits | Connected objectives, deployment-relevant splits, leakage, metrics, thresholds, baselines, and failure costs | Exam-paper leakage analogy, UPI framing, and interview checks | Complete |
| Representation-learning bridge | Detailed n-gram, embedding, RNN, attention, and Transformer mechanics duplicated later weeks | Kept only the problem/limitation/dependency bridge; deferred equations and architecture mechanics to Weeks 03–05 | Week roadmap links; strict scope scan found zero detailed later-topic terms | Complete |
| Modern AI engineering | Prose focused on models and later agent topics | Added problem framing, data, representation, objective, evaluation, deployment constraints, monitoring, and human controls | Lifecycle visual and offline-to-production interview diagnosis | Complete |
| Reliability and limits | Hallucination, safety, and alignment coverage was broad but reductive | Treated fluent output as unverified until evaluated; covered shift, privacy, security, bias, misuse, abstention, and oversight at orientation depth | NIST AI RMF source and risk checklist | Complete |
| Visual anchors | Six Mermaid diagrams mixed taxonomies, implied replacement, or duplicated later modules | Replaced them with four original accessible SVGs: paradigm map, dependency timeline, lifecycle, and Week 00–07 roadmap | Four XML/accessibility passes; native-size renders visually inspected; visual manifest complete | Complete |
| Interview preparation | 25 questions became a mini-Transformer guide and omitted recurring ML workflow judgment | Rebuilt around 20 recurring foundation, framing, split/leakage, metric, baseline, production, and reliability questions | 20/20 short, technical, layman, trap, and follow-up layers; 14 implementation checks; seven selective desi hooks | Complete |
| Notebook decision | No Orientation notebook existed | Kept Orientation reading-first; hands-on work begins in Week 01 because code here would add ceremony rather than a testable concept | README records rationale; no placeholder notebook | Complete |

## Week 01 re-audit before writing

| Week 01 concept | Existing coverage | Required improvement | Planned evidence / check | Status |
|---|---|---|---|---|
| Tensor contract | Shape, stride, dtype, device, autograd history | Added layout, qualified dense-strided assumptions, standardized terminology | Official PyTorch tensor attributes; property assertions | Complete |
| Construction and storage sharing | Basic construction | Compared `tensor`, `as_tensor`, `from_numpy`, `clone`, and `detach` | Mutation/storage-sharing tests | Complete |
| Shape operations | Reshape, transpose, head splitting | Added indexing, squeeze/unsqueeze, stack/cat, reductions, `keepdim` | Shape assertions and one deliberate failure | Complete |
| Views and contiguity | Strong conceptual explanation | Demonstrated transpose → failing `view` → safe `reshape`; clarified `reshape` may copy | Official tensor-view semantics; stride assertions | Complete |
| Broadcasting | Right-alignment and accidental `[4,4]` case | Clarified logical expansion versus result allocation; added zero-stride/in-place warning | Official broadcasting semantics; valid and accidental examples | Complete |
| Dtype and device | Basic metadata/GPU overview | Added autograd dtype constraints, class-index dtype, explicit movement and mismatch failure | Official attributes docs; same-device assertions | Complete |
| Autograd | Scalar reverse-mode example and accumulation | Added leaves/non-leaves, VJPs, detach sharing, graph lifetime, grad checking, and grad modes | Official autograd mechanics; finite-difference comparison | Complete |
| `nn.Module` | Small regression model | Explained registered parameters/buffers/state and explicit train/eval validation path | Official module tutorial; state/gradient assertions | Complete |
| Reproducibility/numerics | Seed and finite checks | Distinguished repeatability from cross-platform determinism and bitwise equality | Official reproducibility and numerical-accuracy notes | Complete |
| Visual anchors | Mermaid flow plus matrix/backprop visual | Added original tensor-contract and broadcasting visuals; localized a licensed backprop SVG | Link/alt/license/hash review | Complete |
| Interview preparation | 15 strong questions | Corrected broadcasting/detach/microbatch/BF16 nuances; added parameter/buffer, expand/repeat, and VJP | ML Interviews methodology + Deep Learning Interviews; 18 non-duplicate answered Q&As | Complete |
| Notebook execution | Static syntax only; no outputs/cell IDs | Rebuilt with IDs, CPU-safe runtime, small outputs, and final verification | Fresh-kernel run: 14/14 sequential code cells, zero errors, final `PASS` | Complete |

## Week 02 re-audit before writing

| Week 02 concept | Existing coverage | Required improvement | Planned evidence / check | Status |
|---|---|---|---|---|
| Affine neuron and dense-layer shapes | Equations and examples across canonical and legacy notes | Standardized `X @ W + b`, batch axes, bias broadcasting, parameter counting, and a worked rent example | Shape table, original diagrams, assertions | Complete |
| Need for nonlinearities | Conceptual explanation and a legacy slide image | Proved affine-stack collapse and replaced the untrusted image | Algebraic derivation and original SVG | Complete |
| XOR capacity | Notebook experiment and prose | Corrected the capacity claim and separated representation from optimization | Multiple explicit two-unit constructions plus deterministic trained models | Complete |
| Activations and derivatives | Sigmoid, tanh, ReLU, leaky ReLU, GELU | Clarified saturation, dead gates, derivative-at-zero convention, and contextual choices | Stable sigmoid and finite-value checks | Complete |
| Output heads and losses | MSE/BCE/cross-entropy discussion | Paired raw logits with stable fused losses across task types | `BCEWithLogitsLoss` exact parity and contract table | Complete |
| Backpropagation | Strong prose; notebook derivative/order defects | Corrected the MSE factor and enforced one parameter snapshot per backward pass | Shape-aware derivation, centered finite differences, no-mutation assertion | Complete |
| NumPy implementation | Working but global-state/order dependent | Rebuilt as pure forward/backward functions with stable sigmoid and returned gradients | Maximum gradient-check error `3.657e-11`; deterministic XOR solved | Complete |
| PyTorch parity | Separate modern comparison | Loaded identical parameters and compared logits, loss, and every gradient | Logits/loss difference 0; largest gradient difference `1.735e-18` | Complete |
| Training and optimization | GD/SGD/momentum/Adam coverage | Removed uncontrolled causal claims and added one-factor-at-a-time guidance | 100% XOR accuracy and controlled learning-rate diagnostic | Complete |
| Initialization and failure modes | Symmetry, vanishing/exploding gradients, dead ReLUs | Qualified claims and connected symptoms to direct inspections/fixes | Failure-mode table and debug checklist | Complete |
| Visual anchors | Six root PNGs with unknown provenance and several inaccuracies | Replaced them with six original, accessible semantic SVGs | XML parse, headless render, alt text, relative links, manifest | Complete |
| Interview preparation | 20-question base | Added fused-loss, reverse-mode, grad-mode, tiny-batch, generalization, and fair-ablation coverage | 24 non-duplicate questions, each with four answer layers | Complete |
| Notebook execution | Existing notebook had critical correctness defects and no trustworthy run | Rebuilt with IDs, deterministic assertions, saved outputs, and CPU-safe clean run | 25 cells after one navigation-only audit addition, 14 sequential code cells, zero errors, 12 final `PASS` checks | Complete |

## First-three-unit consistency audit

| Cross-week contract | Audit finding | Resolution | Status |
|---|---|---|---|
| Dense-layer notation | Week 01 used PyTorch storage orientation while Week 02 used derivation orientation without a bridge | Added explicit `W_math: [D_in,D_out]` versus `nn.Linear.weight: [D_out,D_in]` and bias-shape conversion contracts | Complete |
| Training-loop order | Week 01's diagram differed from its code and Week 02 | Standardized clear → forward → loss → backward → optional clip → step and documented the true invariant | Complete |
| Navigation and artifact labels | Orientation was reciprocal; Weeks 01–02 were local-only or one-ended | Added consistent previous/home/module/notes/lab/interview/visual/next navigation, including notebook Markdown cells | Complete |
| Interview progression | One evaluation-mode question was duplicated; desi hooks had become mechanical | Replaced the duplicate with state-leakage reasoning and retained eight selective hooks in each numbered interview guide | Complete |
| Visual manifest accuracy | Two Week 01 rows overstated diagram semantics; external SVG accessibility limitation was implicit | Corrected row descriptions and documented the checksum-preserved SVG limitation and Markdown-alt mitigation | Complete |
| Local integrity | Cross-linked notes, guides, manifests, notebooks, and adjacent units could regress | Zero broken local links; notebook JSON/IDs/execution evidence and SVG checksum verified | Complete |

## Full syllabus audit record

| Topic | Module | Existing material | Missing or weak coverage | Quality now | Code state | Visual state | Status |
|---|---:|---|---|---|---|---|---|
| What AI is; symbolic, statistical, neural, and hybrid traditions | Orientation | Rebuilt canonical notes, interview guide, README, and visual manifest | No active-scope gap | Technically and historically reviewed | Notebook deliberately unnecessary | Four original accessible SVGs, native-size rendered | Complete |
| Backpropagation and NLP history | Orientation | Sourced multi-lane timeline plus Week 02–05 roadmap links | No orientation-depth gap; mechanics remain in their owning weeks | Qualified survey complete | Demonstrations remain in owning weeks | Original dependency timeline | Complete at survey depth |
| Tensors, shapes, broadcasting, autograd, PyTorch basics | 01 | Canonical tensor notes/Q&A/notebook and visual manifest | No active-scope gap | Technically reviewed | Clean-executed; 14 code cells; final checks pass | Original Mermaid/notebook visuals plus checksum-verified CC BY 4.0 SVG | Complete |
| Neuron, layers, activations, forward pass | 02 | Canonical neural notes/Q&A/notebook and original visual set | No active-scope gap | Technically reviewed | Deterministic NumPy and PyTorch implementations pass | Six original accessible SVGs | Complete |
| Loss, gradient descent, backpropagation | 02 | Canonical neural and tensor materials | No active-scope gap | Technically reviewed | Gradient check and exact framework parity pass | Original computation graph and training loop | Complete |
| PyTorch training/debugging workflow | 02 | Tensor/neural notebooks and notes | No active-scope gap | Technically reviewed | Clean-executed; controlled experiments and assertions pass | Original loop/curve visuals plus notebook plots | Complete |
| RNN motivation and recurrence | 02 optional | Brief survey references | Equations, hidden state, unrolling, BPTT, code lab, failure cases | Low | No dedicated code | No dedicated visual | Missing as a module |
| LSTM/GRU and sequential-model trade-offs | 02 optional | Brief mentions | Gate mechanics, gradient path, shapes, PyTorch comparison, when recurrence still helps | Low | No dedicated code | No dedicated visual | Missing as a module |
| Convolution intuition and CNN fundamentals | 03 optional | Minimal AlexNet/history mentions | Kernels, stride, padding, receptive field, channels, pooling, code | Low | No dedicated code | No dedicated visual | Missing as a module |
| CNN engineering and modern relevance | 03 optional | Almost none | Transfer learning, vision backbones, inductive bias, compute trade-offs, interview cases | Low | No lab | No visual | Missing as a module |
| Tokenization and embeddings as attention inputs | 04 | Older Transformer prose; broken text-to-attention notebook; end-to-end notes | Correct categorical claims; distinguish byte/character/subword behavior; safe examples | Mixed | One broken notebook; unsafe allocations/network install | Some sourced/Mermaid content | Partial; critical notebook fixes |
| Scaled dot-product self-attention | 04 | End-to-end prose; current Week 04 lab; older root notes | Tight derivation, scaling explanation, batch-aware implementation, numerical checks | Medium–high base | Static syntax clean; not executed | Useful diagrams exist; require consistency pass | Strong existing; QA pending |
| Causal and padding masks | 04 | Prose coverage | Mask-before-softmax implementation, failure demonstration, broadcasting shapes | Medium | Missing in simple-attention lab | Needs focused original diagram | Partial |
| Multi-head attention, residuals, normalization | 04 | Transformer notes and component lab | PyTorch parity in simple lab; end-to-end block assembly; pre/post-norm comparison | Medium–high | Partial implementations; no execution proof | Several diagrams | Partial |
| Vanilla Transformer end to end | 05 | End-to-end notes/Q&A; two older notes | Reconcile errors/duplicates; connect all notebooks; encoder/decoder distinctions | High canonical base; mixed legacy | MHA-only skeleton is presented near GQA discussion | Strong visual base, some remote dependencies | Strong existing; QA pending |
| KV cache | 05 | Modern-upgrades notes/Q&A; older notes | Correct formula; actual incremental-decoding implementation; cache layout and memory exercise | Medium | No complete cache implementation | Concept visual needs verification | Partial |
| MHA, MQA, and GQA | 05 | Modern-upgrades pair and end-to-end notes | Side-by-side correct code, shapes, quality/throughput trade-offs, PyTorch/serving implications | Medium–high prose | Component comparison incomplete | Partial diagrams | Partial |
| RoPE, RMSNorm/SwiGLU, FlashAttention, paged attention | 05 | Modern-upgrades notes/Q&A/notebook | Source/math QA; optimized API example; avoid materialized repeats/device bugs | High static base | Static code present; not executed | Existing sourced visual needs author check | Strong existing; QA pending |
| MLA | 05 | No substantive coverage | Mechanism, latent compression, cache effect, shapes, comparison, verified primary source, code sketch | Missing | None | None | Missing |
| DSA (meaning unresolved) | 05 | None | Confirm expansion—likely DeepSeek Sparse Attention—then cover mechanism, trade-offs, source, and lab | Missing | None | None | Blocked on term clarification |
| Train a small modern language model | 05 | Small-model notes/Q&A/notebook | Safe profiles, deterministic eval, data/checksum/license, scheduler/AMP/resume, KV-cache generation | High conceptual base | Potentially costly/unsafe defaults; unexecuted | Workflow visual attribution incomplete | Partial; runtime QA pending |
| Hugging Face datasets | 06 | Isolated mentions at most | Loading, streaming, transforms, splits, caching, data cards, practical lab | Missing | None | None | Missing |
| Hugging Face models/tokenizers/Trainer/PEFT | 06 | Scattered library references | End-to-end workflow, model cards, inference, fine-tuning bridge, versioned official docs | Low | No dedicated lab | None | Missing as a module |
| Hugging Face Hub and Spaces | 06 | None | Authentication, repositories, artifacts, demos, deployment constraints, safe publishing | Missing | None | None | Missing |
| Instrumenting LLM calls | 07 | None | Structured events, prompts/responses, token/cost/latency metrics, privacy | Missing | None | None | Missing |
| Tracing and observability | 07 | None | Trace/span model, evaluation hooks, debugging, OpenTelemetry/vendor-neutral lab | Missing | None | None | Missing |
| Embeddings and vector search | 08 | Basic embeddings in Transformer content | Retrieval embeddings, similarity, indexing, metadata filters, failure cases | Low | No vector-search lab | No retrieval visual | Missing as a module |
| Vector databases | 08 | None | Index types, CRUD, persistence, multitenancy, latency/recall trade-offs, practical lab | Missing | None | None | Missing |
| RAG pipeline and evaluation | 08 | None | Ingestion, chunking, retrieval, reranking, generation, citations, evaluation, security | Missing | None | None | Missing |
| Context engineering fundamentals | 09 | Scattered prompt/context mentions | Context budget, instruction hierarchy, assembly, compression, provenance | Low | No dedicated lab | None | Missing as a module |
| Summarization and data collection | 09 | None | Lossy compression, rolling summaries, extraction, data quality, consent/privacy, evaluation | Missing | None | None | Missing |
| Agent loop from first principles | 10 | High-level agent survey in fundamentals | State/action/observation loop, tool schemas, termination, errors, budgets | Low–medium | No framework built | Basic conceptual diagrams at most | Missing as a complete module |
| Build an agent framework | 10 | None | Minimal implementation, tool dispatch, state, policies, retries, trace, tests | Missing | None | None | Missing |
| Agent frameworks | 11 | Mentions only | Comparative architecture, selection criteria, lock-in, state graphs, hands-on implementations | Missing | None | None | Missing |
| Agent memory | 12 | No dedicated coverage | Working/episodic/semantic/procedural memory, write/read policy, retrieval, forgetting, eval | Missing | None | None | Missing |
| MCP | 13 | None | Protocol concepts, client/server lifecycle, tools/resources/prompts, security, local lab | Missing | None | None | Missing |
| Computer-use agents | 14 | Broad paragraph only | Perception/action loop, grounding, browser/desktop safety, recovery, evaluation | Low | No lab | None | Missing as a module |
| Multimodal agents | 14 | Broad paragraph only | Image/audio/video inputs, fusion/tooling patterns, latency/cost, safety, practical lab | Low | No lab | None | Missing as a module |
| What fine-tuning is | 15 | SFT/RLHF/LoRA overview in fundamentals/Transformer material | Decision framework vs prompting/RAG, data format, objectives, overfitting, evaluation | Low–medium | No focused lab | No dedicated visual | Partial |
| Fine-tune a model for a use case | 16 | None | Dataset design, baseline, PEFT/full FT, training, checkpoints, evaluation, packaging | Missing | None | None | Missing |
| RL fine-tuning | 17 | Minimal RLHF theory | Preference data, reward/verifier signals, PPO/DPO/GRPO-style distinctions as appropriate, stability, safety | Low | No lab | None | Missing as a module |
| Agent evaluations | 18 | None | Task suites, trajectories, graders, pass@k, cost/latency, deterministic fixtures, human review | Missing | None | None | Missing |
| Testing agents | 18 | None | Unit/integration/e2e tests, mocked tools, adversarial cases, regression gates, CI | Missing | None | None | Missing |
| Advanced topics | 19 | Partial scaling, serving, quantization, optimized attention | Scope undefined; likely distributed inference/training, quantization, speculative decoding, security, or emerging architectures | Medium fragments | Some component code | Partial | Partial; scope clarification needed |
| Voice systems | 20 | Broad mention only | ASR/TTS pipeline, streaming, turn taking, latency, evaluation, safety | Low | No lab | None | Missing as a module |
| Image systems | 20 | Broad mention only | Vision-language and generation workflows, tool use, evaluation, safety | Low | No lab | None | Missing as a module |
| Video systems | 20 | Broad mention only | Sampling/temporal context, multimodal retrieval/generation, compute, evaluation | Low | No lab | None | Missing as a module |
| Build an agent framework | Project 01 | No project artifact | Requirements, milestones, implementation, tests, tracing, README, rubric | Missing | None | None | Missing |
| RL fine-tuning plus evaluation writing | Project 02 | No project artifact | Dataset/reward design, training experiment, eval suite, report, reproducibility | Missing | None | None | Missing |
| Devin-style coding agent | Project 03 | No project artifact | Safe educational scope, repo/shell loop, planning, patching, tests, sandboxing, evaluation | Missing | None | None | Missing; scope clarification needed |
| Memory framework | Project 04 | No project artifact | Memory schema, policies, retrieval/forgetting, privacy, eval harness, integration | Missing | None | None | Missing |

## Coverage summary

- Strong existing foundations: orientation/history, tensors/PyTorch, neural-network prose, simple attention, end-to-end Transformers, modern Transformer components, and small-model training.
- Critical repairs before those foundations can be called complete: neural notebook math/state bugs; broken text-to-attention notebook; Transformer legacy inaccuracies; unverified execution; visual provenance; navigation and source consistency.
- Brief or fragmentary only: RNN/LSTM, CNN, agents, multimodal/computer use, fine-tuning foundations, RLHF, and portions of advanced systems.
- Substantively absent: Hugging Face end to end, observability/tracing, vector databases/RAG, context engineering, agent frameworks, agent memory, MCP, hands-on fine-tuning, agent evaluation/testing, voice/image/video labs, and all four projects.

## Completion accounting

For the approved build scope, **3 of 8 active teaching units (37.5%)** are marked complete. All later rows remain an audit record rather than an active completion obligation. Orientation and Weeks 01–02 have passed their unit-level completion gates.
