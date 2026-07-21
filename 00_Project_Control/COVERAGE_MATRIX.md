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

| Topic | Module | Existing material | Missing or weak coverage | Quality now | Code state | Visual state | Status |
|---|---:|---|---|---|---|---|---|
| What AI is; symbolic AI → ML → DL → Transformers | Orientation | Current canonical orientation pair | Repair ordering; nuance the historical narrative; distinguish important branches and present-day AI engineering | Medium–high | Small conceptual snippets only | Some Mermaid, but consistency/source pass needed | Strong existing; QA pending |
| Backpropagation and NLP history | Orientation | Fundamentals plus neural/Transformer materials | Coherent timeline; precise bridge from statistical NLP and representation learning to attention | Medium | Scattered demonstrations | Scattered visuals | Partial |
| Tensors, shapes, broadcasting, autograd, PyTorch basics | 01 | Tensor notes/Q&A/notebook | `view` vs `reshape`, dtype/device, detach/inference, clean execution | High static base | Static syntax clean; not executed | One remote visual plus text explanations | Strong existing; QA pending |
| Neuron, layers, activations, forward pass | 01 | Canonical neural notes/Q&A/notebook; legacy note; local images | Consolidation, shape discipline, better original diagrams | High canonical prose; mixed overall | Notebook has global-state/order risks | Six legacy images, several misleading or redundant | Partial; critical fixes pending |
| Loss, gradient descent, backpropagation | 01 | Neural and tensor materials | Correct MSE derivative; update-order fix; BCE-logit path; derivation and gradient checks | Mixed | Critical correctness bugs in neural notebook | Existing backprop visuals are weak/unsourced | Partial; critical fixes pending |
| PyTorch training/debugging workflow | 01 | Tensor/neural notebooks and notes | Controlled experiment, reusable loop, seeds, train/eval modes, assertions, clean outputs | Medium–high base | Not reproducibly executed | Training loop needs a clear original visual | Partial |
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

For the approved build scope, **0 of 8 active teaching units** are marked complete. All later rows remain an audit record rather than an active completion obligation. This is deliberately stricter than content presence: existing active material must still pass canonicalization, source, execution, visual, and link gates.
