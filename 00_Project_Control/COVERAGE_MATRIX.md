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
| 03 | Text representations to attention | Canonical `03-text-representations-to-attention/text-representations-to-attention-*` pair and clean-executed lab |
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

## Week 03 re-audit before writing

| Week 03 concept | Existing coverage | Required improvement | Evidence / check | Status |
|---|---|---|---|---|
| Unicode text units and normalization | Donors use “character” as if it always meant one code point | Distinguish bytes, Unicode code points, and user-perceived grapheme clusters; explain that normalization is tokenizer-specific and can be lossy | Unicode UAX #29; deterministic NFC, Latin, Hindi, code-point, and UTF-8 checks | Complete |
| Sparse text representations | Absent from the donors | Add one-hot token vectors, bag of words, and TF-IDF as the bridge from discrete counts to learned dense vectors; make order loss explicit | From-scratch tiny-corpus one-hot/BoW/TF-IDF calculations, leakage warning, shapes, and Stanford IR source | Complete |
| Tokenizer pipeline contract | Donors equate tokenization with one model-specific BPE output | Separate normalization, pre-tokenization, subword model, post-processing, IDs, offsets, and decoding; state checkpoint coupling | Official four-stage tokenizer-pipeline contract; reversible toy checks; explicit downstream batching and inverse decoding distinctions | Complete |
| Granularity trade-offs | Character, word, and BPE comparisons are useful but categorical | Compare byte, grapheme/character, word, and subword units by vocabulary, sequence length, open-vocabulary behavior, and linguistic assumptions | Original trade-off diagram plus measured code-point, byte, whitespace, and mini-BPE counts | Complete |
| BPE mechanics and caveats | Clear merge walkthrough, but claims that pieces are morphemes and BPE has no unknowns | Retain the frequency-merge mechanism; show that pieces need not be linguistic and arbitrary-input coverage requires an initial alphabet, byte coverage, or fallback | Deterministic 32-merge mini-BPE, stable tie rule, encode/decode/unknown assertions, Sennrich and SentencePiece sources | Complete |
| Multilingual and code-mixed text | Only broad English-versus-other-language claims | Treat token fertility as an empirical property of a tokenizer/corpus; use Hindi, English, and Hinglish without equating fragmentation with comprehension | Controlled multilingual/code-mixed comparison and Rust et al. evidence; real Devanagari remains in computation | Complete |
| Batching, special tokens, padding, and truncation | Missing or scattered in later Transformer notes | Introduce `[PAD]`, `[UNK]`, sequence masks, rectangular `[B,T]` IDs, and truncation as data loss without teaching attention masks yet | BOS/EOS/right-padding collation, Boolean validity metadata, length invariants, and official padding/truncation docs | Complete |
| Token IDs and embedding lookup | Strong lookup intuition; donor allocates an unsafe `50,000×768` float64 table | Formalize IDs as addresses, `E:[V,D]`, lookup output `[B,T,D]`, and one-hot-matmul equivalence using a tiny PyTorch table | PyTorch 2.6 `nn.Embedding`, exact one-hot equivalence, ID/dtype/shape checks, and controlled selected-row SGD update | Complete |
| Distributional geometry | Donor downloads GloVe, calls it Word2Vec, and overstates nearest-neighbor/analogy guarantees | Build tiny co-occurrence → PPMI → SVD embeddings locally; teach cosine similarity, projection limits, corpus dependence, and bias | Download-free NumPy PPMI/SVD/cosine computation, finite/symmetry checks, qualified two-dimensional plot, and bias source | Complete |
| Static versus contextual representations | Useful `bank` polysemy motivation, but claims attention alone “solves” meaning | Distinguish token-table rows, static word vectors, hidden states, and contextual representations; present attention as a learned context mixer rather than a guarantee | Position-aligned context examples, equal lookup-row checks, representation comparison, and explicit Week 04 handoff | Complete |
| Positional information | Useful sine/cosine code; prose calls attention permutation-invariant and guarantees extrapolation | Use permutation-equivariance precisely, give the sinusoidal equations/frequency direction, compare fixed versus learned absolute signals, and qualify length generalization | Robust even/odd-width implementation, three frequency checks, heatmap, fixed-offset dot consistency, learned-table parameter check | Complete |
| Visual anchors | ASCII diagrams and unsafe notebook plots only | Add a coherent set of original accessible visuals for the representation ladder, granularity trade-off, BPE merges, embedding lookup/context gap, and positional order signal | Six accessible SVGs parsed and native-size rendered; two external licenses/checksums verified; three notebook plots inspected | Complete |
| Interview preparation | Twelve self-test prompts with only three answers | Create a non-duplicate guide spanning representation choice, tokenizer debugging, shapes, multilingual trade-offs, embedding limitations, and position reasoning | 20/20 questions have short, technical, and layman layers; six selective desi hooks; traps, follow-ups, and implementation checks | Complete |
| Notebook engineering | Forty-seven cells; three syntax errors, install/download cells, saved `NameError`, unsafe memory, reversed frequency explanation, and no attention implementation despite the title | Rebuild as deterministic, CPU-only, download-free text→position lab in the existing shared environment; stop before self-attention | 32 cells/17 code, 72 assertions, 3 plots, sequential counts, zero errors, repeated clean runs, signature `139.80972842` | Complete |
| Donor reconciliation | Three unsafe cross-module donors remain at the root | Retire `Transformers_Text_to_Attention.md` and `from_text_to_attention.ipynb` only after all unique Week 03 value is incorporated; retain the self-attention donor until Weeks 04–05 reconcile it | Week 03 donors retired after content diff; self-attention donor retained; safety-tag and Git-history recovery recorded | Complete |

## Week 04 re-audit before writing

| Week 04 concept | Existing coverage | Required improvement | Planned evidence / check | Status |
|---|---|---|---|---|
| Attention input contract | Week 03 ends with position-aware `[B,T,D]` states and a Boolean valid-token mask; the Week 04 lab dropped both batch and mask axes | Started from that exact contract without repeating tokenization or positional-encoding mechanics | Fixed two-example fixture, right padding, shape/dtype assertions, and reciprocal Week 03 link pass | Complete |
| Learned Q/K/V projections | Donor and lab had correct basic matrix products but over-literal “question/label/content” stories and unsupported fixed model dimensions | Treat Q/K/V as learned role-specific linear projections; label the retrieval analogy as limited and trace batch/head shapes | Manual element, vectorized result, shape table, and original projection visual pass | Complete |
| Compatibility scores | Existing material repeatedly called `QK^T` a metric similarity and equated a large score with semantic relevance | Define learned query-key compatibility; distinguish it from symmetric metric similarity and guaranteed interpretation | Asymmetry gap `0.70880984`, row/column checks, and attention-flow visual pass | Complete |
| Score scaling | Existing lab said `/sqrt(d_k)` simply prevents vanishing gradients; donor called it pure numerical stability | Explain the unit-variance assumption, variance growth with `D_h`, and softmax saturation/learning dynamics | Measured raw variances track `D_h`; scaled variances stay `0.980–1.021`; plot inspected | Complete |
| Softmax and value mixing | Existing prose called weights calibrated probabilities and contained fabricated weights that did not sum to one | Describe row-normalized mixing coefficients; separate weights from confidence and verify the weighted sum | Stable softmax, row sums, blocked zeros, and manual `weights @ V` parity pass | Complete |
| Padding and causal masks | Absent from the Week 04 lab; donor claimed nothing is fully ignored | Implement allow/block semantics, broadcasting, causal/padding masks, and their combination | Both wrong-order failures demonstrated; blocked/future weights are zero; heatmaps inspected | Complete |
| Fully masked rows | Not covered | Explain why all `-inf` logits make softmax undefined and require an explicit policy | Ordinary path produces NaNs; safe reference returns a verified zero row | Complete |
| Single-head implementation | Current NumPy function was unbatched, unmasked, output-only, and had no execution evidence | Build a batched, mask-aware reference implementation with explicit intermediate tensors | Manual context row matches; saved clean execution and finite-output assertions pass | Complete |
| Multi-head attention | Existing loop hid split/transpose mechanics and claimed one relation per head | Implement fused-width projections, `[B,H,T,D_h]` reshape, concatenation, and `W_O`; qualify specialization | Split/merge round trip, trace shapes, output contract, and original multi-head visual pass | Complete |
| PyTorch parity and mask conventions | Missing | Compare against functional SDPA and `nn.MultiheadAttention`; document inverse Boolean conventions | Identical weights, eval/zero dropout; output max diff `2.220e-16`, weight diff `1.110e-16` | Complete |
| Complexity and failure diagnosis | Scattered quadratic statements conflated attention-score memory, total block cost, and generation | State full-sequence compute/memory with all axes; cover transpose, broadcast, leakage, padding-row, dtype, and dropout failures | Score table verifies doubling `T` quadruples pair entries; 22-question guide and 14 rapid checks | Complete |
| Scope boundary | Legacy donor crosses into generation/KV cache; adjacent notes own residuals, normalization, FFN, full blocks, and modern variants | End at the attention output projection and preview the next dependency only | Boundary visual and code scan: zero full-block, decoding, cache, RoPE, GQA, or FlashAttention implementation | Complete |
| Visual anchors | Current notebook had random heatmaps; donor had ASCII diagrams with technical overclaims | Create a coherent original visual set and retain only plots that expose mechanics or failures | Seven accessible SVGs parse/render/inspect cleanly; two notebook plots inspected; manifest complete | Complete |
| Interview preparation | Donor had 12 Week 04 prompts with partial answers and mixed in cache questions | Create non-duplicate AI-engineering questions on shapes, masks, scaling, parity, complexity, and debugging | 22/22 short/build/layman layers; six selective desi hooks; 14 rapid implementation checks | Complete |
| Notebook engineering | Twenty-two cells, no IDs/counts/outputs, no clean-run proof, duplicated Week 03 pipeline, and unsupported model claims | Rebuild as CPU-only, deterministic, download-free lab in the existing shared environment | 26 cells/16 code, unique IDs, counts `1..16`, zero errors, two plots, signature `29.0732881936` | Complete |
| Donor reconciliation | `Transformers_Self_Attention_Part2.md` mixes valid Week 04 intuition with incorrect claims and Week 05 generation/cache material | Incorporate corrected Week 04 value; retain donor until Week 05 reconciles unique generation/cache material | Week 04 value reconciled; donor retained unchanged for Week 05; safety-tag/Git recovery remains | Complete |

## Week 05 re-audit record

| Coverage item | Finding before rebuild | Week 05 ownership decision | Required evidence | Re-audit status |
|---|---|---|---|---|
| Prerequisite recap | Current notes reteach tokenization, embeddings, position, and most Week 04 attention mechanics | Keep one compact input/attention contract and link back to Weeks 03–04 | No duplicate derivation; explicit prerequisite links | Complete |
| Complete vanilla decoder block | Residuals, LayerNorm, FFN, dropout, and ordering are present but not developed as one precise system | Own the full 2017-style decoder block, its equations, residual-stream shapes, and train/eval behavior | Original block visual, shape trace, failure checks | Complete |
| Pre-norm and post-norm | Current notes show pre-norm while discussing the original architecture without clearly separating the two | Teach both layouts precisely at comparison depth; defer RMSNorm and deep modern design to Week 06 | Equations and residual-path comparison; no RMSNorm implementation | Complete |
| Stack to language-model output | The path from final hidden states to logits, probability selection, and shifted targets is scattered | Own final normalization, LM head, logits, optional weight tying, and the conceptual next-token objective | End-to-end flow with `[B,T,D] → [B,T,V]`; training loop deferred | Complete |
| Mask taxonomy | Padding, causality, and loss masking are mixed across attention and objective discussion | Separate attention-read masks from loss-contribution masks and state their tensor responsibilities | Original taxonomy visual plus leakage/padding diagnostics | Complete |
| Architecture families | Encoder-only, decoder-only, encoder–decoder, self-attention, and cross-attention are useful but visually remote | Keep task-driven family selection and exact Q/K/V source/shape distinctions | Original architecture-family visual; sourced canonical examples | Complete |
| Training versus generation | Existing explanation is broadly correct but sometimes says words where the model operates on tokens | Own teacher-forced parallel forward computation versus sequential autoregressive token creation | Token-level comparison visual; detailed optimization deferred to Week 07 | Complete |
| KV-cache correctness | Retained donor says old K/V remain valid because token identity is unchanged and double-counts head dimensions | Explain layer-specific causal-prefix invariance, per-layer cache layout, append logic, and the exact byte formula | Cache-flow visual; worked byte calculation; donor error retired | Complete |
| Prefill and decode metrics | Existing material treats TTFT and TPS too absolutely | Separate prefill/decode work while acknowledging queueing, transfer, batching, kernels, sampling, and cache bandwidth | Metric table and bottleneck diagnosis | Complete |
| Decoding controls | Greedy, temperature, top-k, top-p, beam search, and stopping are useful Week 05 integration material | Keep mechanisms and selection trade-offs; do not claim they add knowledge or factuality | Worked distribution example and interview comparison | Complete |
| Systems accounting | Parameter, activation, score, and cache memory are mixed with Week 06 serving optimizations | Own vanilla parameter/shape/cache arithmetic; mention later optimizations only as a bounded handoff | Worked parameter/cache examples with assumptions | Complete |
| Notebook ownership | There is no Week 05 notebook; Weeks 04, 06, and 07 already form the implementation progression | Do not create a ceremonial notebook; use worked calculations and verification prompts in prose | README records decision; all required practice has an owning lab | Complete |
| Interview preparation | Current 28 questions duplicate Weeks 03–04 and include Week 06 upgrades plus later fine-tuning/quantization | Rebuild around block/system integration, cache reasoning, decoding, accounting, and debugging | 24/24 short, build, layman, trap/follow-up layers; eight selective desi hooks | Complete |
| Visual plan | Current notes rely heavily on Mermaid and one remote architecture image | Create original visuals for end-to-end flow, block anatomy, masks/families, training/decode, cache, memory, and scope handoff | Eight accessible SVGs parse, render, and inspect cleanly; manifest complete | Complete |
| Scope boundary | Current notes teach FlashAttention, GQA, PagedAttention, LoRA, QLoRA, and quantization in depth | Stop at vanilla end-to-end mechanics; Week 06 owns modern block upgrades and Week 07 owns the runnable training system | Boundary visual and code/heading scan show handoff-only mentions | Complete |
| Donor reconciliation | The root donor's last unique value is generation/KV-cache intuition, mixed with incorrect cache reasoning and unsupported model details | Incorporate only corrected unique value, then retire the donor under Git/tag recovery | Corrected value incorporated; donor retired; Git/tag recovery remains | Complete |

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
| Tokenization and embeddings as attention inputs | 04 | Canonical Week 03 notes/Q&A/lab plus visual and source manifests | No active-scope gap before attention mechanics | Technically reviewed; categorical donor claims corrected | Clean-executed 17-code-cell CPU lab; no downloads or installs | Six original SVGs, two licensed references, three notebook plots | Complete in Week 03 |
| Scaled dot-product self-attention | 04 | Canonical Week 04 notes/Q&A/lab and visual manifest | No active-scope gap before complete-block assembly | Compatibility/scaling/softmax claims reviewed against primary and official sources | Clean-executed; manual checks and SDPA parity pass | Original flow/scaling visuals plus measured notebook plot | Complete |
| Causal and padding masks | 04 | Canonical Week 04 notes/Q&A/lab | No active-scope gap | Allow/block conventions, all-masked policy, and padded-query distinction reviewed | Failure demos, zero blocked/future weights, and safe empty-row checks pass | Original flow/grid plus three-panel notebook heatmap | Complete |
| Multi-head attention and output projection | 04 | Canonical Week 04 notes/Q&A/lab | No active-scope gap before residual/norm/FFN | Shapes, `W_O`, head interpretation, parameter count, and complexity reviewed | Exact-weight `nn.MultiheadAttention` output/weight parity passes | Original split/merge and boundary visuals | Complete |
| Residuals, normalization, FFN, and full Transformer block | 05 | Canonical end-to-end notes/Q&A and visual manifest | No active-scope gap | Post/pre-norm, LayerNorm, dropout, residual/FFN shapes, and failures reviewed | No separate Week 05 notebook by design | Original block and boundary visuals verified | Complete |
| Vanilla Transformer end to end | 05 | Canonical 4,146-word notes and 24-question guide | No active-scope gap before Week 06 modernization | Block-to-logit, families, masks, decoding, accounting, and debugging reviewed | Worked calculations; Weeks 04/06/07 own the lab progression | Eight original accessible SVGs | Complete |
| KV cache fundamentals | 05 | Canonical notes/Q&A and corrected donor reconciliation | No active-scope gap at systems-reasoning depth | Layer-wise causal validity, cache layout/formula, prefill/decode, latency, and parity test reviewed | Full optimized implementation remains Week 06/07 practice | Original layer-wise cache and accounting visuals verified | Complete |
| MHA, MQA, and GQA | 06 | Modern-upgrades pair/notebook plus brief Week 05 handoff | Side-by-side correct code, shapes, quality/throughput trade-offs, PyTorch/serving implications | Medium–high prose | Component comparison incomplete | Partial diagrams | Deferred to Week 06 |
| RoPE, RMSNorm/SwiGLU, FlashAttention, paged attention | 06 | Modern-upgrades notes/Q&A/notebook | Source/math QA; optimized API example; avoid materialized repeats/device bugs | High static base | Static code present; not executed | Existing sourced visual needs author check | Deferred to Week 06 |
| MLA | 05 | No substantive coverage | Mechanism, latent compression, cache effect, shapes, comparison, verified primary source, code sketch | Missing | None | None | Missing |
| DSA (meaning unresolved) | 05 | None | Confirm expansion—likely DeepSeek Sparse Attention—then cover mechanism, trade-offs, source, and lab | Missing | None | None | Blocked on term clarification |
| Train a small modern language model | 07 | Small-model notes/Q&A/notebook | Safe profiles, deterministic eval, data/checksum/license, scheduler/AMP/resume, KV-cache generation | High conceptual base | Potentially costly/unsafe defaults; unexecuted | Workflow visual attribution incomplete | Deferred to Week 07 |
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
- Remaining critical repairs are concentrated in the later in-scope units: self-attention/Transformer legacy inaccuracies, unverified Week 04/06/07 execution, and later visual/source consistency. The neural and text-to-position defects are resolved.
- Brief or fragmentary only: RNN/LSTM, CNN, agents, multimodal/computer use, fine-tuning foundations, RLHF, and portions of advanced systems.
- Substantively absent: Hugging Face end to end, observability/tracing, vector databases/RAG, context engineering, agent frameworks, agent memory, MCP, hands-on fine-tuning, agent evaluation/testing, voice/image/video labs, and all four projects.

## Completion accounting

For the approved build scope, **5 of 8 active teaching units (62.5%)** are marked complete. All later rows remain an audit record rather than an active completion obligation. Orientation and Weeks 01–04 have passed their unit-level completion gates.
