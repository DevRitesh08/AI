# Phase 1 QA Report

## Executive result

The repository has valuable foundations for AI history, tensors/PyTorch, neural networks, attention, Transformers, modern attention variants, and small-model training. It is not yet a coherent or reproducibly runnable 20-module curriculum. Phase 1 found two high-priority notebook problem areas, multiple legacy technical inaccuracies, unverified execution across all notebooks, weak visual provenance, and major gaps from Hugging Face onward.

No original teaching artifact was modified during this audit.

## Audit boundary

- Audit type: recursive, read-only content and structure assessment.
- Files in scope: 34 non-Git files.
- Teaching prose: all 15 Markdown files, approximately 53,998 words.
- Code: all six notebooks, inspected as notebook JSON and Python source where applicable.
- Assets: all six local PNGs and the visuals referenced from teaching Markdown.
- Runtime execution: not performed; the current environment lacks the needed dependency set and the repository has no reproducible environment specification.

## QA status by area

| Area | Result | Severity | Resolution status |
|---|---|---:|---|
| Repository safety | Originals unchanged; dedicated audit branch active | Pass | Complete for Phase 1 |
| File inventory | 34 files and two empty directories classified | Pass | Complete for Phase 1 |
| Curriculum mapping | Orientation + 20 numbered modules + four projects mapped | Pass with inference | Awaiting structure approval |
| Relative Markdown links | Every syntactically valid relative link resolved | Pass | Legacy malformed-image bundle retired in Week 02; sequential rechecks remain clean |
| External URL reachability | 55 HTTP 200; one rate limit; 20 arXiv TLS-inconclusive | Limited | Recheck per module/source |
| Notebook syntax | Phase 1 donor had three syntax errors | Critical historical finding | Resolved for Week 03 by canonical rebuild and donor retirement |
| Notebook correctness | Neural notebook had math/backprop logic defects | Critical historical finding | Resolved in Week 02 |
| Notebook reproducibility | No Phase 1 environment manifest or acceptable clean-run evidence | High historical finding | Existing shared environment verified; Weeks 01–04 now have clean-run evidence |
| Visual integrity | Six Phase 1 PNGs lacked provenance and quality was mixed | High historical finding | Bundle retired in Week 02; each completed unit now has a verified manifest |
| Content canonicality | Canonical candidates identified; legacy duplicates remain | Medium–high | Orientation and Weeks 01–05 complete; later reconciliation remains sequential |
| Syllabus completeness | Strong early foundations; most later modules/projects absent | High | Pending phased authoring |
| House style | Strong examples exist but application is inconsistent | Medium | Style contract now defined |

## Phase 2 structural validation

- Git safety tag `pre-curriculum-reorg-20260721` exists at the audited pre-reorganization state.
- Root navigation and only the approved `00`–`07` active module directories were created.
- Every active module directory contains at least one real file; no later syllabus directory was created.
- Canonical candidates were moved with Git history and affected relative links were repaired.
- All syntactically valid relative Markdown links resolve after migration.
- The ten unsafe legacy donor files at the repository root are unchanged against base commit `7b3269f`.
- Empty source/staging directories created by the migration were removed only after verifying they contained no files.
- Pre-existing empty `.agents/` and `docs/` directories were not changed.

Structural result: pass. Content and notebook statuses remain unchanged until their week-level QA.

## Orientation completion QA — AI History and Foundations

### Result

Pass. The canonical README, notes, 20-question interview guide, visual manifest, and four original SVGs satisfy the Orientation completion gates without adding a ceremonial notebook or teaching material beyond Week 07.

### Content and scope evidence

- Rebuilt the 694-line mini-survey into a single-H1, approximately 4,000-word Orientation with coherent numbering and reciprocal navigation.
- Replaced the teleological AI → ML → DL → Transformer ladder with interacting symbolic, statistical, neural, and hybrid traditions.
- Sourced selected milestones from Turing and Dartmouth through attention, Transformers, and broadly reusable pretrained models; qualified AI-winter, backpropagation, and AlexNet claims.
- Separated rules from learned parameters, training from inference, evaluation from fitting, and a model artifact from a deployed AI system.
- Added problem framing, learning signals, deployment-relevant splitting, leakage, metrics, baselines, lifecycle constraints, production failure modes, and contextual risk.
- Reduced RNN, attention, Transformer, and first-model material to roadmap depth. A strict scan found zero detailed references to multi-head/scaled-dot-product mechanics, sampling controls, scaling-law topics, RLHF/DPO, RAG, or agent frameworks.
- Explicitly recorded why no Orientation notebook is needed; hands-on work begins in Week 01 using the existing shared environment.

### Interview-guide evidence

- Replaced 25 Transformer-heavy questions with 20 non-duplicate foundation and AI/ML engineering questions.
- All 20 have short, technical, layman's, common-trap, and likely-follow-up layers; 14 add a meaningful implementation check.
- Retained seven selective desi recall hooks rather than mechanically forcing one into every answer.
- Question selection was cross-checked against documented ML-interview methodology, broad deep-learning interview coverage, and official engineering guidance on data, metrics, baselines, and monitoring.

### Visual and link evidence

- Added four original SVGs at their declared native dimensions: AI paradigm map (1280×760), dependency timeline (1440×900), training/inference lifecycle (1400×820), and Orientation–Week 07 roadmap (1440×720).
- All four parse as XML and contain one title, one detailed description, `role="img"`, valid `aria-labelledby` targets, no duplicate IDs, and no embedded scripts, remote images, or links.
- Rendered all four headlessly at native size and visually inspected them. Independent review triggered and verified fixes for era-column ambiguity, a skipped retraining step, over-absolute automated-retraining wording, an overclaiming embedding mnemonic, boundary-leaking visual descriptions, and label clipping.
- All local links in the four Orientation Markdown artifacts resolve; `git diff --check` passes apart from informational Windows line-ending notices.

Orientation result: complete. The required consistency audit across Orientation and Weeks 01–02 subsequently passed; see the dedicated cross-week section below.

## Week 01 completion QA — Tensors and PyTorch Foundations

### Result

Pass. The canonical notes, 18-question interview guide, visual manifest, localized licensed SVG, and rebuilt notebook satisfy the active Week 01 completion gates.

### Environment and execution evidence

- Used the existing shared environment `F:\CODES\AI_Complete\ai-env`; no repository-local virtual environment is required.
- Python 3.12.10; PyTorch 2.6.0+cu124; NumPy 2.4.4; Matplotlib 3.11.0; nbformat 5.10.4; nbclient 0.11.0.
- CUDA was available, but the notebook retained CPU-safe defaults and no network/download/install cells.
- The clean execution covered 29 original cells, including 14 sequentially numbered code cells, with zero error outputs; the cross-week audit later added one navigation-only Markdown cell, bringing the current total to 30 without changing executable state.
- Final verification reported `PASS` for rotation, expected `view` failure, reshape/broadcast shapes, causal attention preview, autograd-versus-numerical gradient agreement, loss improvement, and validation without graph recording.

### Meaningful retained outputs

- Regression loss decreased from `20.307957` to `0.023504`; held-out validation loss was `0.027493`.
- The trained linear model predicted `5.2653` for `x=2` against a target near `5.5`.
- The first clean-run attempt exposed an invalid experiment design: a nonlinear model trained only on one side of the domain did not safely extrapolate to the asserted point. The data split was corrected to a seeded across-domain split and the model was matched to the linear target; the assertion was not weakened.

### Content and visual checks

- Notes now cover shape, stride, dtype, device, layout, storage sharing, construction semantics, views, broadcasting, autograd/VJPs, module state, train/eval modes, and reproducibility qualifications.
- Interview guide contains 18 non-duplicate questions and 18 technical-plus-layman's answers.
- The external backpropagation SVG was localized unmodified under CC BY 4.0; its 275,350-byte size and SHA-1 `b4a2bddfcbc307d8140f621cc4a8fbadd073040e` match the source metadata.
- Notebook execution emitted only Windows/Jupyter event-loop and unencrypted-local-ZMQ warnings; these were environment warnings, not notebook failures.

## Week 02 completion QA — Neural Networks from Scratch

### Result

Pass. The canonical notes, 24-question interview guide, six original SVGs, visual manifest, and rebuilt notebook satisfy the Week 02 completion gates. The critical derivative, stale-parameter, XOR-capacity, bounded-loss, fused-loss, and uncontrolled-comparison defects from the audit are resolved.

### Environment and execution evidence

- Reused `F:\CODES\AI_Complete\ai-env`; no install, download, dataset, checkpoint, or repository-local environment was created.
- Python 3.12.10; NumPy 2.4.4; PyTorch 2.6.0+cu124 on intentional CPU; Matplotlib 3.11.0; IPython 9.14.1; ipykernel 7.3.0; nbconvert 7.17.1; nbformat 5.10.4.
- Clean execution completed in 16.6 seconds wall time and 5.49 seconds inside the kernel.
- Notebook has 24 unique cell IDs, 14 sequentially executed code cells, zero error outputs, zero saved warning streams, three useful plots, and 12/12 final checks marked `PASS`.
- Centered finite-difference maximum error: `3.657e-11`.
- NumPy/PyTorch logits and loss difference: `0`; largest gradient difference: `1.735e-18`.
- Full-batch versus accumulated-microbatch maximum gradient difference: `6.939e-18`; the double-backward and reset behaviors were also asserted.
- Both deterministic NumPy and PyTorch training reached 100% XOR accuracy.

### Prose, interview, and visual evidence

- Notes now include a worked rent calculation, affine-collapse derivation, explicit two-ReLU XOR proof, task/logit/target/loss contracts, complete shaped backpropagation, snapshot rule, stable NumPy implementation, optimization, initialization, generalization, tiny-batch debugging, and fair ablations.
- All 24 interview questions contain a short answer, technical build, and layman's answer; eight strong questions retain selective desi hooks.
- All six SVGs parse as XML, include accessibility metadata, use `1200×700` view boxes, and were rendered for layout inspection. One return-label overlap was found and corrected before completion.
- The canonical NumPy code block was executed separately in the shared environment without error.

### Legacy reconciliation

- The misspelled root note's useful motivation, numeric prediction example, implementation flow, interview practice, and resource links were retained or replaced in canonical Week 02 material.
- Unsupported proprietary-model claims, misleading absolutes, malformed markup, and redundant prose were intentionally not carried forward.
- Six untrusted/misleading generic PNGs were replaced by original semantic diagrams and removed with the superseded note after verifying no other learner file referenced them.
- The originals remain recoverable from Git tag `pre-curriculum-reorg-20260721`.
- Remaining root Transformer donors were verified unchanged against audited base `7b3269f`.

## First-three-unit consistency QA — Orientation and Weeks 01–02

### Result

Pass. Three independent read-only reviews covered prose/curriculum flow, math/notebook contracts, and assets/navigation. Every actionable high- or medium-priority inconsistency was either repaired or explicitly documented; intentional prerequisite recaps remain.

### Repairs and dispositions

- Added an explicit bridge between the pedagogical `X @ W_math + b` convention (`W_math: [D_in, D_out]`) and PyTorch's stored `nn.Linear.weight: [D_out, D_in]`, including the vector-versus-row bias broadcast convention.
- Standardized the taught optimizer-step order as clear old gradients → forward → loss → backward → optional clipping → optimizer step. The notes still explain that any clearing point before `backward()` is mathematically valid.
- Replaced the duplicated Week 02 `eval()` versus `no_grad()` question with a neural-network-specific state-leakage question covering dropout, batch normalization, restoring training mode, and deliberate Monte Carlo dropout.
- Reduced Week 01 and Week 02 interview guides to eight selective desi hooks each; technical and layman's answers remain for every question.
- Added reciprocal previous/home/module/notes/lab/interview/visual/next navigation across Week 01 and Week 02 learner artifacts, including navigation-only notebook cells.
- Corrected two Week 01 visual-manifest descriptions. Documented that the checksum-preserved external SVG lacks native ARIA metadata while its Markdown embedding supplies descriptive alt text.
- Removed internal reconciliation/QA prose from learner READMEs and normalized the exact PyTorch build label and portable shared-environment reference.

### Validation evidence

- All repository Markdown plus Week 01/02 notebook Markdown: zero broken local links.
- Week 01 notebook: 30 cells, 14 code cells, unique IDs, sequential saved execution counts, zero error outputs.
- Week 02 notebook: 25 cells, 14 code cells, unique IDs, sequential saved execution counts, zero error outputs.
- Licensed Week 01 SVG SHA-1 remains `b4a2bddfcbc307d8140f621cc4a8fbadd073040e`.
- `git diff --check` passed apart from informational Windows line-ending notices.

### Resume gate closed

The required control-file reread, donor re-audit, coverage decisions, and Week 03 README update were completed before canonical Week 03 content edits began.

## Week 03 completion QA — Text Representations to Attention-Ready Inputs

### Result

Pass. Week 03 now has canonical notes, a 20-question interview guide, a deterministic CPU lab, a licensed visual manifest, six original accessible SVGs, and two unmodified Creative Commons reference visuals. It ends at position-aware `[B,T,D]` plus validity metadata and does not implement attention mechanics.

### Content and scope evidence

- Notes cover Unicode bytes/code points/graphemes, normalization and offsets, one-hot/BoW/TF–IDF, tokenizer stages and checkpoint coupling, unit trade-offs, deterministic BPE, multilingual/code-mixed measurement, batching/truncation, embedding lookup and gradient flow, PPMI/SVD geometry, bias/projection caveats, static-versus-contextual representations, permutation equivariance, and learned/sinusoidal absolute positions.
- Five selective desi intuition boxes reinforce Unicode, bag-of-words order loss, multilingual token cost, ID-as-address, and context-dependent `kal`; they remain secondary to the mechanism.
- The interview guide has 20 nonduplicate questions. Every question includes short, technical, and layman's answer layers; six selective desi hooks, traps, likely follow-ups, and implementation checks are distributed where useful.
- The cutoff is explicit: no Q/K/V derivation, attention-score calculation, normalized value mixing, multi-head implementation, Transformer block, generation, or cache is taught here.
- Primary sources and official documentation are cited near claims and registered in `SOURCES.md`; optional CS224N, Illustrated Word2vec, and Lilian Weng material is labelled supplementary intuition.

### Notebook evidence

- Existing environment only: `F:\CODES\AI_Complete\ai-env`; no environment or package installation was created.
- Saved runtime: Python 3.12.10, PyTorch 2.6.0+cu124, NumPy 2.4.4, Matplotlib 3.11.0; selected device CPU; seed 7.
- 32 total cells, 17 code cells, 32 unique semantic IDs, and sequential saved execution counts `1..17`.
- 72 executable assertions, 19 saved outputs, three retained PNG plots, and zero saved errors.
- Clean saved run after final visual corrections: 12.543 seconds. Earlier two-run verification produced matching deterministic signature `139.80972842`; the final saved run retained the same signature and `FINAL CHECK: PASS`.
- Final handoff shapes are IDs `[3,13]`, validity metadata `[3,13]`, and model inputs `[3,13,8]`.
- Static scan found no installs, downloads, file writes, input widgets, or attention-mechanics implementation.

The outer shell emitted Windows ZMQ transport warnings while starting local kernels. They were not notebook outputs and did not affect execution or determinism.

### Visual and source evidence

- Six original SVGs parse as XML, use `1200×700`/`viewBox="0 0 1200 700"`, and include a title, detailed description, `role="img"`, and valid ARIA linkage.
- All six were rendered at native size and visually inspected. Reading-order, false sparse-to-dense sequencing, BPE count/tie-rule, positional-label overlap, and accessible-description issues found during review were corrected.
- `word-embedding-illustration.svg`: Fschwarzentruber, CC BY-SA 4.0, 20,233 bytes, SHA-1 `7d1280536ab089c6921424a1f6734af4e4179dd4`.
- `absolute-positional-encoding.png`: Nils Blümer, CC BY 4.0, 3,200×1,600, 2,980,204 bytes, SHA-1 `3140c1484847687ee6419474ad1f14fba4a9210c`.
- Notebook plots were inspected after the clean run. Missing Devanagari display glyphs were replaced only in plot labels with explicit transliterations; the underlying computation retains the real Devanagari text. Crowded projection annotations were separated.

### Independent review and corrections

- A cross-agent interview review found no blockers or duplicated questions, then tightened pipeline-stage wording, fair tokenizer comparison, upstream-gradient conditions, causal/local contextual scope, odd-width sinusoid handling, and a position-aligned ambiguity example.
- A separate asset/control review verified XML, dimensions, links, file hashes, Commons attribution, source-table structure, and static notebook boundaries. Its four actionable diagram/manifest wording findings were resolved.
- The primary agent reviewed every notes section and all 17 notebook code cells, corrected the external positional-image attribution, aligned the BPE figure and worked example, clarified the tokenizer lifecycle versus the four encoding stages, and visually inspected every original diagram and retained plot.

### Donor reconciliation

- `Transformers_Text_to_Attention.md` and `from_text_to_attention.ipynb` were retired only after their useful learning sequence and examples were incorporated or replaced in corrected canonical form.
- Excluded defects include three syntax errors, a saved out-of-order `NameError`, package installation and remote downloads, unsafe `50,000×768` float64 allocations, reversed sinusoidal-frequency narration, GloVe/Word2Vec conflation, unsupported proprietary-model claims, and categorical tokenizer/embedding/position statements.
- `Transformers_Self_Attention_Part2.md` remains unchanged at the root because its unique content belongs to Weeks 04–05.
- Every retired file remains recoverable through Git history and tag `pre-curriculum-reorg-20260721`.

## Week 04 completion QA — Self-Attention from Scratch

### Result

Pass. Week 04 now has canonical notes, a 22-question interview guide, a deterministic CPU lab, a visual manifest, seven original accessible SVGs, and two retained notebook plots. It starts from Week 03's position-aware `[B,T,D]` contract and ends after the multi-head output projection `W_O`.

### Content and scope evidence

- Notes derive Q/K/V, directed query-key compatibility, square-root scaling, stable softmax, value mixing, padding/causal/combined masks, all-masked rows, multi-head split/merge, `W_O`, parameter count, cross-attention shapes, explicit full-attention complexity, PyTorch contracts, and a systematic debug ladder.
- Replaced donor overclaims: attention is a learned mixer rather than guaranteed understanding/reference resolution; weights are normalized mixing coefficients rather than calibrated explanation probabilities; `QK^T` is not automatically a symmetric similarity metric; scaling controls variance/saturation rather than merely overflow or “vanishing gradients”; heads are neither preassigned nor guaranteed unique.
- Six selective desi hooks reinforce Q/K/V roles, score axes, mask timing, value mixing, pairwise growth, and inverse API mask conventions without replacing the technical explanation.
- The interview guide has 22 nonduplicate questions. All 22 include short, build, and layman's layers, and the guide ends with 14 rapid implementation checks.
- Primary papers and official PyTorch documentation are cited near claims and registered in `SOURCES.md`; 3Blue1Brown, Illustrated Transformer, and Annotated Transformer are marked optional intuition/implementation companions, and none of their images was copied.
- Scope scan of executable cells found no residual/norm/FFN, complete-block, generation, KV-cache, RoPE, GQA, or FlashAttention implementation. These remain explicitly owned by Weeks 05–06.

### Notebook evidence

- Existing environment only: `F:\CODES\AI_Complete\ai-env`; no environment, package installation, or download was created.
- Saved runtime: Python 3.12.10, PyTorch 2.6.0+cu124, NumPy 2.4.4, Matplotlib 3.11.0; selected device CPU; deterministic float64 checks.
- 26 total cells, 16 code cells, 26 unique semantic IDs, and sequential saved execution counts `1..16`.
- Two saved PNG plots, zero error outputs, no network/file-write/input side effects, and 16/16 final checks.
- Manual query-key dot product and manual weighted-value row match their vectorized forms.
- Raw-score variances `3.976, 16.342, 63.735, 250.864` track head widths `4,16,64,256`; scaled variances remain `0.994,1.021,0.996,0.980`.
- The mask cell proves both wrong orders: zeroing logits leaks blocked mass `0.0900`; masking after softmax leaves row sum `0.3348`. An ordinary all-`-inf` row returns NaNs while the explicit safe policy returns zeros.
- Functional SDPA output matches the reference implementation to `2.220e-16`. Exact-weight `nn.MultiheadAttention` matches reference outputs to `2.220e-16` and per-head weights to `1.110e-16`.
- Saved deterministic tensor signature is `29.0732881936`; final output is `WEEK 04 LAB: PASS` and records the Week 05 stopping point.

The outer shell emitted the same Windows ZMQ transport warnings seen in prior notebook execution. They are not notebook outputs and did not affect the saved run.

### Visual and link evidence

- Seven original SVGs use `1200×700` with `viewBox="0 0 1200 700"`, parse as XML, and include one title, one description, `role="img"`, valid ARIA linkage, and unique IDs.
- All seven were raster-rendered at native size and visually inspected. Oversized marker arrowheads, unintended default path fills, and one mask-example text overlap found in the first renders were corrected and re-rendered.
- The saved score-variance/softmax-sharpness plot and three-panel mask heatmap were extracted and visually inspected; labels, legends, axes, and blocked-cell behavior are readable.
- All repository Markdown and notebook Markdown were rescanned: zero broken relative links.

### Donor reconciliation

- Corrected useful Week 04 value from `Transformers_Self_Attention_Part2.md` is now canonical: motivation, learned Q/K/V roles, the core equation, value mixing, multi-head projections, concatenation, and `W_O`.
- Excluded or corrected its fabricated/non-normalized weights, universal-positive-weight claim, over-literal semantic stories, pure-numerical-stability claim, one-relationship-per-head claim, universal head-count advice, unsupported proprietary model specifications, and attention-as-guaranteed-resolution language.
- The donor remains at the repository root because its generation and KV-cache sections belong to Week 05 and have not yet been reconciled. No donor was deleted early.

### Completion checks

- Notes and interview guide: one H1 each; 22/22 Q&A structures present; six selective desi hooks.
- Notebook: 26 cells/16 code; unique IDs; counts `1..16`; two plots; zero errors; 16 final passes.
- Assets: seven accessible SVGs; XML, dimensions, native renders, and visual inspection pass.
- Repository: zero broken local links; source register and visual manifest complete; no external image reused.

## Week 05 completion QA — Transformers End to End

### Result

Pass. Week 05 now has a canonical 4,146-word notes file, a 24-question interview guide, a visual manifest, and eight original accessible SVGs. It assembles the vanilla Transformer from the Week 04 attention output through residual/norm/FFN blocks, logits, decoding, and correct layer-wise KV-cache reasoning, then stops before Week 06 modernization and Week 07 training.

### Content and scope evidence

- Notes cover the complete `[B,T,D]` residual contract; LayerNorm equations/axes; original post-norm versus pre-norm; position-wise `D→Dff→D` FFNs; dropout mode; final norm/LM head/logits; optional weight tying; vanilla parameter estimates; encoder-only, decoder-only, and encoder–decoder information flow; self/cross-attention shapes; causal, key-padding, and loss masks; teacher forcing versus generation; per-layer cache validity/layout/memory; prefill/decode metrics; decoding controls; systems accounting; and a full-system debug ladder.
- Week 03–04 mechanics are summarized as a 90-second prerequisite contract rather than rederived. Fine-tuning, LoRA/QLoRA, quantization, optimized serving, RMSNorm, RoPE, MQA/GQA, SwiGLU, and the training loop are absent or explicitly handoff-only.
- The cache explanation derives invariance from earlier causal layer states, not unchanged token identity. Formula is `2·L·B·T·Hkv·Dh·bytes`; worked values produce exactly `805,306,368` bytes or `768 MiB`.
- Vanilla parameter examples were independently recalculated: attention `2,359,296`, FFN `4,718,592`, 12 blocks `84,934,656`, and tied embedding/model rough total `123,334,656` under the stated assumptions.
- The interview guide contains 24 nonduplicate system-integration questions. All 24 include short, build, layman's, and trap/follow-up layers; eight selective desi hooks reinforce residual, FFN, family, masks, cache, parity, and accounting concepts.
- Primary/official sources for the Transformer, LayerNorm/pre-LN, BERT, GPT-style generative pretraining, T5, weight tying, PyTorch contracts, Hugging Face cache/generation behavior, and TensorRT-LLM latency metrics were reached and registered in `SOURCES.md`.

### Visual, link, and structure evidence

- Eight original SVGs use `1200×700`, a matching view box, `<title>`, `<desc>`, `role="img"`, and ARIA linkage; all parse as XML.
- All eight were rendered at native size with installed headless Chrome and visually inspected. Text clipping, one label collision, and one loop-path collision found in initial renders were corrected and re-rendered.
- Learner-facing Markdown counts: README 311 words, notes 4,146, interview guide 3,580, visual manifest 535; every file has exactly one H1.
- All 24 answer-schema counts match; all Week 05 local Markdown/image links resolve; `git diff --check` reports no content whitespace error.
- No separate notebook was created: Weeks 04, 06, and 07 already own the hands-on progression, and the deliberate decision is recorded in the README and coverage matrix.

### Donor reconciliation

- `Transformers_Self_Attention_Part2.md` supplied the remaining intuition around autoregressive generation, prefix recomputation, K/V reuse, TTFT/TPOT, cache growth, and revision prompts.
- Canonical Week 05 retains that value while correcting word/token conflation, the “same token therefore same K/V” rationale, double-counted cache dimensions, unsupported proprietary model dimensions/context limits, absolute latency claims, and the claim that cache makes decode constant-time.
- The donor was retired only after this reconciliation and remains recoverable from Git history and safety tag `pre-curriculum-reorg-20260721`.

### Completion checks

- Notes/guide/manifest/README: one H1 each; 24/24 complete answer structures; eight selective desi hooks.
- Assets: eight accessible original SVGs; XML, dimensions, native renders, and visual inspection pass.
- Arithmetic: parameter and cache examples independently match.
- Sources: primary/official claim authorities reached; optional visual explainers are linked but not copied.
- Scope: Week 06 terms are handoff-only; zero Week 07 training-loop implementation.
- Repository: zero broken Week 05 local links; donor retired after reconciliation; no environment/package created.

## Critical and high-priority notebook findings

### `from_text_to_attention.ipynb` — critical

- Cell 5 has invalid nested quoting.
- Cells 7 and 10 have unexpected indentation.
- The only retained executed error is `NameError: word_vectors not defined`, indicating out-of-order or incomplete state.
- Despite its title, the notebook stops at tokenization, GloVe/PCA, and sinusoidal positions rather than implementing attention.
- It runs an unpinned package installation and downloads a Gensim embedding artifact from the network.
- It labels GloVe vectors as Word2Vec.
- It allocates two 50,000 × 768 float64 arrays—about 293 MiB each before downstream copies—and does not robustly align the table with the tokenizer vocabulary.
- Its explanation of sinusoidal frequency direction is reversed.
- It has no fixed seed and includes slide-process wording.

Disposition: **resolved in the Week 03 rebuild.** The useful text-to-position sequence was incorporated in corrected form, the replacement notebook passed repeated clean execution, and the broken donor was retired. Attention mechanics remain in Week 04.

### `02-neural-networks-from-scratch/neural-networks-from-scratch-lab.ipynb` — critical/high

- The displayed MSE derivative omits the factor of two for the stated loss definition.
- Output weights are updated before they are used to calculate the hidden-layer gradient, producing a stale/incorrect backprop sequence.
- It incorrectly claims that two sigmoid hidden units lack capacity for XOR.
- It suggests sigmoid-plus-MSE loss can explode even though the stated per-example setup is bounded.
- A “modern converges faster” comparison changes several variables at once and therefore does not isolate the claimed cause.
- A BCE-with-logits training path would be a clearer and more numerically stable binary-classification baseline.
- Global weights and execution-order assumptions make partial reruns unsafe.

Disposition: **resolved in the Week 02 rebuild.** Equations, update order, capacity claims, fused-loss path, experimental controls, state management, gradient checks, framework parity, and clean execution now pass.

### Other notebook findings

| Notebook | Strengths | Required work |
|---|---|---|
| Tensor/PyTorch foundations | Strong static fundamentals; no network dependency | Add reshape/view, dtype/device, detach/inference, assertions, cell IDs, meaningful outputs, and clean-run evidence. |
| Self-attention from scratch | Rebuilt canonical notes/Q&A/lab with full attention-sublayer boundary | Complete: batching, masks, failure cases, exact framework parity, corrected claims, outputs, cell IDs, and visual QA pass; residual/norm handoff lands in completed Week 05. |
| Modern Transformer upgrades | Strongest component lab; static syntax clean | Add MHA/MQA/GQA comparison, real KV cache, MLA/DSA after clarification, optimized SDPA, pre/post norm, device-safe code, memory-aware repeat behavior, and execution proof. |
| Small modern LLM training | Useful end-to-end educational model | Add fast/standard/long opt-in profiles; pin/checksum data; avoid uncontrolled cwd writes; preserve train/eval RNG/mode; make generation device-safe; validate input/top-k; use sensible weight decay groups, schedule/warmup, resume, optional AMP, and KV cache. |

Historical notebook-format observation: five of six Phase 1 notebooks lacked cell IDs and saved runs. Weeks 01–04 now have completion-grade IDs, outputs, and clean-execution evidence; Weeks 06–07 still require their own passes. Week 05 is complete without a new notebook by deliberate adjacent-lab ownership.

## Prose accuracy and canonicality findings

### AI fundamentals

- The notes are broad and useful, but section ordering jumps from Part 4 to Section 6, then Section 5, then Section 6.
- Some history claims need better qualification and primary sourcing.
- The repeated What/Why/How/Where template is mechanically applied.
- Notes and interview guide need reciprocal links and the newer house style.

Disposition: **resolved in the Orientation rebuild.** Ordering, history, taxonomy, scope, navigation, sources, interview coverage, and visual semantics now pass the unit gate; detailed later mechanics were removed.

### Neural networks

- The canonical pair is strong but visually sparse and weakly cross-linked.
- The misspelled legacy file substantially duplicates it and contains unsupported or overconfident claims, including proprietary-model details, categorical activation/loss advice, gradient statements, and simplistic deployment guidance.
- The legacy file ends with source-process language that should never reach canonical learner notes.

### Transformers

- Week 05's former char/byte precision, duplicate attention depth, cache formula/rationale, batch-versus-sequence analogy, source, remote-visual, and later-topic leakage issues are resolved in the canonical rebuild.
- The older root Transformer donors were retired only after Weeks 03–05 incorporated corrected unique value; fabricated softmax values, future leakage, unsupported proprietary specifications, and unreliable absolutes were excluded.
- The modern-upgrades pair remains a separate Week 06 deep dive rather than being flattened into the vanilla end-to-end narrative.

### Training material

- The small-model notes and Q&A are strong style references.
- The training notebook repeats several components already present in the modern-upgrades notebook; retain standalone pedagogy where useful but avoid contradictory implementations.

## Link and reference findings

### Local links

- All syntactically valid relative links found by the audit resolve to current files.
- `nueral-networks-from-scratch.md` contains a malformed image construct near line 266: it begins an image alt text but never supplies a valid closing target.
- `image-4.png` is not validly referenced anywhere and is probably the intended target of that malformed construct.
- Directory moves will invalidate some currently valid paths unless links are updated and rechecked in the same change.

Week 02 resolution: the malformed legacy note and its six-image bundle were retired after canonical reconciliation; all current syntactically valid local links resolve.

### External URLs

- 76 substantive URLs were extracted, excluding one intentional `example.com` demo URL.
- 55 returned HTTP 200 in the basic check.
- One DataInterview URL returned 429 and should be retried politely or replaced with a primary source.
- Twenty arXiv links could not be verified because of local TLS certificate validation. They are not considered dead based on this result.
- No confirmed broken externally hosted source was established by the Phase 1 check.

## Asset QA

All six local PNGs are unique and readable as image files, but none has a documented creator, source URL, license, or reliable provenance record in the repository.

| File | Teaching value | Problem | Priority |
|---|---|---|---:|
| `image-2.png` | Neuron concept | Integral-like activation notation and omitted bias can teach the wrong equation | Critical replacement |
| `image-4.png` | Linear layers collapse without nonlinearity | Blurry orphaned slide crop with cursor | High replacement |
| `image-1.png` | Training flow | Busy and potentially misleading gradient route | High replacement |
| `image-5.png` | Biased neuron | Cluttered/generative artifacts and unknown provenance | High replacement |
| `image-6.png` | Backpropagation | Oversimplified and unknown provenance | Medium replacement |
| `image.png` | Network/neuron overview | Generic, overlaps other visuals, unknown provenance | Medium replacement |

Week 02 resolution: all six legacy PNGs were replaced by original, accessible, semantically named SVGs, visually checked, and removed from the working tree after the safety tag was verified.

There are conceptual duplicate groups for neuron diagrams and training/backprop diagrams. Canonical modules should use fewer, purpose-built originals with semantic filenames.

The repository contains 26 Mermaid blocks across five notes, but the canonical neural-network notes have no integrated visuals. Existing remote visuals must have their source and license reverified; two need stronger creator attribution.

## Syllabus-gap finding

The repository is front-loaded. It has strong material through neural networks and Transformer foundations, partial modern-attention/training material, and only fragments for several other topics. The following are substantively absent as complete modules:

- Hugging Face end to end;
- LLM observability and tracing;
- vector databases and RAG;
- context engineering, summarization, and data collection;
- agent frameworks and agent memory;
- MCP;
- hands-on computer-use and multimodal agents;
- a fine-tuning practicum and RL fine-tuning implementation;
- agent evaluations and testing;
- voice, image, and video labs;
- all four projects.

RNN/LSTM and CNN content is also too brief for the optional modules shown in the syllabus.

## Unresolved decisions

| Decision | Why it matters | Current treatment |
|---|---|---|
| Are numbered items modules or calendar weeks? | Affects pacing and navigation labels | Use “module” and keep orientation separate until confirmed. |
| What does DSA mean here? | Several AI meanings exist; content could diverge materially | Do not author it until confirmed; likely DeepSeek Sparse Attention is only a hypothesis. |
| How deep should optional RNN/CNN modules go? | Determines whether full labs/interview guides are warranted | Reserve full module slots; wait for approval on depth. |
| What belongs in Advanced Topics? | The label is open-ended | Map existing systems fragments but do not invent a final syllabus. |
| What is the Devin project success criterion? | Product-parity framing would be unsafe and unrealistic | Propose a scoped educational coding agent with explicit sandbox and evals. |

## QA gates for the next checkpoint

Phase 2 must not begin until the user approves the proposed structure. Module 01 must not be called complete until:

- canonical files are selected without losing unique legacy content;
- critical neural notebook defects are corrected;
- tensor and neural notebooks run cleanly from fresh kernels in a documented environment;
- equations and numerical examples are independently checked;
- local images are replaced or properly licensed and all links resolve;
- notes, notebook, and interview guide cross-link correctly;
- the desi intuition remains accurate, selective, and secondary to the technical mechanism;
- control files record the exact changes and evidence.

## Phase 1 conclusion

Audit and design are complete. Structural migration, content rewriting, notebook repair, image removal, and syllabus expansion remain intentionally pending approval.
