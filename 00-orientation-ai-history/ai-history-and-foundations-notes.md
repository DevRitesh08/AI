# AI History and Foundations: Branches, Milestones, and the Engineering Roadmap

[Module guide](README.md) · [Interview Q&A](ai-history-and-foundations-interview-qna.md) · [Curriculum home](../README.md) · [Next: Week 01](../01-tensors-and-pytorch/README.md)

## Scope

Artificial intelligence did not advance through one clean sequence in which rules became machine learning, machine learning became deep learning, and deep learning became Transformers. Several research traditions developed in parallel, borrowed from one another, lost funding at different times, and survived under less fashionable names.

This orientation builds a map of that history and the engineering vocabulary needed for Weeks 01–07. It explains what is being built, what can be learned, how evidence is evaluated, and why a model is only one part of a working AI system.

It intentionally does **not** derive neural-network training, recurrent networks, attention, Transformer blocks, or any later-system topic. Those mechanisms either appear in later active weeks or remain outside this approved build.

### Learning objectives

By the end, you should be able to:

- distinguish AI, machine learning, deep learning, generative AI, and foundation models without treating them as synonyms;
- describe symbolic, statistical, neural, and hybrid approaches as overlapping traditions;
- give a cautious timeline from early AI research to foundation models;
- separate rules from learned parameters, training from inference, and a model from a deployed system;
- explain learning signals, generalization, leakage, metrics, and baselines;
- identify the data, objective, evaluation, and operational choices surrounding a model;
- state what each module from Week 01 through Week 07 will add.

### Prerequisites

No programming or calculus is required. Familiarity with basic software systems, datasets, and probability language is enough.

---

## 1. What counts as AI?

There is no universal test for whether a system is “intelligent.” Engineering work instead asks what it does, how its behavior is produced, and where it was evaluated. A practical definition is:

> **Artificial intelligence is the field of building machine-based systems that produce predictions, content, recommendations, decisions, or actions for explicit or implicit objectives.**

This practical wording adapts the [OECD's updated AI-system definition](https://www.oecd.org/en/publications/explanatory-memorandum-on-the-updated-oecd-definition-of-an-ai-system_623da898-en.html). The system-oriented risk lens is consistent with [NIST's AI Risk Management Framework](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10); neither is a settled philosophical definition of intelligence.

### A qualified taxonomy

- **AI** is the broad field, including search, planning, rules, optimization, learning, perception, and language.
- **ML** fits behavior from data or interaction instead of specifying every case.
- **DL** is ML using multilayer neural networks to learn internal representations.
- **Generative AI** describes systems that produce content; it is a capability label, not a separate mathematical branch.
- **Foundation model** describes a broadly trained model reusable across tasks.
- **LLM** means a large neural language model. Many use Transformers, but the term does not require one architecture or objective.
- **AI system** means the operational whole around models: processing, rules, interfaces, permissions, evaluation, monitoring, and people.

The labels overlap. One system can use an LLM, search, deterministic validation, and human approval.

The following map answers: **which ideas are nested, and which are complementary?**

![Map of AI showing symbolic search and planning, statistical machine learning, neural deep learning, generative and foundation-model descriptors, and hybrid systems as overlapping rather than one replacement ladder](assets/ai-paradigm-map.svg)

*Figure: ML sits inside the broader AI field, deep learning sits inside ML, while symbolic and hybrid methods remain active. Generative and foundation-model labels describe capability and reuse rather than a complete historical hierarchy.*

### Intelligence, learning, and knowledge

- **Intelligence** can be framed as producing actions or outputs that help achieve goals across relevant situations.
- **Learning** is change through experience. Mitchell's operational framing uses task \(T\), performance measure \(P\), and experience \(E\): measured task performance improves with experience ([text](https://www.cs.cmu.edu/~tom/files/MachineLearningTomMitchell.pdf)).
- **Knowledge** is information or skill that guides inference or action, whether explicit in rules or distributed across learned parameters.

A fixed search program may act intelligently without learning. A learner may improve narrowly without broad intelligence. Memorization is learned behavior, but training fit does not demonstrate generalization. “Narrow AI” describes bounded competence; AGI refers to broader competence and transfer, without one accepted test.

---

## 2. Four traditions that developed together

AI history is easier to understand as interacting traditions than as generations that replaced one another.

### Symbolic reasoning, search, and planning

Symbolic systems represent states, facts, goals, and rules explicitly. Search explores actions, planning connects a state to a goal, and rule engines apply conditions. They express exact constraints and can expose intermediate steps, but knowledge must be encoded and maintained. Large rule bases interact, while ambiguity and continuous variation resist complete enumeration.

### Statistical and probabilistic learning

Statistical ML estimates patterns or uncertainty from observations. Linear and probabilistic models, support-vector machines, nearest-neighbor methods, and tree ensembles are examples. They can be efficient, measurable baselines, especially for structured data. Results still depend on features, sampling, labels, and distribution; correlation can encode shortcuts, and averages can hide slice failures.

### Neural and representation learning

Neural networks fit many connected parameters and learn intermediate features useful for an objective. They jointly learn representations and predictions and scale well for many high-dimensional inputs. Training can require substantial data and compute; behavior is distributed across parameters and reflects the data and objective, so evaluation and controls remain necessary.

### Hybrid systems

Real products combine traditions: a learned model estimates, rules enforce policy, search plans, and people approve high-impact outcomes.

> **Desi intuition — UPI fraud screening:** hard rules can reject an impossible transaction, a learned model can score unusual behavior, and an operational policy can route uncertain cases for review. The model is not the whole fraud system, and replacing every rule with one score would remove useful guarantees.

The engineering question is not “Which tradition won?” but which combination meets task, evidence, cost, latency, safety, and audit requirements.

---

## 3. A non-teleological timeline

A milestone is not proof that all earlier approaches became obsolete. Dates mark published work or visible shifts; research, funding, and adoption differed across countries and subfields.

| Period | Milestone | Why it matters | Necessary caution |
|---|---|---|---|
| 1950 | Alan Turing reframed “Can machines think?” through the imitation game in [*Computing Machinery and Intelligence*](https://academic.oup.com/mind/article/LIX/236/433/986238). | Shifted attention toward observable machine behavior and objections that could be examined. | The imitation game is not a complete definition of intelligence. |
| 1955–1956 | The [Dartmouth proposal](https://www-formal.stanford.edu/jmc/history/dartmouth/dartmouth.html) used the term “artificial intelligence” for a 1956 research project. | Named and organized an ambitious research agenda covering language, abstraction, learning, and problem solving. | It named a field; it did not create every underlying idea or solve the agenda. |
| 1958–1959 | Rosenblatt published the [perceptron](https://doi.org/10.1037/h0042519), while Arthur Samuel reported a [checkers program that improved through experience](https://doi.org/10.1147/rd.33.0210). | Established early trainable neural and machine-learning examples alongside symbolic research. | A perceptron is a limited linear classifier, not a modern deep network. |
| 1966–1970s | The [ALPAC report](https://www.nationalacademies.org/publications/20813) criticized the practical progress and economics of machine translation; the 1973 Lighthill review criticized areas of UK AI research ([UK Parliament history](https://publications.parliament.uk/pa/ld201719/ldselect/ldai/100/10005.htm)). | Expectations, evaluation, and funding became inseparable from technical progress. | These events affected regions and subfields differently; research did not stop everywhere. |
| 1970s–1980s | Knowledge-based expert systems encoded specialist rules. MYCIN, for example, produced antimicrobial recommendations that specialists evaluated in controlled cases ([1979 evaluation](https://doi.org/10.1016/0010-468X%2879%2990022-9)). | Showed that concentrated domain knowledge could produce impressive narrow performance. | A controlled evaluation was not deployment evidence; maintenance, workflow, responsibility, and coverage still mattered. |
| Mid-1970s and late 1980s–early 1990s | Periods later called “AI winters” saw reduced enthusiasm or funding after expectations exceeded results; the [Stanford AI100 history](https://ai100.stanford.edu/2016-report/appendix-i-short-history-ai) provides one retrospective account. | Made evaluation discipline and realistic claims central historical lessons. | There were multiple contractions, not one universal global shutdown with exact boundaries. |
| 1986 | Rumelhart, Hinton, and Williams demonstrated learning internal representations with [backpropagation](https://www.nature.com/articles/323533a0). | Helped popularize effective multilayer neural-network training. | Backpropagation has earlier mathematical and computational roots; 1986 should not be presented as its sole invention. |
| 1990s–2000s | Statistical learning expanded, while gradient-trained convolutional networks achieved practical document recognition; see [LeCun et al. (1998)](https://leon.bottou.org/papers/lecun-98h). | Data-driven methods became useful in speech, language, vision, ranking, and structured prediction. | Symbolic systems and neural research continued; “AI” branding sometimes receded while the techniques advanced. |
| 2009–2012 | [ImageNet](https://doi.org/10.1109/CVPR.2009.5206848) provided a large labeled visual benchmark; [AlexNet](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) achieved a major 2012 result with a GPU-trained convolutional network. | Large data, accelerator compute, model design, optimization, and benchmarks became mutually reinforcing. | AlexNet was a catalyst, not the birth of neural networks or deep learning. |
| 2013–2014 | Dense word representations such as [word2vec](https://arxiv.org/abs/1301.3781) and neural sequence models with learned [attention](https://arxiv.org/abs/1409.0473) improved representation and context handling. | Helped move NLP from sparse identifiers toward learned, reusable features and context-dependent processing. | These methods coexisted with statistical and rule-based NLP. |
| 2017–2019 | The [Transformer](https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html) removed recurrence from its sequence architecture; systems such as [BERT](https://aclanthology.org/N19-1423/) showed the value of broadly pretrained contextual representations. | Parallelizable training and reusable pretrained models reshaped language engineering. | Attention existed earlier, and Transformers did not make recurrent or classical methods universally irrelevant. |
| 2020s | Scale, self-supervised pretraining, and adaptation made broadly reusable models central to many products. The 2021 [foundation-model report](https://crfm.stanford.edu/report.html) named and analyzed this reuse pattern and its inherited risks. | One base model could support many downstream tasks, increasing both leverage and shared failure exposure. | A foundation model remains one component of an AI system; scale does not guarantee truth, safety, or task fitness. |

The timeline visual answers: **what depended on what, without implying inevitable replacement?**

![Parallel-lane AI history timeline showing symbolic, statistical, and neural traditions, cross-links between them, and modern foundation-model systems without a single progress arrow](assets/ai-history-dependency-timeline.svg)

*Figure: developments in data, hardware, optimization, representations, benchmarks, and software reinforced one another. The lanes continue into the present instead of terminating when a newer milestone appears.*

### What the “AI winters” actually teach

Funding and attention contracted when ambitious claims met technical, evaluation, or economic limits, but causes differed across subfields and regions. The durable lesson: demonstrations are not deployments, benchmarks have boundaries, and progress rarely has one cause.

---

## 4. Rules, learned parameters, and hybrid decisions

The difference is where behavior comes from and how it changes.

| Property | Rule-based system | Learned model | Hybrid system |
|---|---|---|---|
| Main behavior source | Human-authored logic and constraints | Parameters estimated from data or interaction | Learned estimates plus explicit logic and process |
| Change mechanism | Edit rules or knowledge base | Retrain or otherwise update parameters | Change model, rules, thresholds, or workflow |
| Evidence needed | Logical coverage and rule tests | Representative data and held-out evaluation | Component tests plus end-to-end evaluation |
| Typical strength | Exact constraints and traceable policy | Pattern recognition under variation | Balances statistical flexibility and guarantees |
| Typical failure | Missing cases or rule interactions | Shift, shortcuts, miscalibration, biased data | Interface mismatch or conflicting components |
| Audit question | Which rule fired and why? | On what data and slices was this measured? | Which component made the final decision? |

Rule systems can derive unlisted conclusions when their facts and inference rules apply; that is not learning. Learned systems generalize only as supported by data, objective, inductive bias, and deployment conditions. Interpretability is a spectrum: a huge rule base can be opaque, while a simple learned model can be inspectable.

---

## 5. Training, inference, and evaluation are different operations

### Three operations

- **Training** chooses parameters using a representation, model family, learning signal, update procedure, and budget.
- **Inference** applies fixed parameters to new inputs. Serving must also meet latency, memory, throughput, and cost constraints.
- **Evaluation** measures behavior on representative cases without directly updating from them.

Repeatedly choosing designs from validation or test results still consumes information from those sets. Once a benchmark drives development, a fresh final evaluation may be needed.

The lifecycle visual answers: **where do data and feedback flow during training, evaluation, and serving?**

![Model lifecycle separating training data and parameter updates from held-out evaluation and production inference, with monitoring feeding future development rather than silently changing the live model](assets/model-lifecycle-training-inference.svg)

*Figure: training writes parameters; inference reads them. Evaluation measures behavior. Production monitoring may motivate a later governed training cycle, but it does not automatically make every live prediction a training update.*

### A model is not a system

A model is a parameterized computational component. A deployed system also includes some combination of input validation, processing, rules, thresholds, fallbacks, interfaces, permissions, logging, privacy controls, human review, and monitoring.

Model quality is necessary but insufficient. A strong model can be embedded in a poor workflow, and a modest model can be useful inside a carefully bounded system.

---

## 6. Learning signals

Different tasks expose different forms of evidence.

| Paradigm | Learning signal | Example objective | Main evaluation question |
|---|---|---|---|
| Supervised learning | Human- or process-provided input–target pairs | Predict a class or numeric value | Does it generalize to representative unseen examples? |
| Unsupervised learning | Structure in inputs without a designated target label | Find clusters or compact representations | Is the discovered structure stable and useful? |
| Self-supervised learning | Targets constructed from the observed data | Predict hidden or future parts of an input | Do learned representations transfer to useful tasks? |
| Reinforcement learning | Rewards associated with actions and trajectories | Improve expected cumulative reward | Does the policy succeed safely under interaction? |

These categories are not perfectly disjoint. Self-supervised learning is often treated as a form of unsupervised representation learning because it avoids manual target labels, even though its constructed task looks supervised. Reinforcement rewards may be immediate or delayed.

The learning signal defines what is directly optimized—not everything users care about. A next-item objective does not directly guarantee factuality; a click objective does not directly guarantee satisfaction; an average accuracy objective does not directly guarantee equal behavior across groups.

---

## 7. Generalization, splits, leakage, metrics, and baselines

### Generalization

Generalization is useful performance on relevant cases that did not participate in parameter fitting. It depends on how closely evaluation conditions represent intended use.

A common data-role separation is:

- **training set:** fits parameters;
- **validation set:** selects hyperparameters, thresholds, checkpoints, or design choices;
- **test set:** estimates final performance after choices are fixed.

These are roles, not a requirement for one random split. Time-dependent systems may need chronological splits; repeated entities need group-based splits; duplicates must stay within one partition. Online systems may use rolling evaluation or controlled experiments.

### Leakage

Leakage occurs when information unavailable at prediction time influences development or evaluation. Common routes are full-dataset preprocessing, future-derived features, correlated records or duplicates across splits, answer-bearing metadata, and repeated test-set tuning.

> **Desi intuition — exam-paper leakage:** high marks are not evidence of learning if the final paper or answer key entered the practice material. The same principle applies when future or test information reaches model development.

### Metrics

A metric must reflect the decision cost.

- **Classification:** accuracy assumes its errors are comparably important; precision and recall expose false-positive and false-negative trade-offs.
- **Probability and regression:** calibration checks whether predicted probabilities match observed frequencies; MAE and RMSE weight large numeric errors differently.
- **Ranking and generation:** measure what users inspect and whether outputs are correct, supported, and safe—not only surface similarity.

Always inspect slices and error examples. One average can hide rare but severe failures, language variation, regional differences, or changing conditions.

### Baselines

A baseline prevents complexity from being mistaken for progress. Use the relevant majority/random behavior, business rule, simple learned model, previous system, or operational reference.

The baseline, candidate, data split, metric, and resource budget must be compared fairly. A larger model evaluated on easier data is not evidence that architecture alone caused improvement.

---

## 8. Why learned representations changed perception and language

Raw inputs are poor task descriptions. An image is an array of pixel values, not an explicit list of objects. Text is a sequence of symbols, not a ready-made representation of meaning, intent, or context.

Earlier systems often relied heavily on human-designed features and lexicons. Representation learning lets a model discover intermediate features useful for an objective:

\[
\text{raw input} \rightarrow \text{learned representation} \rightarrow \text{task output}.
\]

This is the bridge—not the full mechanism—to later modules.

### Vision at survey depth

Convolutional networks incorporated spatial structure and learned hierarchical visual features. Their success did not come from an isolated algorithmic invention. Larger labeled datasets, accelerator compute, training methods, software, and shared benchmarks made scaling and comparison practical. ImageNet and AlexNet are useful milestones because they show this convergence.

### Language at survey depth

Language adds ambiguity, order, long-range context, and changing usage. The word “bank” changes meaning with its neighbors. A fixed lookup representation cannot fully express that difference.

The broad progression was:

1. rules, lexicons, and count-based language models;
2. dense word representations learned from context;
3. neural sequence models that carried contextual state;
4. learned attention that selected relevant context;
5. Transformer-based contextual pretraining at much larger scale.

These are overlapping tools, not a law of replacement. Detailed tokenization, positions, attention scores, masks, heads, and Transformer blocks begin in Weeks 03–05.

> **Desi intuition — Hindi–English code-switching:** “Kal meeting prep kar lena” mixes languages while preserving one intent. A useful system needs coverage of the symbols and enough context to represent how they work together. Treating each token as a context-free dictionary card loses important information.

---

## 9. The AI engineering lifecycle

An AI engineer connects learning algorithms to evidence and operations:

1. **Frame the decision:** define users, outputs, environment, error costs, and unacceptable outcomes.
2. **Establish a baseline:** measure the simplest credible rule or model with the same protocol.
3. **Build the data contract:** record provenance, consent, labels, units, time boundaries, missingness, coverage, and allowed uses.
4. **Choose representation, model, and objective:** each choice exposes information or rewards particular behavior.
5. **Train reproducibly:** record code, configuration, seeds, data version, dependencies, hardware, runtime, and artifacts.
6. **Evaluate beyond one aggregate:** inspect held-out slices, stress cases, uncertainty, latency, memory, cost, and actual errors.
7. **Integrate the system:** add validation, permissions, policies, fallbacks, review, and user communication.
8. **Monitor and govern change:** track drift, performance, incidents, feedback, and cost; treat retraining as a controlled event.

This lifecycle also explains why a benchmark-leading model may be the wrong engineering choice. A smaller or simpler system can win when it meets the requirement with lower latency, clearer behavior, less sensitive data, or easier operations.

---

## 10. Reliability and risk

AI output is an estimate conditioned on a model, data, objective, and input. It is not automatically verified truth or a justified action.

Useful failure categories include:

| Failure source | Example | Engineering response |
|---|---|---|
| Problem specification | Objective rewards the wrong proxy | Reframe success criteria and test consequences |
| Data | Missing groups, noisy labels, duplicates | Audit provenance, coverage, and label process |
| Distribution shift | Production differs from development data | Monitor slices and time; define fallback conditions |
| Model behavior | Poor calibration or unsupported output | Calibrate, constrain use, require evidence or abstention |
| System integration | Wrong preprocessing or threshold | Test interfaces and end-to-end paths |
| Human factors | Users over-trust uncertain output | Communicate limits and preserve meaningful review |
| Security and privacy | Sensitive data exposure or adversarial inputs | Minimize access, test abuse cases, apply controls |
| Operations | Latency, cost, or outages break workflow | Budget resources and design graceful degradation |

Risk is contextual. A movie recommendation and a medical treatment suggestion can have similar model accuracy but radically different consequences. Evaluation must match use, affected people, and reversibility.

NIST's [AI RMF](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10) emphasizes managing risk across design, development, deployment, and use. The key Orientation lesson is simpler: reliability belongs to the lifecycle and the complete system, not only to a model score.

---

## 11. Roadmap through Week 07

The final visual answers: **how does this historical map become an implementation sequence?**

![Orientation roadmap from Week 01 tensors and PyTorch through neural networks, text representations, self-attention, Transformers, modern upgrades, and training a first small model](assets/orientation-week07-roadmap.svg)

*Figure: each week supplies a dependency for the next. The arrows indicate learning prerequisites, not claims that one technique historically erased another.*

| Module | Central question | What you should leave with | Boundary |
|---|---|---|---|
| **Week 01 — Tensors and PyTorch** | How are data, parameters, and gradients represented in code? | Shapes, dtype, device, broadcasting, storage, autograd, and module state | Tensor mechanics, not full neural training |
| **Week 02 — Neural Networks from Scratch** | How do nonlinear models learn from a loss? | Dense layers, activations, logits, backpropagation, optimization, initialization, and debugging | Feed-forward foundations |
| **Week 03 — Text Representations to Attention** | How does raw text become model-ready vectors with order while exposing why context is still missing? | Token representation, embeddings, position information, and the motivation for attention | Inputs and bridge, not a full Transformer |
| **Week 04 — Self-Attention from Scratch** | How can each position combine relevant information from other positions? | A shape-aware implementation and tested attention behavior | Attention mechanism and immediate block context |
| **Week 05 — Transformers End to End** | How do attention, feed-forward layers, residual paths, normalization, and heads form a complete architecture? | Encoder/decoder distinctions and end-to-end tensor flow | Canonical Transformer architecture |
| **Week 06 — Modern Transformer Upgrades** | Which components changed for efficiency, stability, and serving? | Qualified comparisons of modern positional, normalization, activation, attention-head, and cache designs | Component upgrades, not product infrastructure |
| **Week 07 — Training the First Model** | How do data, architecture, objective, optimizer, evaluation, and generation become one reproducible experiment? | A small clean-run training pipeline with explicit budgets and checks | First model training; later systems remain out of scope |

The roadmap is cumulative: tensor contracts support neural training; text representations feed attention; attention becomes a Transformer; component upgrades lead to a complete measured experiment.

---

## Quick recall

1. AI is broader than ML; ML is broader than deep learning.
2. Symbolic, statistical, and neural traditions developed in parallel and combine in hybrid systems.
3. Dartmouth named an agenda; it did not invent every idea behind AI.
4. AI winters were uneven contractions, not total research stoppages.
5. AlexNet was a catalyst from converging data, compute, architecture, training, and benchmarking.
6. Attention preceded the Transformer.
7. Training writes parameters, inference reads them, and evaluation measures behavior.
8. Training fit is not proof of generalization; leakage can fake it.
9. A baseline shows whether added complexity bought useful improvement.
10. A model is one component; reliability belongs to the complete lifecycle and system.

## Primary and authoritative sources

- [Alan Turing — Computing Machinery and Intelligence (1950)](https://academic.oup.com/mind/article/LIX/236/433/986238)
- [McCarthy, Minsky, Rochester, and Shannon — Dartmouth proposal (1955)](https://www-formal.stanford.edu/jmc/history/dartmouth/dartmouth.html)
- [Frank Rosenblatt — The Perceptron (1958)](https://doi.org/10.1037/h0042519)
- [Arthur Samuel — Machine Learning Using the Game of Checkers (1959)](https://doi.org/10.1147/rd.33.0210)
- [ALPAC — Language and Machines (1966)](https://www.nationalacademies.org/publications/20813)
- [Stanford AI100 — A Short History of AI](https://ai100.stanford.edu/2016-report/appendix-i-short-history-ai)
- [MYCIN controlled evaluation (1979)](https://doi.org/10.1016/0010-468X%2879%2990022-9)
- [Rumelhart, Hinton, and Williams — Learning representations by back-propagating errors (1986)](https://www.nature.com/articles/323533a0)
- [LeCun et al. — Gradient-Based Learning Applied to Document Recognition (1998)](https://leon.bottou.org/papers/lecun-98h)
- [Deng et al. — ImageNet (2009)](https://doi.org/10.1109/CVPR.2009.5206848)
- [Krizhevsky, Sutskever, and Hinton — AlexNet (2012)](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)
- [Mikolov et al. — Efficient Estimation of Word Representations (2013)](https://arxiv.org/abs/1301.3781)
- [Bahdanau, Cho, and Bengio — Neural Machine Translation with Attention (2014)](https://arxiv.org/abs/1409.0473)
- [Vaswani et al. — Attention Is All You Need (2017)](https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
- [Devlin et al. — BERT (2019)](https://aclanthology.org/N19-1423/)
- [Stanford CRFM — On the Opportunities and Risks of Foundation Models (2021)](https://crfm.stanford.edu/report.html)
- [OECD — Explanatory Memorandum on the Updated Definition of an AI System (2024)](https://www.oecd.org/en/publications/explanatory-memorandum-on-the-updated-oecd-definition-of-an-ai-system_623da898-en.html)
- [NIST — AI Risk Management Framework 1.0](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10)

---

Use the [Interview Q&A](ai-history-and-foundations-interview-qna.md) for retrieval practice, return to the [module guide](README.md), or continue to [Week 01 — Tensors and PyTorch](../01-tensors-and-pytorch/README.md).
