[← Curriculum home](../README.md) · [Orientation index](README.md) · [Companion notes](ai-history-and-foundations-notes.md) · [Next: Tensors and PyTorch →](../01-tensors-and-pytorch/README.md)

# AI History and Foundations — Interview Guide

This guide covers the foundation-level questions an AI engineer should be able to answer before discussing tensor mechanics, backpropagation, attention internals, decoding, or later production systems. The question selection favors why, when, and failure-mode reasoning over memorized definitions, following the methodology in [Chip Huyen's Machine Learning Interviews](https://huyenchip.com/ml-interviews-book/contents/0-about-the-questions.html) and the broad core-curriculum approach of [Deep Learning Interviews](https://arxiv.org/abs/2201.00650).

A strong spoken answer usually follows this order:

1. Give the short answer.
2. State the technical distinction.
3. Ground it in one concrete example.
4. Name one limitation or common trap.
5. Invite the natural follow-up.

---

## 1. How do AI, machine learning, deep learning, generative AI, LLMs, and foundation models relate?

### Short answer

AI is the broad goal, machine learning is one way to achieve it, and deep learning is a family within machine learning. Generative AI describes systems that create content; an LLM is a large neural model of language, commonly used generatively; a foundation model is broadly pretrained for adaptation to many downstream tasks.

### Technical answer

Artificial intelligence includes systems that perform tasks associated with perception, prediction, reasoning, planning, or language. Machine learning builds such behavior by fitting patterns from data rather than specifying every case manually. Deep learning uses multilayer neural networks that learn useful representations as well as the final mapping.

The other labels are not one clean nested hierarchy. Generative AI describes a capability or task family. LLM describes a model family trained over language tokens. Foundation model describes a broad pretraining-and-reuse role; many modern LLMs are foundation models, while foundation models can also operate over vision or audio.

### Layman's answer

AI is the whole toolbox. ML is the set of tools that learn from examples, deep learning is a powerful learned tool family, and an LLM is the language specialist. “Generative” says what it produces; “foundation” says it can support many later applications.

### Desi recall hook

Think of a thali carefully: AI is the full meal, ML is one section, and deep learning is a dish inside that section. GenAI, LLM, and foundation model are labels about capability, modality, and reuse—not three more perfectly nested katoris.

### Common trap

Drawing one strict chain such as AI → ML → DL → GenAI → LLM → foundation model. The first three are broadly nested; the last three overlap along different dimensions.

### Likely follow-up

Is every LLM a foundation model? No. A narrow language model trained for one task need not be a foundation model, while a broadly pretrained LLM that supports many downstream tasks usually is.

### Implementation check

Given a fraud rules engine, an XGBoost fraud classifier, an OCR network, and a broadly pretrained chat model, classify each by technique and capability instead of forcing every item into one label.

---

## 2. What changed from symbolic AI to statistical machine learning to neural AI?

### Short answer

Symbolic AI writes knowledge and rules explicitly, statistical ML estimates patterns from data, and neural AI learns both representations and mappings through optimization.

### Technical answer

Symbolic systems operate over human-designed rules, logic, search procedures, and knowledge representations. They can be precise and auditable, but knowledge acquisition and exception handling become difficult in messy environments. Statistical ML replaces many explicit rules with parameters estimated from examples. Neural networks extend this by learning hierarchical representations from raw or lightly processed inputs.

These approaches are complementary. A production system may use a neural model for perception or language, statistical monitoring for uncertainty and drift, and symbolic rules for permissions, compliance, or business constraints.

### Layman's answer

A symbolic system follows a written rulebook. A statistical system learns tendencies from records. A neural system also learns which features of the records are useful.

### Desi recall hook

Income-tax eligibility rules are explicit; a UPI fraud score is learned statistically; reading a photographed handwritten invoice needs learned visual representations. One product can use all three.

### Common trap

Saying neural systems made rules or classical statistics obsolete. Explicit constraints remain valuable when a decision must be deterministic, inspectable, or legally bounded.

### Likely follow-up

Why were symbolic systems brittle? Their rules handled known cases well but often failed when the real world introduced ambiguous inputs, missing knowledge, or combinations the designers had not enumerated.

---

## 3. Why has AI gone through booms and “AI winters,” and what should engineers learn from them?

### Short answer

AI cycles occurred when expectations and funding rose faster than dependable capability, then fell after systems missed ambitious promises. The engineering lesson is to separate a compelling demo from repeatable, measured production value.

### Technical answer

Different periods had different causes, so there is no single AI-winter explanation. The [Stanford AI100 history](https://ai100.stanford.edu/2016-report/appendix-i-short-history-ai) and a [UK Parliament historical review](https://publications.parliament.uk/pa/ld201719/ldselect/ldai/100/10005.htm) show why the contractions should be interpreted by region and subfield. Early systems faced limited compute, small datasets, brittle representations, combinatorial search, and expensive knowledge engineering. Later revivals followed concrete improvements in algorithms, hardware, data, benchmarks, and software ecosystems.

Milestones matter because they demonstrate a changed feasibility frontier, not because one paper invented every ingredient. For example, [AlexNet](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) showed the effectiveness of a large GPU-trained convolutional network on ImageNet using a package of already developing ideas.

### Layman's answer

Excitement rises when a prototype looks magical. It falls when the same system cannot work reliably, affordably, and repeatedly in the real world.

### Common trap

Telling history as an inevitable march from bad old methods to perfect modern ones. Progress is uneven, earlier ideas return, and modern systems still inherit old problems such as brittle evaluation and exaggerated claims.

### Likely follow-up

What protects a team from hype cycles? Clear baselines, representative evaluation, failure analysis, cost and latency budgets, staged rollout, monitoring, and claims proportional to evidence.

---

## 4. When should you use rules, classical ML, deep learning, or a foundation model?

### Short answer

Use the simplest approach that meets quality, latency, cost, control, and maintenance requirements.

### Technical answer

Use rules when logic is stable, exceptions are limited, and exact control is valuable. Classical ML is often strong for structured data, modest dataset sizes, fast inference, and interpretable feature effects. Deep learning is especially useful for high-dimensional unstructured inputs such as images, audio, and language when enough data or transfer learning is available. A foundation model is attractive when broad pretrained capability and rapid reuse outweigh its cost, potential output variability, operational complexity, and governance burden.

The choice is an engineering decision, not a prestige ladder. A hybrid system can route easy cases through rules or a small model and reserve an expensive model for ambiguous cases.

### Layman's answer

Do not hire a crane to move a chair. Match the tool to the problem and to what the business can operate safely.

### Common trap

Choosing the largest model before defining the metric, data, latency target, failure cost, or fallback.

### Likely follow-up

When would a heuristic beat ML? When data is scarce, behavior is stable, correctness is easily specified, or the incremental prediction gain cannot justify a learned system.

### Implementation check

For a proposed model, write down one rule baseline, one learned baseline, maximum latency, cost per request, failure fallback, and the evidence required to justify extra complexity.

---

## 5. How do you turn a product goal into a machine-learning problem?

### Short answer

Start from the decision and its consequences, then define the prediction target, data, evaluation, and operational constraints.

### Technical answer

Specify the user or business decision, unit of prediction, available input at decision time, output, prediction horizon, target or label, and action taken from the prediction. Separate the training objective, offline evaluation metric, and product metric because they are rarely identical. Record error costs, affected slices, latency, throughput, privacy, explainability, and human-review requirements.

Check that the proposed label is a valid proxy for the real goal and that the action will not create a harmful feedback loop. If labels arrive late or the prediction cannot change a decision, the initial framing may be unsuitable.

### Layman's answer

“Build an AI model” is not a problem statement. “Flag a suspicious payment before completion while minimizing wrongful blocks” is one.

### Desi recall hook

For UPI fraud, define whose transaction is scored, what data exists before authorization, how fast the answer must arrive, and whether a missed fraud or a blocked genuine payment costs more.

### Common trap

Optimizing a convenient proxy and assuming it represents user value. Clicks, watch time, or historical approval decisions may encode incentives and bias that the team did not intend to reproduce.

### Likely follow-up

What is the difference between an objective and a metric? The objective is directly optimized during training; evaluation and product metrics measure other qualities the system must preserve.

### Implementation check

Turn “improve customer support” into a one-page specification containing task, label, baseline, offline metric, product metric, guardrails, latency, fallback, and monitoring plan.

---

## 6. What does it mean for a model to learn and generalize?

### Short answer

Learning improves performance from experience; generalization means that improvement transfers to unseen, deployment-relevant cases.

### Technical answer

Training adjusts parameters to reduce an empirical objective on sampled data. The goal is not the lowest possible training error but low expected error on the population the deployed system will encounter. A flexible model can memorize examples or exploit accidental shortcuts, so held-out evaluation and representative data are essential.

“Unseen” alone is insufficient: a random test set from the same flawed collection process may still fail to represent production. Generalization must be defined relative to the intended users, time period, geography, devices, and operating conditions.

### Layman's answer

A learner who remembers the answer sheet has fit the practice set. A learner who solves a new paper has generalized.

### Common trap

Equating low training loss, or even one high test score, with real-world generalization.

### Likely follow-up

Can a model generalize outside its training distribution? Sometimes, but performance under distribution shift is an empirical question and should not be assumed.

### Implementation check

Before training, describe what “new” means for the use case: new rows, new customers, future dates, new cities, new devices, or a genuinely new domain.

---

## 7. How do supervised, unsupervised, self-supervised, and reinforcement learning differ?

### Short answer

They differ mainly in where the learning signal comes from: external labels, structure in data, targets created from the data itself, or rewards from interaction.

### Technical answer

Supervised learning fits input-output examples such as image-label pairs. Unsupervised learning seeks structure without task labels, including clusters, density, latent factors, or lower-dimensional representations. Self-supervised learning constructs a prediction target from the raw data, such as a masked or next element, and then trains with an ordinary supervised-style loss. Reinforcement learning learns a policy from rewards and state-action consequences, often involving delayed credit assignment and exploration.

Self-supervised learning is often grouped under unsupervised representation learning, but naming the constructed target makes the mechanism clearer.

### Layman's answer

A teacher can provide answer keys, you can organize material by patterns, you can hide part of a page and predict it, or you can learn a game from points.

### Common trap

Defining unsupervised learning as only clustering, or calling every method that uses human feedback RL.

### Likely follow-up

Why is next-token prediction self-supervised? The next token is already present in the raw sequence, so the data supplies its own target without a separate human label.

---

## 8. How do classification, regression, ranking, and generation differ?

### Short answer

Classification predicts categories, regression predicts continuous values, ranking orders candidates, and generation produces a structured output such as text, image, or audio.

### Technical answer

The task definition determines the output space, loss, metric, and serving behavior. A classifier might estimate class probabilities, a regressor a conditional numeric estimate, and a ranker relative relevance. A generative model produces a sequence or high-dimensional sample, often conditionally on an input.

“Generative” and “discriminative” describe modeling approaches, not merely UI behavior. Discriminative models focus on the target or decision boundary given an input; generative models represent how observations or outputs are distributed. A modern conditional generator can also answer a classification prompt, but that does not erase the task distinction.

### Layman's answer

For a food-delivery complaint: predict its category, estimate resolution time, rank helpful articles, or draft a response.

### Common trap

Using accuracy for regression, treating a probability as a generated explanation, or assuming one multipurpose model implies one universal evaluation metric.

### Likely follow-up

Can regression become classification? Yes, by binning a continuous target, but information is lost and boundary choices become part of the product definition.

### Implementation check

For a proposed feature, name the output type, training loss, offline metric, and what one prediction means to the user.

---

## 9. Why do we need train, validation, and test sets, and what is data leakage?

### Short answer

Train fits the model, validation guides choices, and test estimates final performance. Leakage lets training or selection use information that would not truly be available.

### Technical answer

The training set estimates parameters. The validation set supports architecture, hyperparameter, feature, and threshold choices. The test set should remain untouched until the final evaluation; repeated decisions based on it gradually turn it into another validation set.

A split must imitate deployment. Random row splits are unsafe when the same user, patient, document, product, or near-duplicate can appear on both sides, or when the task predicts the future. Leakage also occurs when preprocessing uses all data, features contain post-outcome information, or oversampling happens before splitting. Google’s [dataset-splitting guidance](https://developers.google.com/machine-learning/crash-course/overfitting/dividing-datasets) and Chip Huyen’s [training-data questions](https://huyenchip.com/ml-interviews-book/contents/7.2-sampling-and-creating-training-data.html) emphasize these failure modes.

### Layman's answer

A test is useful only if the student has not already seen its answers or nearly identical questions.

### Desi recall hook

If the same UPI transaction—or the same customer's duplicated pattern—appears in train and test, the model is getting an answer-key preview.

### Common trap

Memorizing “80/10/10” as a law. The split ratio matters less than independence, sample size, temporal logic, and resemblance to deployment.

### Likely follow-up

When should you use a time split? When predictions will be made on future data and features, behavior, or prevalence can change over time.

### Implementation check

Audit whether imputation, scaling, feature selection, target encoding, deduplication, and oversampling are fitted only on training data and then applied to held-out data.

---

## 10. What are underfitting, overfitting, and the bias–variance trade-off?

### Short answer

Underfitting means the model cannot capture enough signal; overfitting means it captures training-specific noise or shortcuts that do not transfer.

### Technical answer

A high-bias or underfit model usually performs poorly on both training and validation data. A high-variance or overfit model can perform strongly on training data while leaving a large validation gap. Bias and variance are useful diagnostic concepts, not a guarantee that every modern model follows a simple one-dimensional curve.

For underfitting, consider better features, more suitable capacity, longer or improved optimization, or less excessive regularization. For overfitting, consider more representative data, stronger regularization, augmentation, early stopping, simpler capacity, or removing leakage and shortcuts. If all held-out scores are good but production is poor, investigate distribution and system mismatch rather than reflexively calling it overfitting. Google shows the characteristic divergence in [training and validation curves](https://developers.google.com/machine-learning/crash-course/overfitting/overfitting).

### Layman's answer

Underfitting is not learning enough even for practice. Overfitting is learning the practice sheet so literally that a reworded question breaks you.

### Common trap

Saying “add more data” fixes every overfit model. Bad, duplicated, shifted, or mislabeled data can make the problem worse.

### Likely follow-up

What would the loss curves look like? Underfitting keeps both training and validation loss high; overfitting shows training loss improving while validation loss stops improving or worsens.

### Implementation check

Given train and validation curves, first classify the pattern, then propose one data intervention, one model intervention, and one check for leakage.

---

## 11. Why can accuracy be misleading, and how do precision, recall, and thresholds relate?

### Short answer

A metric must reflect class prevalence and the cost of each mistake. Accuracy can look excellent while a rare but important class is never detected.

### Technical answer

Precision is the fraction of predicted positives that are truly positive: $TP/(TP+FP)$. Recall is the fraction of actual positives found: $TP/(TP+FN)$. Changing a score threshold generally trades false positives against false negatives, so the threshold is a product and risk choice, not a universal constant.

Accuracy can be reasonable for balanced data with similar error costs, but it is weak under severe imbalance. F1 summarizes precision and recall while ignoring true negatives and assuming a particular balance; PR curves, slice metrics, cost-weighted metrics, and calibration may be more informative depending on the decision. Google’s [classification metric guide](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall) ties metric choice to error cost and class balance.

### Layman's answer

A model that says “not fraud” for every payment can be 99.9% accurate when fraud is rare—and still be useless.

### Common trap

Claiming recall is always more important, or choosing F1 automatically. The right metric depends on the use case, base rate, review capacity, and asymmetric costs.

### Likely follow-up

What is calibration? Among predictions assigned probability 0.8, roughly 80% should be positive over an appropriate population. Ranking quality and calibrated probability are different properties.

### Implementation check

Out of 10,000 payments, suppose 100 are fraudulent. The model flags 200 and 80 flags are real fraud. Precision is 40%; recall is 80%. Ask whether operations can review 200 alerts and whether missing 20 frauds is acceptable.

---

## 12. Why should an AI project start with a simple baseline?

### Short answer

A baseline tells you whether the data and pipeline work and whether extra model complexity buys meaningful value.

### Technical answer

Useful baselines include the majority or random predictor, a business heuristic, the existing production system, and a simple linear or tree model. They establish expected metric ranges, expose leakage, and provide latency, cost, and maintenance comparisons. A sophisticated model without a baseline can produce an impressive number that has no decision context.

Google’s [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) recommends designing metrics early, keeping the first model simple, and getting the end-to-end infrastructure right.

### Layman's answer

Before tuning a racing engine, confirm that the speedometer and brakes work.

### Common trap

Treating the baseline as disposable. It is also a fallback, regression detector, and honest measure of incremental value.

### Likely follow-up

What if a simple rule is almost as good as the model? Prefer the rule unless the remaining gain justifies model cost, risk, and operational complexity.

### Implementation check

Record baseline quality, latency, per-request cost, memory, failure rate, and maintenance burden beside every candidate model result.

---

## 13. Why did modern deep learning become successful, and when might classical ML still win?

### Short answer

Modern deep learning combined data, compute, improved architectures and optimization, regularization, and strong tooling to learn representations end to end. Classical ML can still be the better engineering choice.

### Technical answer

Large labeled or self-supervised datasets, GPUs and specialized accelerators, nonlinear activations, better initialization and optimization, architectural advances, regularization, transfer learning, and open software ecosystems reinforced one another. Deep models became especially effective where manually designing features for images, speech, or language was limiting.

Classical linear models, trees, and boosting remain competitive on many structured-data tasks, particularly with smaller datasets, tight latency or memory, strong interpretability requirements, or rapidly changing features. “Deep” describes capacity and representation learning, not automatic superiority.

### Layman's answer

Deep learning became practical because the recipe, ingredients, kitchen, and appliances improved together.

### Common trap

Attributing the entire shift to “more data” or to one famous paper. Progress came from an interacting system of research and engineering advances.

### Likely follow-up

Why does end-to-end learning help? It can optimize intermediate representations for the final objective instead of relying entirely on hand-designed features, though it still depends on data quality and objective design.

---

## 14. What is representation learning, and how do one-hot, static, and contextual embeddings differ?

### Short answer

Representation learning turns raw inputs into features useful for a task. One-hot vectors encode identity, static embeddings encode one learned vector per item, and contextual embeddings depend on surrounding input.

### Technical answer

A one-hot token vector is sparse and gives unrelated tokens equal geometric distance. Static embeddings learn dense vectors in which training-relevant similarities can emerge, as demonstrated by early scalable methods such as [Word2Vec](https://arxiv.org/abs/1301.3781), but every occurrence of a token receives the same vector. Contextual representations are computed from the entire local sequence, allowing the same token to take different states in different sentences.

An embedding is not pure human meaning; it is geometry useful for its training objective and data. It can preserve corpus bias, miss rare usages, and behave poorly across languages or domains.

### Layman's answer

One-hot is a roll number, a static embedding is one permanent profile, and a contextual embedding updates the profile after reading the sentence.

### Desi recall hook

Hindi “kal” can refer to yesterday or tomorrow depending on tense and context. A fixed identity cannot resolve what the surrounding sentence reveals.

### Common trap

Saying nearby vectors are always synonyms or that vector arithmetic proves genuine reasoning.

### Likely follow-up

Why are learned representations useful? Similar or reusable patterns can share statistical strength, reducing the need to hand-code every feature.

### Implementation check

Compare nearest neighbors for common, rare, and Hinglish terms, then inspect whether similarity reflects the intended task rather than popularity or dataset bias.

---

## 15. What problem did each step from n-grams to RNNs to attention and Transformers address?

### Short answer

N-grams used short fixed context, RNNs carried a learned sequential state, attention created direct content-dependent connections, and Transformers made attention the main sequence-processing mechanism.

### Technical answer

N-gram language models are simple and useful with limited data, but larger context creates sparse counts and rapid growth in combinations. RNNs reuse a recurrent state across arbitrary-length sequences, yet their sequential computation limits training parallelism and makes long-range learning difficult. Gated recurrence mitigates some optimization problems but does not remove the sequential bottleneck.

Attention allows a position to combine information directly from relevant positions. The [Transformer](https://arxiv.org/abs/1706.03762) removed recurrence from its core architecture, improving training parallelism and long-range interaction. This was a dominant shift for many language workloads, not proof that recurrence is useless; standard full attention also has sequence-length compute and memory costs. Detailed attention equations, heads, positional mechanisms, and decoding belong in later modules.

### Layman's answer

An n-gram reads a small window, an RNN passes a running note down the line, and attention lets each person consult the relevant notes directly.

### Common trap

Saying Transformers “remember everything,” have unlimited context, or universally replaced every recurrent and convolutional model.

### Likely follow-up

Why did training become more parallel? During training, token representations can be computed together rather than waiting for a recurrent state to move through every prior position.

---

## 16. What does next-token pretraining teach an LLM, and what does it not guarantee?

### Short answer

Predicting the next token at scale teaches reusable language patterns and representations, but it does not directly optimize truth, intent, or safe action.

### Technical answer

Autoregressive pretraining maximizes the likelihood of each token conditioned on previous tokens, usually through cross-entropy over large corpora. To improve this objective, the model learns statistical regularities involving syntax, semantics, style, entities, and recurring reasoning patterns. Those capabilities arise from learning to model text distributions, not from an explicit fact database or truth-verification objective.

A fluent continuation can therefore be unsupported, outdated, or inconsistent. Model token probabilities describe continuation likelihood under the learned distribution; they should not automatically be read as calibrated confidence that a claim is true.

### Layman's answer

A giant autocomplete can learn the patterns of a library without becoming the library’s fact-checker.

### Common trap

Saying an LLM merely memorizes, or the opposite—that next-token prediction guarantees understanding and factual knowledge. Both erase important evidence and limitations.

### Likely follow-up

Why can a simple objective yield broad capability? Many useful linguistic and world regularities help predict text, so pressure on the objective rewards internal representations reusable across tasks.

---

## 17. How do training, evaluation, inference, and a deployed AI system differ?

### Short answer

Training updates model parameters, evaluation measures behavior without fitting on the evaluated examples, inference applies fixed parameters to new inputs, and a deployed system wraps the model in real controls and infrastructure.

### Technical answer

**Training** uses data, an objective, and an update rule to choose parameters. **Evaluation** estimates behavior on held-out, deployment-relevant cases; repeatedly selecting designs from the same evaluation set leaks information into development. **Inference** runs the chosen model on new inputs without an ordinary training update.

A **deployed AI system** also includes preprocessing, rules, thresholds, permissions, interfaces, fallbacks, logs, monitoring, and sometimes human review. Request- or session-local state can change during inference while the model's learned parameters remain fixed.

### Layman's answer

Training is practice that changes the learner; evaluation is a separate test; inference is answering a new question; the deployed system is the whole classroom and process around the learner.

### Common trap

Calling every production failure a model failure. A preprocessing bug, stale feature, wrong threshold, missing permission check, or unusable reviewer interface can break the system even when the model artifact is unchanged.

### Likely follow-up

Can a model learn during inference? Standard inference keeps parameters fixed. Some systems maintain request- or session-local state, while online-learning systems deliberately perform separate, governed parameter updates.

### Implementation check

For one prediction path, list the training artifact, evaluation gate, inference inputs, preprocessing, threshold or decoding rule, permissions, fallback, monitoring signal, and human owner.

---

## 18. What is a foundation model, and when might a task-specific model be preferable?

### Short answer

A foundation model is broadly trained and adaptable across tasks; a task-specific model is optimized for a narrower input distribution and objective.

### Technical answer

The [foundation-model framing](https://arxiv.org/abs/2108.07258) emphasizes broad training at scale followed by reuse across many downstream applications. The broad model offers reuse and rapid prototyping while also concentrating inherited defects, cost, and governance risk. This Orientation stops at that distinction rather than teaching later adaptation workflows.

A task-specific model may provide lower latency, lower cost, simpler testing, stronger control, or better privacy for a stable narrow task. The decision should compare end-to-end system outcomes rather than benchmark prestige.

### Layman's answer

A foundation model is a multipurpose toolkit; a task-specific model is a tool built for one repeated job.

### Common trap

Assuming a foundation model automatically knows private, current, domain-specific facts or is the cheapest solution after serving and review costs.

### Likely follow-up

What does “adaptable” mean? The same pretrained parameters can support multiple downstream behaviors after supplying instructions, context, examples, or task-specific updates.

### Implementation check

For a narrow invoice classifier, compare a foundation-model route and a compact specialist on quality, latency, cost, privacy, observability, and fallback—not accuracy alone.

---

## 19. Why might a model perform well offline but fail in production?

### Short answer

The evaluation may not match reality, or the deployed data and pipeline may differ from training.

### Technical answer

Possible causes include leakage, unrepresentative test data, temporal or population shift, changed class prevalence, training-serving skew, schema or preprocessing bugs, stale features, threshold mismatch, latency failures, slice-specific weakness, and feedback loops. A model metric is only one component of a production ML system.

Debug in layers: verify requests and labels, compare online and offline feature computation, inspect distributions and slice metrics, reproduce predictions with versioned artifacts, check threshold and business logic, and obtain delayed real-world labels. Use shadow or staged evaluation before full rollout and monitor both system and outcome metrics. Google’s [production overview](https://developers.google.com/machine-learning/crash-course/production-ml-systems) and [monitoring guidance](https://developers.google.com/machine-learning/crash-course/production-ml-systems/monitoring) emphasize data, pipeline, skew, and live-quality checks.

### Layman's answer

A student can ace a mock test and still struggle when the real paper, room, timing, or marking scheme changes.

### Desi recall hook

Net practice on a dry pitch does not guarantee the same shots on a wet match-day pitch; first check the pitch, equipment, and scoreboard before blaming technique.

### Common trap

Immediately retraining a larger model. A broken feature pipeline, wrong threshold, or shifted input can make every model fail.

### Likely follow-up

What is training-serving skew? The feature values or transformations used online differ from those used during training, so the model receives a different problem at inference time.

### Implementation check

For one bad production prediction, reconstruct the exact raw input, feature values, model version, threshold, downstream rule, latency path, and eventual label.

---

## 20. How should an AI engineer reason about hallucination, reliability, safety, and human oversight?

### Short answer

Treat model output as an uncertain component inside a controlled system. Match safeguards and human oversight to the consequence of failure.

### Technical answer

Hallucination is fluent but unsupported or incorrect output. It can arise because generative likelihood is not a truth objective, context is insufficient or conflicting, training information is incomplete, or the system requests behavior outside reliable capability. Mitigations include better task framing, explicit evidence requirements, constrained output schemas, verification, abstention, representative evaluation, monitoring, and human review.

Reliability is broader than factuality: include robustness, availability, privacy, security, bias and slice performance, misuse, transparency, and recoverability. The [NIST AI Risk Management Framework](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10) organizes continuous work around governing, mapping, measuring, and managing risk. Human review is not a magic checkbox; reviewers need enough information, time, authority, and an escalation path to catch errors.

### Layman's answer

A confident answer is a proposal, not proof. The higher the harm of a mistake, the stronger the checks before action.

### Desi recall hook

WhatsApp-forward confidence is not evidence. Verify the source before forwarding; verify even more before money, medicine, employment, or legal action.

### Common trap

Reducing safety to a refusal filter, treating a disclaimer as mitigation, or assuming a human “in the loop” can reliably review unlimited output.

### Likely follow-up

When should the system abstain? When evidence is insufficient, inputs are out of scope, model confidence is not decision-worthy, policy requires review, or the expected harm of guessing exceeds the benefit.

### Implementation check

For a high-impact workflow, define prohibited autonomous actions, confidence or evidence requirements, reviewer interface, escalation owner, audit log, rollback path, and post-deployment incident metric.

---

## Fast interview recall

| Area | Recall line |
|---|---|
| Taxonomy | AI is the umbrella; GenAI, LLM, and foundation model describe different axes. |
| History | Progress follows capability plus infrastructure and evidence—not hype alone. |
| Selection | Use the simplest system that satisfies the real constraints. |
| Framing | Start with the decision, not the model. |
| Learning | Training fit is not deployment generalization. |
| Data | Split like deployment and remove every answer-key leak. |
| Evaluation | Choose metrics and thresholds from error costs and base rates. |
| Baseline | Complexity must beat a trustworthy simple reference. |
| Representation | Learned geometry is useful, contextual, and data-dependent—not pure meaning. |
| NLP path | Each architecture addressed a bottleneck and introduced new trade-offs. |
| LLM training | Next-token prediction builds capability but does not optimize truth. |
| Operations | Training changes parameters; inference uses them; the deployed system adds controls. |
| Production | Check data and pipeline before blaming model capacity. |
| Safety | Control the whole system and scale oversight with harm. |

## Research and primary references

### Interview-question methodology

- [Chip Huyen — About the questions](https://huyenchip.com/ml-interviews-book/contents/0-about-the-questions.html)
- [Chip Huyen — Machine-learning workflow basics](https://huyenchip.com/ml-interviews-book/contents/7.1-basics.html)
- [Chip Huyen — Sampling and creating training data](https://huyenchip.com/ml-interviews-book/contents/7.2-sampling-and-creating-training-data.html)
- [Chip Huyen — Objectives, metrics, and evaluation](https://huyenchip.com/ml-interviews-book/contents/7.3-objective-functions%2C-metrics%2C-and-evaluation.html)
- [Kashani and Ivry — Deep Learning Interviews](https://arxiv.org/abs/2201.00650)

### Engineering and risk guidance

- [Google — Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml)
- [Google — Datasets, generalization, and overfitting](https://developers.google.com/machine-learning/crash-course/overfitting/overfitting)
- [Google — Classification metrics](https://developers.google.com/machine-learning/crash-course/classification/accuracy-precision-recall)
- [Google — Production ML systems](https://developers.google.com/machine-learning/crash-course/production-ml-systems)
- [NIST — AI Risk Management Framework 1.0](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-ai-rmf-10)

### Historical and technical anchors

- [Alan Turing — Computing Machinery and Intelligence](https://academic.oup.com/mind/article/LIX/236/433/986238)
- [McCarthy, Minsky, Rochester, and Shannon — Dartmouth proposal](https://www-formal.stanford.edu/jmc/history/dartmouth/dartmouth.html)
- [Stanford AI100 — A Short History of AI](https://ai100.stanford.edu/2016-report/appendix-i-short-history-ai)
- [Rumelhart, Hinton, and Williams — Learning representations by back-propagating errors](https://www.nature.com/articles/323533a0)
- [Krizhevsky, Sutskever, and Hinton — ImageNet Classification with Deep Convolutional Neural Networks](https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)
- [Mikolov et al. — Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- [Vaswani et al. — Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Bommasani et al. — On the Opportunities and Risks of Foundation Models](https://arxiv.org/abs/2108.07258)

---

[← Curriculum home](../README.md) · [Orientation index](README.md) · [Companion notes](ai-history-and-foundations-notes.md) · [Next: Tensors and PyTorch →](../01-tensors-and-pytorch/README.md)
