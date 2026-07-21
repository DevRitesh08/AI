# Tensor and PyTorch Foundations — AI Engineering Interview Guide

Use this guide for spoken practice. Answer each question in 30–60 seconds, then use the deeper bullets only if the interviewer follows up.

Question selection uses the [Machine Learning Interviews Book](https://huyenchip.com/ml-interviews-book/), whose author says most selected questions appeared in real ML interviews, and the open [Deep Learning Interviews](https://arxiv.org/abs/2201.00650) collection. Technical answers are verified against current PyTorch documentation rather than inherited from interview-blog answers.

Companion material: [module guide](README.md) · [notes](tensors-and-pytorch-notes.md) · [notebook](tensors-and-pytorch-lab.ipynb)

## Answer framework: **Define → Mechanism → Tradeoff → Check**

1. Define the concept precisely.
2. Explain the mechanism with shapes.
3. Mention one tradeoff or failure mode.
4. Give a practical check or example.

---

## Q1. What is a tensor, and how is it different from a NumPy array?

**Technical answer — say this:** A tensor is an n-dimensional typed array with shape and stride metadata. In PyTorch it also has a device and can participate in automatic differentiation. A NumPy array is primarily CPU-oriented, while a PyTorch tensor can run on accelerators and record an autograd graph. Conversion semantics matter: `torch.tensor(data)` copies, `torch.as_tensor` avoids copies when possible, and `torch.from_numpy` can share NumPy storage ([PyTorch tensor construction](https://docs.pytorch.org/docs/stable/generated/torch.tensor.html)).

**Layman's answer:** Numbers are the सामान; shape is the packing plan, device is the warehouse, and autograd is the transaction history.

**Desi example:** A kirana inventory list and a tensor may contain the same quantities. The tensor additionally says how shelves are arranged, whether the stock is in the local shop or a distant warehouse/GPU, and whether changes must be tracked for accounting.

**Likely follow-up:** What happens if a shared NumPy array is modified? The tensor created with `from_numpy` can observe that storage change.

## Q2. Explain rank, shape, axis, and stride.

**Technical answer — say this:** Rank or `ndim` is the number of axes. Shape gives the length of every axis. An axis is one indexed direction, such as batch or feature. Stride gives the storage jump needed to advance by one along each axis. For a contiguous `[3,4]` row-major tensor, the stride is typically `[4,1]`. Transposing it changes shape to `[4,3]` and stride to `[1,4]` without moving the underlying values.

**Layman's answer:** Shape tells me the room layout; stride tells me how many steps to reach the next chair in each direction.

**Desi example:** In a cinema with 3 rows and 4 seats, shape is `[3,4]`. Moving one row forward skips 4 stored seats; moving one seat sideways skips 1.

**Likely follow-up:** Is tensor rank the same as matrix rank? No. Tensor `ndim` counts axes; matrix rank measures linear independence.

## Q3. What is the difference between `view`, `reshape`, `transpose`, and `contiguous`?

**Technical answer — say this:** A view shares storage and changes metadata. `view` requires a stride-compatible layout and never silently copies. `reshape` returns a view when possible but may copy otherwise. `transpose` swaps axes and often creates a non-contiguous view. `contiguous` materializes values in a contiguous layout when needed. PyTorch documents these storage-sharing rules in [Tensor Views](https://docs.pytorch.org/docs/stable/tensor_view.html) and the exact `view` compatibility condition in [`Tensor.view`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.view.html).

**Layman's answer:** `view` rearranges the index page; `contiguous` physically rearranges the book.

**Desi example:** A railway reservation chart can be read coach-first or berth-first without rewriting it. That is a view. Printing a new chart in the new order is the copy made by `contiguous`.

**Likely follow-up:** Why call `.contiguous()` before `.view()` after a transpose? Because the transposed strides may not support the requested flattening.

## Q4. Explain broadcasting and a common broadcasting bug.

**Technical answer — say this:** Broadcasting aligns shapes from the right. Each aligned dimension must be equal, one must be 1, or one must be missing. Operands can be logically expanded without copying their data, while the operation's output normally allocates its own result. A common bug is `[4,1] + [4]`, which yields `[4,4]`, because `[4]` aligns as `[1,4]` ([PyTorch broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html)).

**Layman's answer:** **Right-align; same or singleton.**

**Desi example:** One masala amount `[spices]` can be applied to every plate in `[tables, plates, spices]`. But if you accidentally align “plates” with “spices,” the recipe expands in the wrong direction.

**Likely follow-up:** How do you make intent explicit? Insert axes with `unsqueeze` and assert the expected result shape.

## Q5. What is the difference between elementwise multiplication, dot product, and matrix multiplication?

**Technical answer — say this:** Elementwise multiplication requires broadcast-compatible shapes and multiplies aligned entries. A dot product multiplies corresponding vector entries and sums to a scalar. Matrix multiplication performs many dot products: `[m,k] @ [k,n] -> [m,n]`. In PyTorch, `*` is elementwise and `@`/`matmul` is matrix multiplication.

**Layman's answer:** Elementwise means “pair every seat with the same seat.” Dot means “pair and total one row.” Matmul means “do those totals for many row-column pairs.”

**Desi example:** In a cricket scorecard, multiplying each batter's runs by a weight is elementwise. Summing weighted runs is a dot product. Comparing many batters against many scoring profiles is matrix multiplication.

**Likely follow-up:** Why is a linear layer a matrix transformation? Every output feature is a learned dot product with the input.

## Q6. Why is the dot product used for attention, and why divide by `sqrt(d)`?

**Technical answer — say this:** A dot product measures alignment but also depends on vector magnitudes. Attention uses `QKᵀ` to score how well each query matches each key. If Q and K components have roughly unit variance, dot-product variance grows with head width `d`; dividing by `sqrt(d)` stabilizes the score scale before softmax and reduces saturation ([Attention Is All You Need](https://arxiv.org/abs/1706.03762)).

**Layman's answer:** **Q asks, K matches, V answers.** Scaling stops a long answer sheet from producing huge marks merely because it has more questions.

**Desi example:** Matching a food order to restaurant tags uses query-key similarity; the value is the restaurant information returned after the match.

**Likely follow-up:** Dot product versus cosine similarity? Cosine removes magnitude; attention normally learns projections and uses scaled raw dot products.

## Q7. How does PyTorch autograd work?

**Technical answer — say this:** PyTorch uses reverse-mode automatic differentiation. During the forward pass, operations on tensors requiring gradients build a dynamic DAG of `Function` objects. Calling `backward()` traverses that graph in reverse and applies vector-Jacobian products through the chain rule. Gradients accumulate in leaf tensors' `.grad` fields ([autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)). Reverse mode is efficient when a scalar loss depends on many parameters.

**Layman's answer:** The bill is computed forward; responsibility for the bill is distributed backward.

**Desi example:** A wedding budget is the final loss. Backtracking through catering, venue, travel, and guest counts tells how much each choice changed the total.

**Likely follow-up:** Why “dynamic” graph? The recorded graph follows the actual Python control flow of that forward execution.

## Q8. What are leaf tensors, `grad_fn`, and `detach()`?

**Technical answer — say this:** A leaf tensor is not the result of a recorded operation and is typically a model parameter or user-created tensor with `requires_grad=True`. Gradients are accumulated on leaves by default. Non-leaf outputs usually have a `grad_fn` describing the operation that created them. `detach()` returns a tensor sharing storage but disconnected from the current autograd history, so later operations do not send gradients through the detached boundary. Because storage is shared, an in-place mutation through either alias can still change the other's values; use `detach().clone()` when isolation is required.

**Layman's answer:** Leaves are employees who receive the final blame report; `grad_fn` is the manager chain; `detach` cuts the reporting line, not the shared filing cabinet.

**Desi example:** Detaching a dashboard metric is like copying a UPI total for display without letting the display calculation alter the accounting system.

**Likely follow-up:** Why can careless `.detach()` break training? It silently removes a path by which parameters should receive gradients.

## Q9. Why do gradients accumulate, and when is that useful?

**Technical answer — say this:** `.backward()` adds into existing `.grad` buffers rather than overwriting them. This supports combining several losses and simulating a larger batch through microbatch accumulation. In the normal one-batch-one-step loop, call `optimizer.zero_grad(set_to_none=True)` before backward so stale gradients do not leak into the new update. `None` can save memory and lets optimizers distinguish “no gradient” from a zero gradient. With unequal microbatch sizes or token counts, scale each loss according to the desired total reduction rather than blindly dividing by the number of microbatches.

**Layman's answer:** The contribution box keeps collecting until someone empties it.

**Desi example:** Several apartment residents can add payments before one society bill is paid. If last month's slips remain in the box, the new total is wrong.

**Likely follow-up:** If accumulating four equal-sized microbatches whose losses are means, should loss be divided by four? Yes for equivalence to one combined mean; unequal microbatches require sample/token-weighted scaling.

## Q10. Compare `model.eval()`, `torch.no_grad()`, and inference mode.

**Technical answer — say this:** `model.eval()` changes module behavior, notably disabling dropout and switching BatchNorm to stored statistics. It does not disable gradient recording. `torch.no_grad()` prevents graph recording within its context. Inference mode is more restrictive and can remove additional autograd overhead. PyTorch explicitly describes evaluation mode as orthogonal to grad modes ([autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)).

**Layman's answer:** `eval()` changes how the shop operates; `no_grad()` tells accounting not to keep receipts.

**Desi example:** During a mock exam, turning off random question dropout is `eval`; choosing not to preserve working steps for backtracking is `no_grad`.

**Likely follow-up:** What should validation use? Usually both `model.eval()` and `torch.no_grad()` or inference mode.

## Q11. Why can in-place operations cause autograd errors?

**Technical answer — say this:** Backward formulas may need values saved during forward. An in-place modification can overwrite a saved tensor or change its version counter, making the derivative invalid. PyTorch detects many such cases and raises a version-mismatch error. In-place operations can reduce allocations, but the memory benefit is often smaller than expected because autograd already reuses buffers.

**Layman's answer:** Do not erase intermediate working before the examiner checks the derivation.

**Desi example:** If a shopkeeper overwrites yesterday's ledger entry before reconciling today's balance, the backward audit cannot reconstruct the correct contribution.

**Likely follow-up:** Are all in-place operations forbidden? No, but they require understanding whether backward needs the original value.

## Q12. Why might a GPU implementation be slower than CPU?

**Technical answer — say this:** GPUs win on sufficiently large parallel workloads. Small kernels, repeated launches, synchronization, host-device transfers, non-optimal dtypes, and poor memory access can dominate. CUDA is asynchronous, so wall-clock timing without synchronization can be wrong. PyTorch recommends CUDA events or explicit synchronization for accurate timings ([CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)).

**Layman's answer:** A bus moves many people efficiently, but hiring a bus for one passenger is slower than a scooter.

**Desi example:** Sending one chai order through a national logistics hub is absurd; batching 10,000 orders is where the large system pays off.

**Likely follow-up:** What does a fair benchmark require? Warm-up, identical inputs/dtypes, synchronization, repeated trials, and a clear decision about whether transfers count.

## Q13. What is mixed precision, and why is gradient scaling needed?

**Technical answer — say this:** Mixed precision runs selected operations in lower precision for speed and memory savings while keeping numerically sensitive work in higher precision. Float16 has a limited exponent range, so small gradients may underflow. Gradient scaling multiplies the loss before backward, then unscales gradients before clipping or stepping. PyTorch combines `autocast` with `GradScaler` for typical FP16 training ([AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)). Bfloat16 has roughly FP32's exponent range, so gradient scaling is generally unnecessary for BF16, although finite-value checks still matter.

**Layman's answer:** Enlarge faint handwriting before scanning, then restore the original scale afterward.

**Desi example:** A ₹0.001 accounting entry may round to zero in a coarse ledger. Temporarily recording all values in paise preserves the small entry.

**Likely follow-up:** Clip before or after unscaling? After unscaling, otherwise the threshold is applied to artificially enlarged gradients.

## Q14. How would you debug a tensor shape mismatch in a model?

**Technical answer — say this:** First assign semantic names to every axis. Print or assert shapes at subsystem boundaries, then work backward from the failing operation. For matmul, verify inner dimensions; for broadcasting, right-align axes; for attention, check `D % H == 0`; for losses, check the exact logits/target contract. Avoid “fixing” errors with arbitrary reshapes because that may preserve element count while corrupting meaning.

**Layman's answer:** Name the compartments before moving the luggage.

**Desi example:** A train has `[coaches, berths]`; flattening both into one list and reshaping randomly may preserve passenger count but put people in the wrong coach.

**Likely follow-up:** Which assertions would you add? Expected shape, finite loss, matching device, valid class-ID range, and residual-input/output equality.

## Q15. A training loss becomes NaN. What do you check first?

**Technical answer — say this:** Check whether inputs, logits, loss, and gradients are finite to locate the first failure. Then inspect learning rate, invalid operations such as `log(0)` or division by zero, overflow in low precision, incorrect normalization epsilon, exploding gradients, bad labels, and unsafe in-place updates. Enable anomaly detection only for debugging because it adds overhead. Reduce the case to one batch and one layer.

**Layman's answer:** Find the first station where the train derailed; do not inspect only the final station.

**Desi example:** If a UPI reconciliation total is wrong, trace the first corrupted transaction rather than staring at the final daily total.

**Likely follow-up:** Immediate mitigations? Lower the learning rate, use stable loss functions, accumulate sensitive statistics in float32, clip gradients, and validate data—but still identify the root cause.

## Q16. What is the difference between a tensor, an `nn.Parameter`, and a registered buffer?

**Technical answer — say this:** A tensor is the general data object. An `nn.Parameter` is a tensor subclass that an `nn.Module` registers as trainable state when assigned as an attribute, so it appears in `.parameters()` and the `state_dict`. A registered buffer is persistent module state that moves with the module and normally appears in the `state_dict`, but it is not returned as an optimizer parameter. An ordinary tensor attribute gets neither behavior automatically.

**Layman's answer:** A parameter is an employee whose work the optimizer changes; a buffer is official company equipment that travels with the team but is not trained; an ordinary tensor is just an item left on a desk.

**Common trap:** `requires_grad=False` does not turn a parameter into a buffer. It remains registered as a parameter unless the module structure changes.

**Implementation check:** Register a running count with `register_buffer`, move the model to another device, and verify both `state_dict()` membership and exclusion from `named_parameters()`.

## Q17. Compare `expand` and `repeat`.

**Technical answer — say this:** `expand` can enlarge size-1 dimensions by returning a zero-stride view, so repeated logical entries alias the same storage and no repeated data is allocated. `repeat` physically tiles data into new storage and can repeat non-singleton dimensions. `expand` is memory-efficient for read-only broadcasting, but in-place writes are unsafe when several indices alias one value.

**Layman's answer:** `expand` prints one railway notice and points many counters to it; `repeat` prints a separate copy for every counter.

**Common trap:** Assuming an expanded tensor has independent writable elements because its shape is larger.

**Implementation check:** Expand a `[1,4]` tensor to `[3,4]`, inspect its stride, then compare storage size with `repeat(3,1)`.

## Q18. Why does `backward()` need an argument for a non-scalar output?

**Technical answer — say this:** Reverse-mode autodiff propagates an upstream cotangent. A scalar output implicitly uses an upstream value of one. For a vector output `y`, supplying vector `v` asks PyTorch for the vector–Jacobian product `vᵀJ`; without `v`, there is no unique scalar objective and therefore no single gradient to propagate. Training usually reduces per-example losses to a scalar for this reason.

**Layman's answer:** If a report has several totals, you must say how much each total matters before assigning one combined responsibility score to every input.

**Likely follow-up:** When would you avoid reducing to one scalar? Per-sample gradients, Jacobian analysis, and custom sensitivity calculations may use explicit VJPs or `torch.func` transforms.

**Implementation check:** For `x=[1,2]`, `y=x²`, use `v=[1,0.5]` and verify the VJP is `[2,2]`.

---

## Rapid-fire recall

| Prompt | One-line answer |
|---|---|
| Tensor debugging order | storage/shape/stride, dtype, device, graph |
| Broadcasting | right-align; same or singleton |
| `view` vs `reshape` | `view` requires compatible strides; `reshape` may copy |
| Attention roles | Q asks, K matches, V answers |
| Autograd | dynamic reverse-mode differentiation |
| Why zero gradients? | `.grad` accumulates |
| Validation switches | `eval()` changes modules; `no_grad()` disables recording |
| GPU timing | warm up and synchronize/use CUDA events |
| Parameter vs buffer | both are module state; only parameters are optimized by default |
| `expand` vs `repeat` | zero-stride view vs physical tiling |
| Vector output backward | supply the upstream vector for a VJP |

## Practice drills

1. Given `[B,T,D]`, write the exact operations to obtain `[B,H,T,D/H]` and merge it back.
2. Predict the result shape of five broadcasting examples before running them.
3. Implement a scalar function and verify autograd with a finite-difference gradient.
4. Explain a non-contiguous transpose using shape and stride only.
5. Diagnose a deliberately broken training loop containing stale gradients and active dropout during validation.
6. Overfit one tiny batch and use failure to reduce the bug to data, shape, loss, gradient, or optimizer state.
