# Python training API

Tynx is eager by default. Each ordinary tensor operation executes through Burn immediately and
builds a dynamic autodiff tape when gradient tracking is enabled. A backend may still queue or fuse
device work internally; that does not change Python-visible eager semantics.

## Supported training surface

| Area | Current support |
| --- | --- |
| Tensor storage | `float32`, `float16`, `int64`, and `bool`, converted with `cast()`, `to()`, or the PyTorch-style `float()`, `half()`, `long()`, and `bool()`; ranks 1 to 6; Python scalars and rectangular sequences; NumPy interchange |
| Half precision | Eager `float16` inference: `dtype="float16"` on factories, `Parameter`/`Buffer` state, `nn.init`, `Module.half()`/`float()`/`to(dtype=...)`, `Linear(dtype=...)`, and `float16` arithmetic, matmul, activations, `cat`/`stack`, and `FourierFeatures` (up to 7 bands) on devices with half-precision kernels. Training and capture stay `float32` |
| Differentiation | Reverse-mode autograd for `float32`, leaf and parameter gradients, `backward()` from a one-element loss or with an explicit gradient, accumulation until `zero_grad`, `detach`, and `no_grad` |
| Core math | Broadcast arithmetic, matmul, reductions, extrema, activations, sine/cosine, softmax/log-softmax, clamp, reshape/flatten/transpose/permute/squeeze/unsqueeze, masks/where, and differentiable gather |
| Layers | `Linear`, `Conv2d`, `Embedding`, pooling, `LayerNorm`, `BatchNorm1d`, `BatchNorm2d`, `Dropout`, `ReLU`, `SiLU`, and `Sequential`; `tynx.experimental.nn.FourierFeatures`, which may change between minor releases |
| Losses | MSE, cross entropy, and binary cross entropy with logits; `reduction` supports `none`, `mean`, and `sum` |
| Optimizers | SGD, Adam, and AdamW; parameter groups; learning-rate schedulers; gradient clipping; native resumable state |
| State | Stable `Parameter`/`Buffer` identity, deterministic named traversal, state dictionaries, hard/Polyak target updates, and atomic model-plus-optimizer checkpoints |
| Distributions | Categorical and Normal `sample`, `log_prob`, and `entropy`; shared or explicit seeding; detached samples |
| Imported ONNX | Multi-input/output calls, stable trainable initializer slots, user-composed losses, structured trainability reports, and shared authored/imported optimizer loops |
| Capture | Exact-signature forward or whole-step replay, structured outputs, stable parameter slots, backward/optimizer effects, imported model calls, and advancing Dropout/Categorical/Normal RNG |

NumPy inputs normalize common host-default dtypes at the boundary: `float64` is deterministically
narrowed to `float32`, while `int32` is losslessly widened to `int64`. Passing the corresponding
explicit `dtype="float32"` or `dtype="int64"` is accepted; contradictory or unsupported explicit
dtypes raise instead of silently selecting another representation. The implicit floating-point
conversion uses ordinary IEEE narrowing, so values may round and finite values outside the
`float32` range may overflow.

For ONNX inference, `tynx.load(path)` returns a callable `Session`. Pass a one-element tensor for
an ONNX scalar input. The session uses the declared input type to distinguish a scalar from a
vector of length one. A `float16` input can use a `float16` tensor on a device with half-precision
support, and half-precision tensor outputs keep their dtype. Other floating-point tensor outputs
use Python's Tynx `float32` dtype. A model that loads successfully can still encounter unsupported
operators at execution. For fine-tuning, use `tynx.load(path, trainable="auto")` and inspect the
model's `trainability_report()` before training.

The checked-in [examples](../examples/README.md) cover authored eager training, imported ONNX
fine-tuning, and a captured imported PPO update.

## PyTorch differences

- There are no rank-zero tensors yet. A scalar reduction has shape `(1,)`, `numel == 1`, supports
  `item()`, and can be the root of `backward()`.
- Per-dimension reductions follow PyTorch's `keepdim=False` default at the Python boundary, subject
  to the rank-one scalar floor above.
- Training is currently `float32` only. Integer and boolean tensors participate in indexing,
  selection, targets, and masks but do not carry gradients.
- `float()`, `half()`, `long()`, `bool()`, `cast()`, and `to()` return the tensor itself when its
  dtype already matches, as in PyTorch, so a `Parameter` stays that `Parameter`. A call that
  changes the dtype returns a new tensor, and `tynx.compile` runs a function containing one eagerly
  (or raises under `fullgraph=True`). There is no `int()`: tensors cannot be cast to `int32`.
- `float16` runs eager inference only. `float16` tensors compute only with `float16` operands:
  arithmetic, comparisons, the float unary operations and activations, reductions, extrema,
  `where`, views, matmul, `cat`, and `stack`. Python scalars take the `float16` dtype, and mixing
  `float16` with `float32` raises `TypeError` where PyTorch would promote: convert explicitly with
  `half()` or `float()`. Conversions, factories, and data round to nearest-even through `float32`,
  like PyTorch, and `rand(dtype="float16")` returns multiples of 2**-11 below 1. On a device
  without half-precision kernels, such as a WGPU device created without `SHADER_F16`, every
  `float16` conversion, factory, operation, and `Module.half()` raises `TypeError` before any
  kernel runs.
- `float16` tensors and parameters do not carry gradients: `requires_grad=True`, `backward()`,
  `half()` of a tensor that requires grad under grad mode, and SGD/Adam/AdamW over `float16`
  parameters raise `TypeError`. Train in `float32` and convert with `Module.half()` for inference.
  `Module.half()`, `float()`, and `to(dtype=...)` convert each `Parameter` and `Buffer` in place,
  keeping its identity, and `float()` restores the gradients a parameter requested. `nn.init`
  draws in `float32` and rounds once into `float16` state. `Linear` requires its input and weight
  to share one dtype.
- `tynx.compile` does not capture `float16`: calls with `float16` arguments, and traces that read
  `float16` parameter or buffer state, run eagerly, and `fullgraph=True` raises instead. Only those
  calls fall back: graphs captured for other calls stay cached, and the function warns once with a
  `RuntimeWarning`. Converting a module with `half()` or `float()` invalidates graphs already
  captured from its parameters, so after `float()` the next call captures a new graph.
- Adopted external `int32` storage computes only with `int32` operands: `+`, `-`, `*`, negation,
  `abs`, comparisons, extrema, `where`, and views; its `sum` is `int64`. It has no `/`, `**`,
  `mean`, or float unary operations such as `relu` and `clamp`. It raises `TypeError` for a float
  scalar, where PyTorch would promote, for a bool scalar, which PyTorch treats as an integer, and
  for any other dtype, and `ValueError` for an integer outside the `int32` range instead of
  wrapping it: convert explicitly with `cast()` or `long()`. It carries no gradients, and
  `tynx.compile` runs calls with such arguments eagerly (or raises under `fullgraph=True`).
- Other operations raise `TypeError` for both `float16` and `int32`, even with operands of their
  own dtype: `sort`, `argsort`, `topk`, `split`, `chunk`, `repeat`, `nonzero`, `gather`,
  `index_select`, and advanced indexing. `int32` has no `cat` or `stack` either.
- Tensor ranks above six, full PyTorch advanced-indexing semantics, sparse tensors, distributed
  training, and mixed precision are not implemented. Basic slicing and one-dimensional first-axis
  advanced indexing are supported.
- In-place arithmetic such as `+=` is rejected. Optimizer publication and explicit `copy_` into a
  stable `Parameter` or `Buffer` are off-tape state changes.
- `backward()` frees its eager graph. Gradients remain available and accumulate until explicitly
  cleared, matching the usual PyTorch optimizer loop.
- `nn.Module` is available as a convenience but is not mandatory. State discovery deliberately
  traverses `__dict__`, lists, tuples, dictionaries, and Tynx state objects without invoking
  properties, descriptors, arbitrary iterators, or `__getattr__`.
- `nn.Module` provides `parameters`, `named_parameters`, `buffers`, `named_buffers`, `state_dict`,
  `load_state_dict`, `train`, `eval`, `zero_grad`, and `register_buffer`. The recursive traversal
  helpers `children`, `named_children`, `modules`, `named_modules`, and `apply` are not
  implemented, so idioms such as `model.apply(init_fn)` have no direct equivalent. Initialize
  through `nn.init` on individual parameters instead.
- Modules and tensors are bound to the backend they were constructed on. `Module.to` and
  `Tensor.to` change dtype only; moving across backends and the `cpu` and `cuda` shorthands do not
  exist. Tensor factories and some modules take `device=`, but layer constructors such as `Linear`
  and `Conv2d` do not yet, so set `BURN_DEVICE` before importing Tynx to place a whole model.
- Losses accept `reduction` only. `cross_entropy` has no `weight`, `ignore_index`, or
  `label_smoothing`, and `zero_grad()` takes no `set_to_none` argument.
- Imported BatchNorm currently uses fixed running statistics, and imported Dropout must be
  inactive. The trainability report rejects unsupported gradient paths before the first update.
- Model state access and optimizer publication are currently serialized; concurrent readers cannot
  observe a partially published multi-parameter update.

## Capture differences from PyTorch and tinygrad

`tynx.compile` is an explicit tracing cache, not PyTorch Dynamo bytecode analysis. The first call
executes eagerly while recording supported tensor operations; matching later calls replay a native
Rust graph. It currently guards exact tensor shape, dtype, device, declared static arguments, and
parameter structure. Ordinary parameter value updates do not cause recompilation.

Python values reachable only through closures, globals, or arbitrary object attributes are frozen
at trace time. Pass changing values as Tensor arguments, or expose call arguments through
`static_argnames`. Unsupported behavior falls back for the whole function by default;
`fullgraph=True` raises instead. The exception is a dtype that capture cannot hold, `float16` or
`int32` arguments and `float16` parameter or buffer state: only the calls that use it run eagerly.
Failed traces are torn down and do not poison compatible cached graphs.

This resembles tinygrad's explicit `TinyJit` usage more than PyTorch's transparent compiler, but
ordinary Tynx execution is eager rather than a user-visible lazy schedule. Capture is optional and
does not define eager semantics. The current whole-step CPU benchmark is approximately break-even
and is tracked as an optimization target, not advertised as a universal speedup.

## Imported-model boundary

Use `tynx.load(path, trainable="auto")` to request a trainable model. Loading for inference does not
imply that every selected output has a supported backward path. Inspect
`model.trainability_report()` or call `model.require_trainable()` before constructing the optimizer.
Initializers are classified as trainable parameters, mutable buffers, or constants; ambiguous and
unsupported uses are reported explicitly.

Imported and authored models share the same eager loop:

```python
optimizer.zero_grad()
prediction = model(input)
loss = tynx.nn.functional.mse_loss(prediction, target)
loss.backward()
optimizer.step()
```

Use `tynx.synchronize()` when a host boundary requires completion of queued accelerated work.
`BURN_DEVICE=flex` explicitly selects the CPU backend when a WGPU-enabled wheel is installed.
