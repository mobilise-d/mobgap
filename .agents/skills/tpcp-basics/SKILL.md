---
name: tpcp-basics
description: Use when implementing or reviewing core tpcp classes, especially Algorithms and Pipelines, parameter definitions, action methods, result attributes, cloning, and nested parameter handling.
---

# tpcp Basics

Read `../tpcp-builder/SKILL.md` first for the global guardrails.
Also load `../tpcp-datasets/SKILL.md` for custom datasets and `../tpcp-optimization/SKILL.md` for `self_optimize`.

## Build Pattern

- Subclass `Algorithm`, `Pipeline`, or `OptimizablePipeline`.
- Declare any useful class-level parameter annotations.
- In `__init__`, assign each arg directly to `self`.
- Algorithms should accept simple/raw inputs, not whole dataset objects.
- Action methods compute results, store them on `*_` attrs, and return `self`.
- Pipelines consume one dataset datapoint/group, not an entire dataset split.

## Parameters

- In tpcp, all init args are parameters.
- If a value should be tunable/trainable/searchable, expose it in `__init__`.
- Use `set_params(...)` for programmatic updates, including nested updates like `algo__threshold=...`.
- Nested parameter annotations belong on the current class, e.g. `algorithm__threshold: OptimizableParameter[float]`.

## Action Methods

- Custom algorithms should set `_action_methods` to their action name(s), e.g. `"detect"`.
- Pipelines already use `run`/`safe_run`.
- Prefer `@make_action_safe`.
- `safe_run()` checks:
  - returns `self`
  - writes at least one `*_` result
  - does not modify parameters

## Cloning vs. Resetting

- Use `reset()` before each per-datapoint inference/action call on a nested algorithm (e.g., inside `Pipeline.run()`). Using `reset()` instead of `clone()` here enables massive performance improvements when you are confident your code does not unintentionally modify parameters and disable `runtime_safety_checks`.
  - `reset()` always returns a **new copy** with all `*_` results and stray non-parameter attrs dropped (it does not mutate `self` in place).
  - When `runtime_safety_checks=True` (default), `reset()` deep-clones for full isolation.
  - When `runtime_safety_checks=False` (via `set_config` / `config_context`), `reset()` returns a shallow copy (recreating nested tpcp objects without deep-copying non-tpcp leaves such as trained models or arrays).
- Use `clone()` whenever parameters will be modified (e.g., before `set_params(...)` or `self_optimize(...)`).
- `clone()` always copies parameters deeply (recursively cloning nested tpcp objects and deep-copying other objects) and drops results and other non-parameter attrs, regardless of `runtime_safety_checks`.
- Unlike `sklearn.clone`, tpcp keeps fitted sklearn estimator state because trained models are treated as parameters.

## Mutable Defaults

- Wrap defaults like `list`, `dict`, `np.ndarray`, `pd.DataFrame`, tpcp objects, sklearn estimators, or custom class instances in `cf(...)`.
- For dataclasses/attrs, use their own factories instead of `cf(...)`.

## Common Mistakes

- Doing parameter validation or derived-parameter setup in `__init__`.
- Giving a parameter a trailing `_`; that suffix is reserved for results.
- Forgetting to call `reset()` before calling a nested algorithm in `run`, or `clone()` before mutating/optimizing it.
- Ignoring the return value of `reset()` (it returns a new instance rather than mutating in place).
- Running one algorithm instance repeatedly and expecting older results to remain.
- Storing learned templates/models on ad-hoc attrs instead of init parameters.

## Minimal Pattern

```python
class MyPipe(Pipeline[MyDataset]):
    algo: Parameter[MyAlgo]
    output_: pd.DataFrame

    def __init__(self, algo: MyAlgo = cf(MyAlgo())):
        self.algo = algo

    def run(self, datapoint: MyDataset):
        algo = self.algo.reset()
        algo = algo.detect(datapoint.signal, datapoint.sampling_rate_hz)
        self.output_ = algo.events_
        return self
```

## Source of Truth

- `https://tpcp.readthedocs.io/en/latest/guides/general_concepts.html`
- `https://tpcp.readthedocs.io/en/latest/guides/algorithms_pipelines_datasets.html`
- `https://tpcp.readthedocs.io/en/latest/auto_examples/algorithms/_01_algorithms_qrs_detection.html`
- API docs for `Algorithm`, `Pipeline`, `make_action_safe`, `clone`, `reset`, and `config_context`
