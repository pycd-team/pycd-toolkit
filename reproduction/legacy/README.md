# Historical checkpoint reproduction

ICDM keeps registered graph layers by default. For historical checkpoints that
omit **all** graph-layer parameters, `legacy_graph_layers=True` can be passed to
`ICDM` or through `create_model` arguments. This mode reproduces the old ordinary
Python lists, including their original precision and module traversal behavior.
It requires the recorded random seed and original construction order; it is not
a general repair for missing weights. The audited legacy protocol seeds before
construction, builds once inside `create_model`, then calls `model.build(np_train)`
once more before strictly loading the checkpoint. Use the saved evaluation batch
size. Checkpoints with registered layers use the normal path; the audited Junyi
runs evaluate the entire test set in one batch. Validate reconstructed outputs
against preserved predictions. `icdm_uses_legacy_graph_layers` in
`reproduction.legacy.checkpoint_compat` distinguishes fully absent from partial graph
state, so partially damaged checkpoints still fail strict loading.

ICDM supports ordinary `model.eval()` and `model.train(bool)` again. Its historical
multi-argument training call is retained and is also available as `model.fit(...)`.

DisenGCD now registers architecture parameters in `state_dict`, separates their
optimizer from ordinary weights, and uses deterministic operation selection and
cached graph propagation during evaluation. This implementation matches the
retrained checkpoints. Load strictly and retain each run's complete architecture
configuration. `require_disengcd_architecture` explicitly rejects missing trained
architecture tensors. Historical checkpoints require an explicit, validated
replay protocol; arbitrary initialization does not establish reproduction. `reproduction.legacy.checkpoint_compat.prepare_disengcd_graph` reuses saved graph files without
modifying datasets or allocating dense adjacency matrices.

Run the focused compatibility checks from this repository:

```bash
python -m unittest discover -s tests -p test_legacy_reproduction.py -v
```

For a diagnostic Junyi-only replay, use the explicit reproduction entry point:

```python
from reproduction.legacy.disengcd_legacy_junyi import create_junyi_diagnostic
model = create_junyi_diagnostic(args)  # args.dataset must be "junyi"
```

Supply the same graph/configuration fields as the DisenGCD constructor. This
helper constructs a model only, without training optimizers. It warns that missing
architecture is initialized, not restored. The core `create_model` factory no
longer selects this diagnostic; the old `disengcd_legacy_junyi=True` flag raises a
migration error. Compare predictions and report missing historical configuration
as assumptions.

The Junyi diagnostic uses the published student/exercise/knowledge node order.
Its fivefold AUC is 0.8291 versus the table's 0.8290, but maximum per-sample
prediction error is 0.03989. It remains diagnostic, not an accepted restoration.

For the audited July XES3G5M (dataset name `peiyou`) checkpoints, use
`reproduction.legacy.disengcd_legacy_replay.FOLDS[fold]` for the recorded configuration and
call `install_legacy_replay(fold)` **in a fresh evaluation-only process before
model construction**. Supply checkpoint/data paths locally, seed with the recorded
seed, reuse saved graphs with `prepare_disengcd_graph`, construct the model, and
strictly load the matching checkpoint. Preserve the recorded evaluation batch
size. This process-local adapter restores knowledge/exercise/student ordering,
seeded architecture initialization, and historical random-operation sampling.
It changes class methods for the process lifetime: do not use it for training,
modern checkpoints, or multiple folds in one process. It is deliberately not
enabled by default. Fivefold AUC/ACC/RMSE are respectively
0.8073 +/- 0.0096, 0.8229 +/- 0.0031, and 0.3560 +/- 0.0036;
maximum per-sample error versus historical predictions is 1.11e-16.

These checks establish checkpoint inference compatibility, not independent
training reproduction. KAN2CD and RMCD implementations are available through
`create_model`; RMCD callers must provide the training graph as `args.rmcd_graph`.
Local experiment outputs, datasets, and checkpoints are not part of this update.

These tools are excluded from the installed package. Run them from a repository
checkout with its root on the Python path.
The core `pycd` package does not import `reproduction`. Importing the replay module
has no side effects; calling its installer explicitly patches the current process.
