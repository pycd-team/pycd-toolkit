# Models

All models are created by name with `pycd.models.init_model.create_model` and trained
by `examples/wandb_train_test.py`. Each has an `examples/example_<name>.py` script with
default hyper-parameters and an `examples/seedwandb/<name>.yaml` sweep configuration.

| Name (`--model_name`) | Class | Family | Extra dependency |
|---|---|---|---|
| `irt` | {class}`~pycd.models.irt.IRT` | Psychometric | |
| `mirt` | {class}`~pycd.models.mirt.MIRT` | Psychometric | |
| `dina` | {class}`~pycd.models.dina.DINA` | Psychometric | |
| `neuralcdm` | {class}`~pycd.models.neuralcdm.NeuralCDM` | Neural | |
| `kancd` | {class}`~pycd.models.kancd.KaNCD` | Neural | |
| `kscd` | {class}`~pycd.models.kscd.KSCD` | Neural | |
| `cscd` | {class}`~pycd.models.cscd.CSCD` | Neural | Exercise A matrix and Q-masked adaptation |
| `sacd` | {class}`~pycd.models.sacd.SACD` | Neural | Fixed question and concept embeddings |
| `kan2cd` | {class}`~pycd.models.kan2cd.KAN2CD` | Neural | |
| `orcdf` | {class}`~pycd.models.orcdf.ORCDF` | Graph | |
| `rcd` | {class}`~pycd.models.rcd.RCD` | Graph | `graph` |
| `disengcd` | {class}`~pycd.models.disengcd.DisenGCD` | Graph | `graph` |
| `icdm` | {class}`~pycd.models.icdm.ICDM` | Graph | `graph` |
| `h2cd` | {class}`~pycd.models.h2cd.H2CD` | Hypergraph | Fixed graph inputs and PyTorch with `scatter_reduce` |
| `rmcd` | {class}`~pycd.models.rmcd.RMCD` | Graph | `pyg` |

## CSCD

CSCD uses the Q matrix to identify the concepts associated with an exercise.
A second, fixed matrix A describes the cognitive skills required to solve it.
The model combines the exercise embedding with its row of A, then uses the
Q mask to condition concept representations on the exercise. Student and
exercise features interact with these representations to predict correctness.

Install the [fixed split and A matrix](../datasets/overview.md#cscd-matrices).
Run from the repository root after installing PyCD in editable mode.

```bash
python examples/example_cscd.py --dataset Grade3 --fold 0
```

Use the [reproduction guide](../reproduction.md#cscd) to run all five folds
offline from `cscd.csv`. To tune new parameters, follow the
[sweep guide](../benchmark/sweeps.md) with `MODEL_NAME=cscd`,
`DATASET=Grade3` and `RUN_CAP=30`. Select each fold by validation AUC.

Load the same A matrix for training and inference. The checkpoint stores
model parameters separately from the matrix. CSCD supports AUC, accuracy
and RMSE. The shared evaluator returns a placeholder for DOA.

## SACD

**SACD** combines learned question and concept IDs with fixed text embeddings.
Two Gaussian kernel losses align similarities across these representations.
The concept loss uses all concepts. The question loss uses the current minibatch,
including repeated questions. Training clips the gradient norm at 1.

See {doc}`../reproduction` for the five-fold command.

## RMCD

RMCD needs a heterogeneous user–exercise–concept graph. `wandb_train_test.py` builds it
from the training split of the current fold with `pycd.data.rmcd_graph.build_rmcd_graph`;
callers of `create_model` outside that script must pass it as `args.rmcd_graph`.

## H2CD

**H2CD** first propagates information through a hypergraph connecting questions,
concepts and solution steps. Attention normalizes concept and step scores together
for each question. A second hypergraph connects the students and questions in the
current minibatch. The comparison head uses the Q-matrix to mask the relevant
concepts. For DOA, it estimates per-concept mastery at zero reference difficulty
before student–question propagation, without using held-out answers.

See {doc}`../reproduction` for the five-fold command.

## References

- **IRT**: F. M. Lord. *Applications of Item Response Theory to Practical Testing Problems.* 1980.
- **MIRT**: M. D. Reckase. *Multidimensional Item Response Theory.* Springer, 2009.
- **DINA**: J. de la Torre. DINA model and parameter estimation: a didactic. *JEBS*, 2009.
- **NeuralCDM**: F. Wang et al. Neural cognitive diagnosis for intelligent education systems. *AAAI*, 2020.
- **KaNCD**: F. Wang et al. NeuralCD: a general framework for cognitive diagnosis. *IEEE TKDE*, 2022.
- **KSCD**: H. Ma et al. Knowledge-sensed cognitive diagnosis for intelligent education platforms. *CIKM*, 2022.
- **CSCD**: Y. Lv et al. Cognitive Skill-Guided Knowledge Adaptation with Multi-Agent Collaboration for Neural Cognitive Diagnosis. *WSDM*, 2027.
- **SACD**: Y. Bai et al. Improving Interpretability of Cognitive Diagnosis Models with LLM-based Semantic Augmentation. *SIGIR*, 2026.
- **RCD**: W. Gao et al. RCD: relation map driven cognitive diagnosis for intelligent education systems. *SIGIR*, 2021.
- **ICDM**: S. Liu et al. Inductive cognitive diagnosis for fast student learning in web-based intelligent education systems. *WWW*, 2024.
- **ORCDF**: H. Qian et al. ORCDF: an oversmoothing-resistant cognitive diagnosis framework for student learning in online education systems. *KDD*, 2024.
- **DisenGCD**: S. Yang et al. DisenGCD: a meta multigraph-assisted disentangled graph learning framework for cognitive diagnosis. *NeurIPS*, 2024.
- **RMCD**: J. Qu, M. Zhang, P. Zhang, L. Tao, Y. Wang, Z. Yang and H. Ling. *IJCAI*, 2026. Adapted from the authors' implementation at <https://github.com/swu-qjw-lab/code/tree/main/RMCD>.
- **KAN2CD**: S. Yang, L. Qin and X. Yu. Kolmogorov-Arnold network based cognitive diagnosis. *IJCAI*, 2025.
- **H2CD**: Y. Bai et al. H2CD: Semantic-Enhanced Heterogeneous Hypergraph Network With Large Language Model for Cognitive Diagnosis. *CAAI Transactions on Intelligence Technology*, 2026.

## Default hyper-parameters

Run `python examples/example_<name>.py --help` for the full list. Common arguments:

| Argument | Meaning |
|---|---|
| `--dataset` | Dataset name, as in `configs/data_config.json` |
| `--fold` | Cross-validation fold used for validation (0-4) |
| `--lr`, `--batch_size`, `--epochs` | Optimiser settings |
| `--seed` | Random seed |
| `--use_wandb` | `0` saves locally (default). Set `1` to also track in Weights & Biases |
| `--save_dir` | Output directory (default `examples/model_save/<model>/`) |
