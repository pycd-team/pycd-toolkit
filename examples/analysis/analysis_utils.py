"""Shared utilities for cognitive diagnosis analysis scripts."""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ── Path helpers ──────────────────────────────────────────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_DIR = os.path.dirname(SCRIPT_DIR)
PROJ_ROOT = os.path.dirname(EXAMPLES_DIR)

# Add project root to sys.path so we can import pycd
if PROJ_ROOT not in sys.path:
    sys.path.insert(0, PROJ_ROOT)
if EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, EXAMPLES_DIR)


def results_dir(dataset, model, fold, base=None):
    base = base or os.path.join(EXAMPLES_DIR, 'results')
    return os.path.join(base, dataset, model, f'fold_{fold}')


def output_dir(analysis_name):
    d = os.path.join(SCRIPT_DIR, 'outputs', analysis_name)
    os.makedirs(d, exist_ok=True)
    return d


# ── Data loaders ──────────────────────────────────────────────────────────────

def load_test_predictions(dataset, model, fold, base=None):
    """Load test_predictions.csv → DataFrame with user_id, question_id, correct, predict_correct, predict_proba."""
    path = os.path.join(results_dir(dataset, model, fold, base), 'test_predictions.csv')
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def load_mastery_matrix(dataset, model, fold, base=None):
    """Load mastery_matrix.npy → ndarray (n_students, n_concepts)."""
    path = os.path.join(results_dir(dataset, model, fold, base), 'mastery_matrix.npy')
    if not os.path.exists(path):
        return None
    return np.load(path)


def load_results_summary(dataset, model, fold, base=None):
    """Load results_summary.json → dict."""
    path = os.path.join(results_dir(dataset, model, fold, base), 'results_summary.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def load_q_matrix(dataset):
    """Load Q-matrix → ndarray (n_questions, n_concepts)."""
    path = os.path.join(PROJ_ROOT, 'data', dataset, 'q_matrix.csv')
    df = pd.read_csv(path)
    import ast
    max_concept = 0
    entries = []
    for _, row in df.iterrows():
        qid = int(row['question_id'])
        concepts = ast.literal_eval(str(row['concept_ids']))
        entries.append((qid, concepts))
        if concepts:
            max_concept = max(max_concept, max(concepts))
    n_questions = max(e[0] for e in entries) + 1
    n_concepts = max_concept + 1
    q_mat = np.zeros((n_questions, n_concepts), dtype=np.float32)
    for qid, concepts in entries:
        for c in concepts:
            q_mat[qid, c] = 1.0
    return q_mat


def load_train_data(dataset):
    """Load train_valid.csv → DataFrame."""
    path = os.path.join(PROJ_ROOT, 'data', dataset, 'train_valid.csv')
    return pd.read_csv(path)


def load_test_data(dataset):
    """Load test.csv → DataFrame."""
    path = os.path.join(PROJ_ROOT, 'data', dataset, 'test.csv')
    return pd.read_csv(path)


def get_available_models(dataset, folds=None, base=None):
    """Return list of model names that have results for the given dataset."""
    base = base or os.path.join(EXAMPLES_DIR, 'results')
    ds_dir = os.path.join(base, dataset)
    if not os.path.exists(ds_dir):
        return []
    models = []
    for m in sorted(os.listdir(ds_dir)):
        if folds is None:
            models.append(m)
        else:
            if all(os.path.isdir(os.path.join(ds_dir, m, f'fold_{f}')) for f in folds):
                models.append(m)
    return models


def collect_fold_metrics(dataset, models, folds, metric='test_auc', base=None):
    """Collect a metric across models and folds → DataFrame (models × folds)."""
    rows = {}
    for m in models:
        vals = []
        for f in folds:
            summary = load_results_summary(dataset, m, f, base)
            if summary and metric in summary:
                vals.append(summary[metric])
            else:
                vals.append(np.nan)
        rows[m] = vals
    return pd.DataFrame(rows, index=[f'fold_{f}' for f in folds])


# ── Visualization ─────────────────────────────────────────────────────────────

# Model family definitions
MODEL_FAMILIES = {
    'Classical': ['irt', 'mirt', 'dina'],
    'Neural': ['neuralcdm', 'kancd', 'kscd'],
    'Graph': ['rcd', 'icdm', 'orcdf', 'disengcd', 'hypercdm'],
    'Symbolic': ['scd'],
}

FAMILY_COLORS = {
    'Classical': '#4C72B0',
    'Neural': '#DD8452',
    'Graph': '#55A868',
    'Symbolic': '#C44E52',
}

MODEL_COLORS = {}
for family, models in MODEL_FAMILIES.items():
    base_color = FAMILY_COLORS[family]
    for i, m in enumerate(models):
        # Slight variation per model within family
        MODEL_COLORS[m] = base_color


def get_model_family(model_name):
    for family, members in MODEL_FAMILIES.items():
        if model_name in members:
            return family
    return 'Other'


def setup_paper_style():
    """Configure matplotlib for publication-quality figures."""
    plt.rcParams.update({
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'font.size': 11,
        'axes.titlesize': 12,
        'axes.labelsize': 11,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 9,
        'figure.figsize': (8, 5),
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })


def save_figure(fig, name, analysis_name, formats=('pdf', 'png')):
    """Save figure to outputs/{analysis_name}/{name}.{fmt}."""
    out = output_dir(analysis_name)
    for fmt in formats:
        path = os.path.join(out, f'{name}.{fmt}')
        fig.savefig(path, bbox_inches='tight', dpi=300)
    print(f"Saved figure: {os.path.join(out, name)}.{{{','.join(formats)}}}")
    plt.close(fig)


def generate_latex_table(df, caption='', label=''):
    """Convert DataFrame to LaTeX table string."""
    latex = df.to_latex(float_format='%.4f', caption=caption, label=label)
    return latex


# ── Common argparse ───────────────────────────────────────────────────────────

def add_common_args(parser):
    """Add common arguments to an analysis script."""
    parser.add_argument('--dataset', type=str, default=None,
                        help='Single dataset name (legacy, prefer --datasets)')
    parser.add_argument('--datasets', type=str, default=None,
                        help='Comma-separated dataset names (e.g. math1,math2,assist2009)')
    parser.add_argument('--models', type=str, default=None,
                        help='Comma-separated model names (default: auto-detect). '
                             'For per-dataset model overrides, use semicolon-separated '
                             'dataset:models syntax '
                             '(e.g. "mirt,neuralcdm,icdm;math2:irt,neuralcdm,icdm")')
    parser.add_argument('--folds', type=str, default='0',
                        help='Comma-separated fold indices (default: 0)')
    parser.add_argument('--results_dir', type=str, default=None,
                        help='Base results directory (default: examples/results/). '
                             'Expected structure: {results_dir}/{dataset}/{model}/fold_{fold}/ '
                             'containing test_predictions.csv, mastery_matrix.npy, etc.')
    return parser


def parse_common_args(args):
    """Parse common arguments into usable formats.

    Returns:
        datasets: list of dataset names
        models_per_dataset: dict mapping dataset → list of model names
        folds: list of fold indices
    """
    folds = [int(f) for f in args.folds.split(',')]

    # Resolve dataset list
    if args.datasets:
        datasets = args.datasets.split(',')
    elif args.dataset:
        datasets = [args.dataset]
    else:
        datasets = ['assist2009']

    # Parse model overrides: "math2:irt,neuralcdm,icdm" style
    model_overrides = {}
    default_models = None
    if args.models:
        for part in args.models.split(';'):
            part = part.strip()
            if ':' in part:
                ds, ms = part.split(':', 1)
                model_overrides[ds] = ms.split(',')
            else:
                default_models = part.split(',')

    # Build per-dataset model lists
    models_per_dataset = {}
    for ds in datasets:
        if ds in model_overrides:
            models = model_overrides[ds]
        elif default_models:
            models = default_models
        else:
            models = get_available_models(ds, folds, args.results_dir)
        if not models:
            print(f"No model results found for dataset '{ds}'. "
                  f"Run training first or check --results_dir.")
            sys.exit(1)
        models_per_dataset[ds] = models

    for ds in datasets:
        print(f"Dataset: {ds}, Models: {models_per_dataset[ds]}, Folds: {folds}")

    return datasets, models_per_dataset, folds


# ── Dataset display names ─────────────────────────────────────────────────────

DATASET_DISPLAY = {
    'math1': 'Math1',
    'math2': 'Math2',
    'assist2009': 'ASSISTments 2009',
}


def dataset_label(ds):
    """Human-readable dataset name for plot titles."""
    return DATASET_DISPLAY.get(ds, ds)
