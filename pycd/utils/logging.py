# pycd/utils/logging.py
import datetime
import logging
import os


def init_logger(level: int = logging.INFO, log_file: str = None):
    """
    Initialize the global logger.
      - level: logging level, defaults to INFO
      - log_file: if not None, also write logs to this file
    """
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers
    )

def get_experiment_dir(base_dir, model_name, dataset_name, params=None, seed=None):
    """
    Generate an experiment directory path. Parameters are sorted alphabetically; fold is placed last.

    Format: {model_name}_{dataset_name}_{sorted_param_values}_{fold}_{seed}_{timestamp}

    Args:
        base_dir: base directory
        model_name: model name
        dataset_name: dataset name
        params: dict of all parameters to record in the path
        seed: random seed

    Returns:
        str: experiment directory path
    """
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')

    dirname = f"{model_name}_{dataset_name}"

    if params:
        # Skip these standard params from the path
        skip_params = {'device', 'save_dir', 'data_dir', 'base_dir'}

        values = []
        fold_value = None

        # Sort params alphabetically (excluding fold and skip_params)
        sorted_params = sorted([k for k in params.keys() if k not in skip_params and k != 'fold'])

        for param_name in sorted_params:
            v = params[param_name]

            if isinstance(v, (tuple, list)):
                # Join tuples/lists with '-'
                values.append('-'.join(map(str, v)))
            elif isinstance(v, float):
                if v < 0.001:
                    values.append(f"{v:.0e}")  # scientific notation
                else:
                    values.append(str(v))
            else:
                values.append(str(v))

        # Handle fold (append last)
        if 'fold' in params:
            fold_value = params['fold']

        if values:
            dirname += "_" + "_".join(values)

        if fold_value is not None:
            dirname += f"_{fold_value}"

    if seed is not None:
        dirname += f"_{seed}"

    dirname += f"_{timestamp}"

    # Repeated or concurrent runs can start in the same second.
    suffix = 0
    while True:
        exp_dir = os.path.join(base_dir, dirname if not suffix else f"{dirname}_{suffix}")
        try:
            os.makedirs(exp_dir)
            return exp_dir
        except FileExistsError:
            suffix += 1
    
def save_experiment_config(exp_dir, model_name, dataset_name, model_params):
    """
    Save experiment configuration to a file.

    Args:
        exp_dir: experiment directory path
        model_name: model name
        dataset_name: dataset name
        model_params: model parameter dict
    """
    config_path = os.path.join(exp_dir, 'config.txt')
    with open(config_path, 'w') as f:
        f.write("Experiment Configuration:\n")
        f.write(f"Model: {model_name}\n")
        f.write(f"Dataset: {dataset_name}\n")
        for k, v in model_params.items():
            f.write(f"{k}: {v}\n")
