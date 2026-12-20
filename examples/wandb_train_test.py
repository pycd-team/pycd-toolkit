import os
import json
import torch
import pickle
import scipy as sp
import pandas as pd
import numpy as np
from argparse import Namespace
from datetime import datetime, timezone
from pycd.preprocess.utils import set_seed
from pycd.utils.logging import init_logger, get_experiment_dir, save_experiment_config
from pycd.data.dataset import CDMDataset, RCDDataset, load_question_mapping, load_q_matrix
from pycd.train.trainer import Trainer, EarlyStopping
from pycd.evaluate.metrics import accuracy, auc, rmse,doa
from torch.utils.data import DataLoader
from pycd.models.init_model import create_model
from pycd.data.utils import batch_convert_to_rcd_json
from wandb_utils import (
    init_wandb_run, log_metrics, 
    log_model, finish_run, collect_hyperparams, WandbTrainer,
    save_test_predictions
)
from math_config import MATH_MODELS


def process_common_args(args_or_dict, model_name=None):
    """
    Process common arguments and fill in default values.

    Args:
        args_or_dict: Command-line argument object or dictionary.
        model_name: Model name, used to set the default save directory.

    Returns:
        Processed argument dictionary.
    """
    if not isinstance(args_or_dict, dict):
        args_dict = vars(args_or_dict)
    else:
        args_dict = args_or_dict

    script_dir = os.path.dirname(os.path.abspath(__file__))
    proj_root = os.path.abspath(os.path.join(script_dir, '..'))

    model = model_name if model_name else args_dict.get('model', 'default')

    if 'data_dir' not in args_dict or args_dict['data_dir'] is None:
        if 'dataset' in args_dict:
            args_dict['data_dir'] = os.path.join(proj_root, 'data', args_dict['dataset'])
            args_dict['base_dir'] = os.path.join(proj_root, 'data')
        else:
            args_dict['data_dir'] = os.path.join(proj_root, 'data', 'default')
            args_dict['base_dir'] = os.path.join(proj_root, 'data', 'default')

    if 'device' not in args_dict or args_dict['device'] is None:
        args_dict['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'

    if 'save_dir' not in args_dict or args_dict['save_dir'] is None:
        args_dict['save_dir'] = os.path.join(script_dir, 'model_save', model)

    os.makedirs(args_dict['save_dir'], exist_ok=True)

    if 'seed' not in args_dict or args_dict['seed'] is None:
        args_dict['seed'] = 42

    if 'batch_size' not in args_dict:
        args_dict['batch_size'] = 256

    if 'epochs' not in args_dict:
        args_dict['epochs'] = 30

    if 'fold' not in args_dict:
        args_dict['fold'] = 0

    if model in MATH_MODELS:
        schedule = args_dict.setdefault('lr_schedule', 'val_auc')
        if schedule not in MATH_MODELS[model].schedules:
            raise ValueError(f"Invalid lr_schedule for {model}: {schedule!r}")

    if model_name == 'rcd':
        mapping_path = os.path.join(os.path.dirname(__file__), '..', 'data', args_dict['dataset'], 'id_mapping.json')
        with open(mapping_path, 'r', encoding='utf-8') as f:
            id_mapping = json.load(f)

        args_dict['exer_n'] = len(id_mapping.get("questions", {}))
        args_dict['knowledge_n'] = len(id_mapping.get("concepts", {}))
        args_dict['student_n'] = len(id_mapping.get("uid", {}))
    return args_dict

def _json_safe(params):
    """Keep only JSON-serialisable run arguments (used for params.json)."""
    safe = {}
    for k, v in params.items():
        try:
            json.dumps(v)
        except (TypeError, ValueError):
            continue
        safe[k] = v
    return safe


def main(params):
    params = process_common_args(params, params.get('model_name', None))
    if params['model_name'] not in MATH_MODELS:
        return _run(params)

    from pycd.data.embeddings import check_math_data
    check_math_data(params['data_dir'], params['model_name'])
    # Precision belongs to the individual run, including predict.py replays.
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = bool(int(params.get('tf32', 0)))
        return _run(params)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _run(params):
    created_at = datetime.now(timezone.utc).isoformat()
    # Arguments of this run, saved as params.json so predict.py can rebuild the model.
    run_args = _json_safe({k: v for k, v in params.items() if k != 'eval_ckpt'})

    # eval_ckpt (set by predict.py): skip training, load the given weights and
    # evaluate them on the test set.
    eval_ckpt = params.get('eval_ckpt')
    if eval_ckpt:
        if not os.path.isfile(eval_ckpt):
            raise FileNotFoundError(f"checkpoint not found: {eval_ckpt}")
        params['use_wandb'] = 0  # evaluation only; nothing is sent to W&B

    wandb = None
    if params.get('use_wandb', 0) == 1:
        wandb = init_wandb_run(params)

    args = Namespace(**params)
    set_seed(params['seed'])

    data_dir = params['data_dir']
    base_dir = params.get('base_dir', os.path.dirname(data_dir))
    mapping_path = os.path.join(data_dir, 'id_mapping.json')
    q_matrix_path = os.path.join(data_dir, 'q_matrix.csv')
    train_valid_csv = os.path.join(data_dir, 'train_valid.csv')
    test_csv = os.path.join(data_dir, 'test.csv')
    fold = params['fold']

    question2idx = load_question_mapping(mapping_path)
    q_matrix = load_q_matrix(q_matrix_path, None, num_exercises=len(question2idx), num_concepts=None)
    concept_count = q_matrix.shape[1]
    params["q_matrix"]=q_matrix
    params["eval_logs"]=test_csv

    df_train_valid = pd.read_csv(train_valid_csv)
    df_test = pd.read_csv(test_csv)
    user_count = max(int(df_train_valid['user_id'].max()), int(df_test['user_id'].max())) + 1

    init_logger()
    print(f"Training config: model={params['model_name']}, dataset={params['dataset']}, device={params['device']}, fold={fold}")
    if wandb:
        print(f"Wandb tracking: enabled, project={wandb.run.project}, run={wandb.run.name or wandb.run.id}")

    model_name = params['model_name']
    if model_name in MATH_MODELS or model_name in ['dina', 'irt', 'mirt', 'neuralcdm', 'kancd', 'kscd']:
        train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
        valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)
        test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)
    else:
        if params['model_name'] == 'rcd':
            batch_convert_to_rcd_json(data_dir)
            train_json = os.path.join(data_dir, 'train_valid.json')
            test_json = os.path.join(data_dir, 'test.json')
            train_ds = RCDDataset(train_json)
            valid_ds = RCDDataset(train_json) 
            test_ds = RCDDataset(test_json)

        elif params['model_name'] == 'icdm':
            from pycd.models.icdm import build_graph4CE, build_graph4SE, build_graph4SC
            import numpy as np
            np_train_df = pd.read_csv(train_valid_csv)
            np_train_df = np_train_df[np_train_df['fold'] != fold].reset_index(drop=True)
            params['np_train'] = np_train_df.values.astype(np.float64)
            params['q'] = torch.tensor(q_matrix).to(params['device'])
            params['stu_num'] = user_count
            params['prob_num'] = len(question2idx)
            params['know_num'] = concept_count
            right, wrong = build_graph4SE(params)
            graph_dict = {
                'right': right,
                'wrong': wrong,
                'Q': build_graph4CE(params),
                'I': build_graph4SC(params)
            }
            params['graph_dict'] = graph_dict
            args = Namespace(**params)
            train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
            valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)
            test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)

        elif params['model_name'] == 'disengcd':
            from pycd.models.disengcd import sparse_mx_to_torch_sparse_tensor,normalize_row,normalize_sym,crop_tensors_to_smallest_square
            import numpy as np
            params['user_n'] = user_count
            params['exer_n'] = len(question2idx)
            params['knowledge_n'] = concept_count
            print("DisenGCD: building meta multigraph structure...")
            # Imported here so that non-graph models run without DGL installed.
            from pycd.data.graph_utils import (
                construct_local_map, construct_kc_kc_graph, construct_kc_ques_graph,
                process_edge, construct_stu_ques_graph, disengcd_get_file,
            )
            train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
            valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)
            test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)
            data_txt_path = os.path.join(base_dir, params["dataset"], "data.txt")
            if os.path.exists(data_txt_path):
                construct_kc_kc_graph(params["dataset"],base_dir)
                process_edge(params["dataset"],base_dir)
                construct_kc_ques_graph(params["dataset"],base_dir)
                construct_stu_ques_graph(params["dataset"],base_dir)
                disengcd_get_file(params["dataset"],base_dir)
            else:
                print(f"Warning: file {data_txt_path} not found, skipping graph construction")

            with open(os.path.join(data_dir,'graph/edges.pkl'), "rb") as f:
                edges = pickle.load(f)
            adjs_pt = []
            for mx in edges:
                mx_tensor=mx.astype(np.float32).toarray()
                id_matrix=sp.eye(mx.shape[0], dtype=np.float32)
                mx_tesnor_reshape,id_matrix_reshape=crop_tensors_to_smallest_square(mx_tensor,id_matrix)

                adjs_pt.append(sparse_mx_to_torch_sparse_tensor(
                    normalize_row( mx_tesnor_reshape+ id_matrix_reshape)).to(params['device']))
                adjs_pt.append(
                    sparse_mx_to_torch_sparse_tensor(sp.sparse.coo_matrix(sp.eye(params["knowledge_n"]+params["exer_n"]+params["user_n"], dtype=np.float32)).tocoo()).to(params['device'])) 
                adjs_pt.append(torch.sparse.FloatTensor(size=edges[0].shape).to(params['device']))

            node_types = np.zeros((params["knowledge_n"]+params["exer_n"]+params["user_n"],), dtype=np.int32)
            print(node_types.shape)
            a = np.arange(params["knowledge_n"])                                                      
            b = np.arange(params["knowledge_n"],params["knowledge_n"]+params["exer_n"])                                                   
            c = np.arange(params["knowledge_n"]+params["exer_n"],params["user_n"] + params["exer_n"]+params["user_n"])
            node_types[a.shape[0]:a.shape[0] + b.shape[0]] = 1                       
            node_types[a.shape[0] + b.shape[0]:] = 2 
            params["node_types"]=node_types
            params["local_map"]=construct_local_map(params['dataset'],base_dir)
            params["all_map"]=adjs_pt
            args=Namespace(**params)

        elif params['model_name'] == 'orcdf':
            train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
            valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)
            test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)

        else:
            print(f"Warning: dataset handler not implemented for {params['model_name']}, using default CDMDataset")
            train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
            valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)
            test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)

    train_loader = DataLoader(train_ds, batch_size=params['batch_size'], shuffle=True)
    valid_loader = DataLoader(valid_ds, batch_size=params['batch_size'])
    test_loader = DataLoader(test_ds, batch_size=params['batch_size'])

    if params['model_name'] == 'rmcd':
        # Graph from the training split of this fold only (needs torch_geometric).
        from pycd.data.rmcd_graph import build_rmcd_graph
        print("RMCD: building heterogeneous graph from the training split...")
        args.rmcd_graph = build_rmcd_graph(
            train_ds.user_idxs, train_ds.q_idxs, q_matrix, user_count
        )

    model, model_params, optimizer = create_model(
        args,
        concept_count, 
        len(question2idx), 
        user_count
    )

    # ORCDF  build graph
    if params["model_name"] == "orcdf":
        from pycd.models.orcdf import  extract_response_array
        print("ORCDF Build Graph...")
        response_array = extract_response_array(train_ds)
        se_graph_right, se_graph_wrong = [model.extractor._create_adj_se(response_array, is_subgraph=True)[i] for i in range(2)]
        se_graph = model.extractor._create_adj_se(response_array, is_subgraph=False)

        graph_dict = {
            'right': model.extractor._final_graph(se_graph_right, q_matrix),
            'wrong': model.extractor._final_graph(se_graph_wrong, q_matrix),
            'response': response_array,
            'Q_Matrix': q_matrix.copy(),
            'flip_ratio': model.flip_ratio,
            'all': model.extractor._final_graph(se_graph, q_matrix)
        }
        model.extractor.get_graph_dict(graph_dict)
        model.extractor.get_flip_graph()
    
    if wandb:
        hyperparams = collect_hyperparams(params, model_params)
        # The agent has already set and locked the sweep parameters.
        wandb.config.update({k: v for k, v in hyperparams.items() if k not in wandb.config})
        print(f"record hyperparams to wandb: {', '.join(hyperparams.keys())}")

    if params['model_name'] == 'disengcd' or params.get('lr_schedule') == 'constant':
        scheduler = None
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=3, factor=0.5)

    early_stop = EarlyStopping(patience=5, mode='max')

    dataset_name = params['dataset']
    save_dir = params['save_dir']
    os.makedirs(save_dir, exist_ok=True)

    exp_dir = get_experiment_dir(
        save_dir,
        model_name,
        dataset_name,
        params=model_params,
        seed=params['seed']
    )
    save_experiment_config(exp_dir, model_name, dataset_name, model_params)
    with open(os.path.join(exp_dir, 'params.json'), 'w') as f:
        json.dump(run_args, f, indent=2, sort_keys=True)
    ckpt_path = os.path.join(exp_dir, 'model.pth')
    print(f"Model save to: {ckpt_path}")
    
    if params['model_name'] == 'disengcd':
        from pycd.train.trainer import Trainer4DisenGCD
        trainer = WandbTrainer(
            model=model,
            optimizer=optimizer,  # list of optimizers for DisenGCD
            scheduler=None,
            device=params['device'],
            early_stop=early_stop,
            ckpt_path=ckpt_path,
            wandb_instance=wandb,
            trainer_class=Trainer4DisenGCD
        )
    else:
        trainer = WandbTrainer(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=params['device'],
            early_stop=early_stop,
            ckpt_path=ckpt_path,
            wandb_instance=wandb
        )

    if eval_ckpt:
        # The model is built from the original run's arguments (predict.py reads
        # them from params.json or W&B); strict loading fails on any mismatch.
        print(f"Evaluation only: loading weights from {eval_ckpt}")
        state = torch.load(eval_ckpt, map_location=params['device'], weights_only=True)
        model.load_state_dict(state)
        model.to(params['device'])
        best_valid_auc = trainer.eval_epoch(valid_loader, lambda m, t, p, pa: auc(m, t, p, pa))
        best_epoch = None
        print(f"Validation AUC of loaded checkpoint (fold {fold}): {best_valid_auc:.4f}")
    else:
        best_valid_auc, best_epoch = trainer.fit(
            train_loader,
            valid_loader,
            metrics_fn=lambda m,t, p,pa: auc(m,t, p,pa),
            epochs=params['epochs'],
            extra_params=params,
            history_path=os.path.join(exp_dir, "history.jsonl"),
        )

    if not eval_ckpt and not os.path.exists(ckpt_path):
        # print(f"Warning: Model file not found at {ckpt_path}, saving current model...")
        torch.save(model.state_dict(), ckpt_path)
        print(f"Model saved to: {ckpt_path}")

    print(f"Evaluating fold {fold} on test set...")
    # One inference pass; all response metrics are computed from the same predictions.
    test_metrics = trainer.eval_epoch(test_loader, lambda m, t, p, pa: {
        'auc': auc(m, t, p, pa),
        'acc': accuracy(m, t, p, pa),
        'rmse': rmse(m, t, p, pa),
        'probabilities': p,
    })
    test_auc, test_acc, test_rmse = test_metrics['auc'], test_metrics['acc'], test_metrics['rmse']
    test_doa = doa(model, q_matrix, test_csv)

    # Test metrics are always written locally. They are sent to W&B (and printed,
    # which W&B would capture in the run logs) only with --log_test 1, so runs
    # cannot be compared by test score during tuning. select_and_report.py reads
    # this file for the runs it selects by validation AUC.
    log_test = bool(int(params.get('log_test', 0) or 0))
    test_metrics_path = os.path.join(exp_dir, 'test_metrics.json')
    with open(test_metrics_path, 'w') as f:
        json.dump({
            'fold': fold,
            'test_auc': float(test_auc),
            'test_acc': float(test_acc),
            'test_rmse': float(test_rmse),
            'test_doa': float(test_doa),
            'best_valid_auc': float(best_valid_auc) if best_valid_auc is not None else None,
            'best_epoch': best_epoch,
            'wandb_run_id': wandb.run.id if wandb else None,
            'source_ckpt': os.path.abspath(eval_ckpt or ckpt_path),
        }, f, indent=2)
    test_line = (f"Fold {fold} Test AUC: {test_auc:.4f}, Test Accuracy: {test_acc:.4f}, "
                 f"Test RMSE: {test_rmse:.4f}, Test DOA: {test_doa:.4f}")
    # W&B captures stdout into the run logs, so without --log_test the line is
    # printed only after the W&B run has finished (see the end of main).
    defer_test_print = bool(wandb) and not log_test
    if not defer_test_print:
        print(test_line)

    # Math models use the sequential CDMDataset loader. Reuse the
    # measured probabilities to preserve batch membership and rounding.
    probabilities = test_metrics['probabilities'] if model_name in MATH_MODELS else None
    save_test_predictions(test_loader, model, exp_dir, params['device'], probabilities=probabilities)

    final_results = {
        'fold': fold,
        'test_auc': test_auc,
        'test_acc': test_acc,
        'test_rmse': test_rmse,
        'test_doa': test_doa,
        'best_valid_auc': best_valid_auc,
        'best_epoch': best_epoch,
        'model_params': model_params
    }

    if wandb:
        if not os.path.exists(ckpt_path):
            torch.save(model.state_dict(), ckpt_path)
            print(f"Model saved to: {ckpt_path}")
            
        if os.path.exists(ckpt_path):
            file_size = os.path.getsize(ckpt_path)
            print(f"model file size: {file_size} bytes, save success")
        else:
            print(f"error: cannot save model file")
                
        # Where select_and_report.py finds this run's local test_metrics.json.
        wandb.run.summary['exp_dir'] = exp_dir
        wandb.run.summary['ckpt_path'] = ckpt_path
        if log_test:
            log_metrics(wandb, {
                'test_auc': test_auc,
                'test_acc': test_acc,
                'test_rmse': test_rmse,
                'test_doa': test_doa,
            })
        # Selection key for sweeps and select_and_report.py (see wandb_utils.WandbTrainer).
        wandb.run.summary['best_valid_auc'] = best_valid_auc
        wandb.run.summary['best_epoch'] = best_epoch

    if wandb:
        finish_run(wandb)

    if not eval_ckpt:
        # Publish the completion marker only after training and evaluation succeed.
        # The selector can rank every run without reading any test scores.
        path = os.path.join(exp_dir, "validation.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(dict(created_at=created_at, best_epoch=best_epoch,
                           best_valid_auc=float(best_valid_auc)), f, indent=2)
        os.replace(path + ".tmp", path)

    if defer_test_print:
        print(test_line)
        print(f"Test metrics saved to {test_metrics_path} (not sent to W&B; pass --log_test 1 to send them)")

    return final_results
