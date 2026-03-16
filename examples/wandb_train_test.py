import os
import json
import torch
import pickle
import scipy as sp
import pandas as pd
import numpy as np
from argparse import Namespace
from pycd.preprocess.utils import set_seed
from pycd.utils.logging import init_logger, get_experiment_dir, save_experiment_config
from data.dataset import CDMDataset, RCDDataset, load_question_mapping, load_q_matrix
from pycd.train.trainer import Trainer, EarlyStopping
from pycd.evaluate.metrics import accuracy, auc, rmse,doa
from torch.utils.data import DataLoader
from pycd.models.init_model import create_model
from data.utils import batch_convert_to_rcd_json
from wandb_utils import (
    init_wandb_run, log_metrics, 
    log_model, finish_run, collect_hyperparams, WandbTrainer,
    save_test_predictions, cleanup_experiment_dir
)
from data.graph_utils import construct_local_map,construct_kc_kc_graph,construct_kc_ques_graph,process_edge,construct_stu_ques_graph,disengcd_get_file
import inspect
import time


def save_analysis_artifacts(model, q_matrix, params, exp_dir, test_auc, test_acc, test_rmse, test_doa, best_epoch):
    """Save analysis artifacts for downstream insight scripts."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(
        script_dir, 'results', params['dataset'],
        params['model_name'], f"fold_{params['fold']}"
    )
    os.makedirs(results_dir, exist_ok=True)

    # 1. Save mastery matrix
    try:
        sig = inspect.signature(model.get_all_knowledge_emb)
        if 'q_matrix' in sig.parameters:
            mastery = model.get_all_knowledge_emb(q_matrix=q_matrix)
        else:
            mastery = model.get_all_knowledge_emb()
        if mastery is not None:
            if torch.is_tensor(mastery):
                mastery = mastery.detach().cpu().numpy()
            np.save(os.path.join(results_dir, 'mastery_matrix.npy'), mastery)
            print(f"Saved mastery matrix {mastery.shape} to {results_dir}")
    except Exception as e:
        print(f"Warning: could not save mastery matrix: {e}")

    # 2. Copy test predictions
    src_pred = os.path.join(exp_dir, 'test_predictions.txt')
    dst_pred = os.path.join(results_dir, 'test_predictions.csv')
    if os.path.exists(src_pred):
        import shutil
        shutil.copy2(src_pred, dst_pred)

    # 3. Save results summary
    summary = {
        'model_name': params['model_name'],
        'dataset': params['dataset'],
        'fold': params['fold'],
        'seed': params.get('seed', 42),
        'test_auc': float(test_auc),
        'test_acc': float(test_acc),
        'test_rmse': float(test_rmse),
        'test_doa': float(test_doa),
        'best_epoch': int(best_epoch),
        'num_params': sum(p.numel() for p in model.parameters()),
    }
    with open(os.path.join(results_dir, 'results_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Analysis artifacts saved to {results_dir}")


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

    if model_name == 'rcd':
        mapping_path = os.path.join(os.path.dirname(__file__), '..', 'data', args_dict['dataset'], 'id_mapping.json')
        with open(mapping_path, 'r', encoding='utf-8') as f:
            id_mapping = json.load(f)

        args_dict['exer_n'] = len(id_mapping.get("questions", {}))
        args_dict['knowledge_n'] = len(id_mapping.get("concepts", {}))
        args_dict['student_n'] = len(id_mapping.get("uid", {}))
    return args_dict

def main(params):
    params = process_common_args(params, params.get('model_name', None))

    wandb = None
    if params.get('use_wandb', 0) == 1:
        wandb = init_wandb_run(params)

    args = Namespace(**params)
    set_seed(params['seed'])

    data_dir = params['data_dir']
    base_dir = params['base_dir']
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
        print(f"Wandb tracking: enabled, project={wandb.run.project}, run={wandb.run.name}")

    if params['model_name'] in ['dina', 'irt', 'mirt', 'neuralcdm', 'kancd', 'kscd']:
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

        elif params['model_name'] in ['icdm', 'scd']:

            if params['model_name'] == 'icdm':
                from pycd.models.icdm import build_graph4CE, build_graph4SE, build_graph4SC
                import numpy as np
                np_train =  pd.read_csv(train_valid_csv)
                np_train = np_train[np_train['fold'] != fold].reset_index(drop=True)
                params['np_train'] = np_train.values.astype(np.float64)
                np_val =  pd.read_csv(train_valid_csv)
                np_val = np_val[np_val['fold'] == fold].reset_index(drop=True)
                params['np_val'] = np_val.values.astype(np.float64)
                np_test =  pd.read_csv(test_csv)
                params['np_test'] = np_test.values.astype(np.float64)
                params['q'] =  torch.tensor(q_matrix).to(params['device'])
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
                model, model_params, optimizer = create_model(args, concept_count, len(question2idx), user_count)
                
                exp_dir = get_experiment_dir(params['save_dir'], params['model_name'], params['dataset'], params=model_params, seed=params['seed'])
                save_experiment_config(exp_dir, params['model_name'], params['dataset'], model_params)
                ckpt_path = os.path.join(exp_dir, 'model.pth')

                # Returns test set results; validation results are only printed
                test_auc, test_accuracy, test_rmse, test_f1, test_doa, _, best_metric, best_epoch = model.train(params['np_train'], params['np_val'], 
                                                                                                                        params['np_test'], q=params['q'], 
                                                                                                                        batch_size=params['batch_size'], 
                                                                                                                        exp_dir=exp_dir, wandb_instance=wandb, 
                                                                                                                        epoch=params['epochs'], lr=params['lr'])
                # ICDM train() now writes test_predictions.txt to exp_dir; copy to results/ for analysis scripts
                save_analysis_artifacts(model, q_matrix, params, exp_dir, test_auc, test_accuracy, test_rmse, test_doa, best_epoch)
                results = standardization(wandb, exp_dir, model_params, params, test_auc, test_accuracy, ckpt_path, best_metric, best_epoch, rmse_=test_rmse, f1_=test_f1, doa_=test_doa)

            elif params['model_name'] == 'scd':
                train_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
                valid_ds = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)
                test_ds = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)
                params['train_size'] = len(train_ds)
                params['train_loader'] = DataLoader(train_ds, batch_size=params['batch_size'], shuffle=True)
                params['valid_loader'] = DataLoader(valid_ds, batch_size=params['batch_size'])
                params['test_loader'] = DataLoader(test_ds, batch_size=params['batch_size'])
                params['q_matrix'] = q_matrix

                args = Namespace(**params)
                model, model_params, optimizer = create_model(args, concept_count, len(question2idx), user_count)
                
                exp_dir = get_experiment_dir(params['save_dir'], params['model_name'], params['dataset'], params=model_params, seed=params['seed'])
                save_experiment_config(exp_dir, params['model_name'], params['dataset'], model_params)
                ckpt_path = os.path.join(exp_dir, 'model.pth')

                test_auc, test_accuracy, test_f1, _, best_metric, best_epoch = model.train(epochs=params['interaction_epochs'], nn_epochs=params['parameter_epochs'], 
                                                                                                   dir=exp_dir, lr=params['lr'], population_size=params['population_size'], 
                                                                                                   ngen=params['ngen'], cxpb=params['cxpb'], mutpb=params['mutpb'], wandb_instance=wandb)
                
                results = standardization(wandb, exp_dir, model_params, params, test_auc, test_accuracy, ckpt_path, best_metric, best_epoch, f1_=test_f1)
            
            else:
                results = None

            return results
        
        elif params['model_name'] == 'hypercdm':
            print("HyperCDM: building hypergraph structure...")
            from pycd.models.hypercdm import HyperCDM, extract_response_logs, build_r_matrix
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

    model, model_params, optimizer = create_model(
        args, 
        concept_count, 
        len(question2idx), 
        user_count
    )

    #hypercdm build graph
    if params['model_name'] == 'hypercdm':
        response_logs = extract_response_logs(train_ds)
        r_matrix = build_r_matrix(train_ds, user_count, len(question2idx))
        model.hyper_build(response_logs, q_matrix, r_matrix)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0005)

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
        from wandb_utils import collect_hyperparams
        hyperparams = collect_hyperparams(params, model_params)
        wandb.config.update(hyperparams)
        print(f"record hyperparams to wandb: {', '.join(hyperparams.keys())}")

    if params['model_name'] == 'disengcd':
        # DisenGCD does not use a scheduler
        scheduler = None
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', patience=3, factor=0.5)

    early_stop = EarlyStopping(patience=5, mode='max')

    model_name = params['model_name']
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

    best_valid_auc, best_epoch = trainer.fit(
        train_loader,
        valid_loader,
        metrics_fn=lambda m,t, p,pa: auc(m,t, p,pa),
        epochs=params['epochs'],
        extra_params=params,
    )

    if not os.path.exists(ckpt_path):
        # print(f"Warning: Model file not found at {ckpt_path}, saving current model...")
        torch.save(model.state_dict(), ckpt_path)
        print(f"Model saved to: {ckpt_path}")

    print(f"Evaluating fold {fold} on test set...")
    test_auc = trainer.eval_epoch(test_loader, lambda m,t, p,pa: auc(m,t, p,pa))
    test_acc = trainer.eval_epoch(test_loader, lambda m,t, p,pa: accuracy(m,t, p,pa))
    test_rmse = trainer.eval_epoch(test_loader, lambda m,t, p,pa: rmse(m,t, p,pa))
    test_doa = doa(model, q_matrix, test_csv)

    print(f"Fold {fold} Test AUC: {test_auc:.4f}, Test Accuracy: {test_acc:.4f}, Test RMSE: {test_rmse:.4f}, Test DOA: {test_doa:.4f}")

    save_test_predictions(test_loader, model, exp_dir, params['device'])

    # Save analysis artifacts (mastery matrix, results summary)
    save_analysis_artifacts(model, q_matrix, params, exp_dir, test_auc, test_acc, test_rmse, test_doa, best_epoch)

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
                
        log_metrics(wandb, {
            'test_auc': test_auc,
            'test_acc': test_acc,
            'test_rmse': test_rmse,
            'test_doa': test_doa,
            'ckpt_path': ckpt_path
        })

    cleanup_experiment_dir(exp_dir)

    if wandb:
        finish_run(wandb)

    return final_results

def standardization(wandb, exp_dir, model_params, params, auc_, accuracy_, ckpt_path, best_metric, best_epoch, rmse_=None, f1_=None, doa_=None):
    """Standardize results for models with custom training loops (ICDM, SCD)."""
    fold = params['fold']
    if wandb:
        from wandb_utils import collect_hyperparams
        hyperparams = collect_hyperparams(params, model_params)
        wandb.config.update(hyperparams)
        print(f"Logged hyperparams to wandb: {', '.join(hyperparams.keys())}")

    print(f"Evaluating fold {fold} on test set...")

    if params['model_name'] =='scd':
        print(f"Fold {fold} Test AUC: {auc_:.4f}, Test Accuracy: {accuracy_:.4f}, Test F1: {f1_:.4f}")

    if params['model_name'] =='icdm':
        print(f"Fold {fold} Test AUC: {auc_:.4f}, Test Accuracy: {accuracy_:.4f}, Test RMSE: {rmse_:.4f}, Test F1: {f1_:.4f}, Test Doa: {doa_:.4f}")
    
    results = {
        'fold': fold,
        'test_auc': auc_,
        'test_acc': accuracy_,
        'test_rmse': rmse_,
        'test_f1': f1_,
        'test_doa': doa_,
        'best_valid_auc': best_metric,
        'best_epoch': best_epoch,
        'model_params': model_params
    }

    if wandb:
        if not os.path.exists(ckpt_path):
            print(f"error: cannot save model file")
            return None
        else:
            file_size = os.path.getsize(ckpt_path)
            print(f"model file size: {file_size} bytes, save success")
            
        log_metrics(wandb, {
            'test_auc': auc_,
            'test_acc': accuracy_,
            'test_rmse': rmse_,
            'test_f1': f1_,
            'test_doa': doa_,
            'ckpt_path': ckpt_path
        })
    cleanup_experiment_dir(exp_dir)
    
    if wandb:
        finish_run(wandb)

    return results