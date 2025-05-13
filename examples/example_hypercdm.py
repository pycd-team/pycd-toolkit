import json
import os
import numpy as np
import torch
from torch.utils.data import DataLoader

from data import load_q_matrix, load_question_mapping, CDMDataset
from pycd.evaluate import auc, accuracy, rmse
from pycd.models.hypercdm import HyperCDM, extract_response_logs, build_r_matrix
from pycd.train.trainer import EarlyStopping, Trainer


# from pycd.models.hypercdm import HyperCDM, ResponseLogs
#
# response_logs = ResponseLogs("data/math1")
# config = response_logs.config
# cdm = HyperCDM(int(config["student_num"]), int(config["exercise_num"]), int(config["knowledge_num"]), 512, 16, 5, device="cuda")
# cdm.hyper_build(response_logs)
# cdm.train(response_logs.transform(choice="train", batch_size=64),
#           response_logs.transform(choice="test", batch_size=64),
#           q_matrix=response_logs.q_matrix,
#           r_matrix=response_logs.get_r_matrix(choice="test"),
#           epoch=5)


def main():
    dataset = 'math1'
    base_dir = os.path.join('data', dataset)

    mapping_path = os.path.join(base_dir, 'id_mapping.json')
    q_matrix_path = os.path.join(base_dir, 'q_matrix.csv')
    train_valid_csv = os.path.join(base_dir, 'train_valid.csv')
    test_csv = os.path.join(base_dir, 'test.csv')

    question2idx = load_question_mapping(mapping_path)
    q_matrix = load_q_matrix(q_matrix_path, None, num_exercises=len(question2idx), num_concepts=None)
    concept_count = q_matrix.shape[1]
    batch_size = 64

    test_set = CDMDataset(test_csv, question2idx, q_matrix, is_test=True)
    test_loader = DataLoader(test_set, batch_size=batch_size)

    auc_list, acc_list = [], []

    for fold in range(5):
        print(f"\n===== Fold {fold}/5 =====")
        train_set = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='train', fold=fold)
        valid_set = CDMDataset(train_valid_csv, question2idx, q_matrix, fold_mode='valid', fold=fold)

        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
        valid_loader = DataLoader(valid_set, batch_size=batch_size)

        num_users = max([d[0].item() for d in train_set]) + 1
        num_exers = max([d[1].item() for d in train_set]) + 1
        num_kcs = train_set.q_matrix.shape[1]

        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        model = HyperCDM(
            student_num=num_users,
            exercise_num=num_exers,
            knowledge_num=num_kcs,
            feature_dim=512,
            emb_dim=16,
            layers=5,
            device=device
        )

        response_logs = extract_response_logs(train_set)
        r_matrix = build_r_matrix(train_set, num_users, num_exers)
        model.hyper_build(response_logs, q_matrix, r_matrix)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)
        early_stop = EarlyStopping(patience=5, mode='max')

        save_dir = os.path.join('model_save', 'hypercdm')
        os.makedirs(save_dir, exist_ok=True)
        ckpt_path = os.path.join(save_dir, f'fold{fold + 1}_best_model.pth')

        trainer = Trainer(model, optimizer, scheduler, device, early_stop, ckpt_path)

        trainer.fit(train_loader, valid_loader, metrics_fn=lambda t, p: auc(t, p), epochs=2)

        test_auc = trainer.eval_epoch(test_loader, lambda t, p: auc(t, p))
        test_acc = trainer.eval_epoch(test_loader, lambda t, p: accuracy(t, p))
        test_rmse = trainer.eval_epoch(test_loader, lambda t, p: rmse(t, p))
        print(f"[Fold {fold + 1}] Test AUC: {test_auc:.4f} | Accuracy: {test_acc:.4f} | RMSE: {test_rmse:.4f}  ")

        auc_list.append(test_auc)
        acc_list.append(test_acc)


    print("\n===== Cross-validation Results =====")
    print(f"Avg AUC: {np.mean(auc_list):.4f}")
    print(f"Avg Accuracy: {np.mean(acc_list):.4f}")