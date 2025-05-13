# PYCD/example_rcd.py
import os
import sys
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from pycd.models.rcd import RCD
from pycd.train.trainer import Trainer, EarlyStopping
from pycd.evaluate.metrics import accuracy, auc
from data.dataset import RCDDataset
from data.graph_utils import load_rcd_graphs
from data.utils import batch_convert_all_splits


def main():
    # 数据集名称与路径
    dataset = 'assist2009'
    data_dir = os.path.join('data', dataset)

    # 自动转换 train.csv → train_set.json 等
    print("[Preprocessing] Checking for JSON split files...")
    batch_convert_all_splits(data_dir)

    # 图结构加载（如无则自动生成）
    ue_edge_index,eu_edge_index, ek_edge_index,ke_edge_index, kk_edge_index,kk_undirected_edge_index= load_rcd_graphs(
        dataset_dir=data_dir
    )


    # 训练/验证/测试数据加载
    train_set = RCDDataset(os.path.join(data_dir, 'train_set.json'))
    valid_set = RCDDataset(os.path.join(data_dir, 'valid_set.json'))
    test_set  = RCDDataset(os.path.join(data_dir, 'test_set.json'))

    train_loader = DataLoader(train_set, batch_size=256, shuffle=True)
    valid_loader = DataLoader(valid_set, batch_size=256)
    test_loader  = DataLoader(test_set,  batch_size=256)

    # 获取 ID 总数（假设 user_id / exer_id 是从 0 开始的连续整数）
    num_users = max([d[0].item() for d in train_set])+4
    num_exers = max([d[1].item() for d in train_set])+4
    num_kcs = int(kk_edge_index.max().item())+4

    # 模型初始化
    model = RCD(num_users, num_exers, num_kcs, hidden_dim=64)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    # 将图搬到 device 上
    ue_edge_index = ue_edge_index.to(device)
    eu_edge_index = eu_edge_index.to(device)
    ek_edge_index = ek_edge_index.to(device)
    ke_edge_index = ke_edge_index.to(device)
    kk_edge_index = kk_edge_index.to(device)
    kk_undirected_edge_index = kk_undirected_edge_index.to(device)

    # 优化器、调度器、早停
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)
    early_stop = EarlyStopping(patience=5, mode='max')

    # 保存路径
    model_name = 'rcd'
    save_dir = os.path.join('model_save', model_name)
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, 'best_model.pth')

    # 训练器初始化
    trainer = Trainer(model, optimizer, scheduler, device, early_stop, ckpt_path)

    # 启动训练
    trainer.fit(
        train_loader,
        valid_loader,
        metrics_fn=lambda t, p: auc(t, p),
        epochs=20,
        extra_inputs=(ue_edge_index, eu_edge_index, ek_edge_index, ke_edge_index, kk_edge_index, kk_undirected_edge_index)
    )

    # 测试评估
    test_auc = trainer.eval_epoch(test_loader, lambda t, p: auc(t, p),
                                  extra_inputs=(ue_edge_index, ek_edge_index, kk_edge_index))
    test_acc = trainer.eval_epoch(test_loader, lambda t, p: accuracy(t, p),
                                  extra_inputs=(ue_edge_index, ek_edge_index, kk_edge_index))
    print(f"[Test] AUC: {test_auc:.4f} | Accuracy: {test_acc:.4f}")


if __name__ == '__main__':
    main()

