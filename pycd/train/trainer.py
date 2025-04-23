import torch
from tqdm import tqdm

class EarlyStopping:
    """
    Early stops the training if validation metric doesn't improve after a given patience.
    """
    def __init__(self, patience=5, mode='max', min_delta=0.0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best = None
        self.num_bad_epochs = 0

    def step(self, metric):
        """
        Returns True if training should stop.
        """
        if self.best is None:
            self.best = metric
            return False

        improve = False
        if self.mode == 'max' and metric > self.best + self.min_delta:
            improve = True
        elif self.mode == 'min' and metric < self.best - self.min_delta:
            improve = True

        if improve:
            self.best = metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        return self.num_bad_epochs >= self.patience

class Trainer:
    """
    通用训练器：负责训练、验证/测试循环；支持早停、学习率调度与模型 checkpoint。
    """
    def __init__(
        self,
        model,
        optimizer,
        scheduler=None,
        device='cpu',
        early_stop: EarlyStopping = None,
        ckpt_path: str = None
    ):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.early_stop = early_stop
        self.ckpt_path = ckpt_path

    def train_epoch(self, dataloader):
        self.model.train()
        losses = []
        for batch in tqdm(dataloader, desc='Train'):
            stu, exer, qv, label = [x.to(self.device) for x in batch]
            pred = self.model(stu, exer, qv)
            loss = self.model.loss(pred, label)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            losses.append(loss.item())
        # 学习率调度（在每个 epoch 之后执行一次，具体使用方式由调度器决定）
        if self.scheduler:
            try:
                # 对于基于指标的调度器，如 ReduceLROnPlateau
                self.scheduler.step(sum(losses) / len(losses))
            except TypeError:
                # 对于常规调度器
                self.scheduler.step()
        return sum(losses) / len(losses)

    def eval_epoch(self, dataloader, metrics_fn):
        """
        在验证/测试集上评估，返回 metrics_fn 计算的结果。
        metrics_fn(trues, preds) 应返回单个指标或字典。
        """
        self.model.eval()
        preds, trues = [], []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc='Eval'):
                stu, exer, qv, label = [x.to(self.device) for x in batch]
                pred = self.model.predict(stu, exer, qv)
                preds.extend(pred.cpu().tolist())
                trues.extend(label.cpu().tolist())
        return metrics_fn(trues, preds)

    def fit(
        self,
        train_loader,
        val_loader,
        metrics_fn,
        epochs: int = 10
    ):
        """
        完整的训练-验证流程，支持早停、学习率调度与模型 checkpoint。
        """
        best_metric = None
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_metric = self.eval_epoch(val_loader, metrics_fn)
            print(f"[Epoch {epoch}] Train Loss: {train_loss:.4f}, Val Metric: {val_metric}")

            # 保存最优模型
            if self.ckpt_path is not None:
                if best_metric is None or val_metric > best_metric:
                    best_metric = val_metric
                    torch.save(self.model.state_dict(), self.ckpt_path)
                    print(f"  → Saved best model to {self.ckpt_path}")

            # 早停判断
            if self.early_stop is not None:
                if self.early_stop.step(val_metric):
                    print(f"  → Early stopping at epoch {epoch}")
                    break

        # 训练结束后，加载最优参数
        if self.ckpt_path is not None:
            self.model.load_state_dict(torch.load(self.ckpt_path))