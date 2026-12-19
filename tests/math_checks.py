"""Shared pytest checks for models trained from fixed-split CSVs."""

import csv
from unittest.mock import Mock

import pytest
import torch


class MathModelChecks:
    """Subclasses supply a model name, parameter row and expected CSV policy."""

    @pytest.fixture
    def params(self):
        return dict(
            dataset="Grade3", fold=0, seed=42, lr=0.001, epochs=1,
            batch_size=4, emb_dim=4, tf32=0, **self.options
        )

    def test_offline_pipeline_and_predict(self, inputs, tmp_path, params, monkeypatch):
        import predict
        import wandb_train_test

        monkeypatch.setattr(wandb_train_test, "init_wandb_run", lambda _: pytest.fail("offline run"))
        before = torch.backends.cuda.matmul.allow_tf32
        params = dict(
            params,
            model_name=self.model_name,
            data_dir=str(inputs),
            device="cpu",
            save_dir=str(tmp_path / "train"),
            use_wandb=0,
        )
        params["tf32"] = int(not before)
        metrics = wandb_train_test.main(params)
        assert torch.backends.cuda.matmul.allow_tf32 == before
        assert metrics["best_epoch"] == 1
        run = next((tmp_path / "train").iterdir())
        with (run / "test_predictions.txt").open() as stream:
            rows = list(csv.DictReader(stream))
        assert [int(row["user_id"]) for row in rows] == [0, 1, 0, 1]
        assert [int(row["question_id"]) for row in rows] == [0, 0, 1, 1]
        errors = [float(row["predict_proba"]) - float(row["correct"]) for row in rows]
        assert (sum(x * x for x in errors) / len(rows)) ** 0.5 == pytest.approx(
            metrics["test_rmse"], abs=1e-14
        )
        args, path = predict.load_run_args(str(run))
        assert args["lr_schedule"] == params.get("lr_schedule", "val_auc")
        replay = predict.build_params(args, path, "cpu", str(tmp_path / "eval"))
        replay["data_dir"] = str(inputs)
        restored = wandb_train_test.main(replay)
        for metric in ("test_auc", "test_acc", "test_rmse", "test_doa"):
            assert restored[metric] == pytest.approx(metrics[metric])
        assert restored["best_epoch"] is None
        assert torch.backends.cuda.matmul.allow_tf32 == before

    def test_learning_rate_on_validation_plateau(self, inputs, tmp_path, params, monkeypatch, plateau_test):
        import wandb_train_test
        from wandb_utils import Trainer

        schedule, last_lr = plateau_test
        rates = []
        train_epoch = Trainer.train_epoch

        def record_rate(trainer, *args, **kwargs):
            assert (trainer.scheduler is None) == (schedule == "constant")
            rates.append(trainer.optimizer.param_groups[0]["lr"])
            return train_epoch(trainer, *args, **kwargs)

        monkeypatch.setattr(Trainer, "train_epoch", record_rate)
        monkeypatch.setattr(wandb_train_test, "auc", lambda *args, **kwargs: 0.72)
        params = dict(
            params,
            model_name=self.model_name,
            data_dir=str(inputs),
            device="cpu",
            save_dir=str(tmp_path / "train"),
            use_wandb=0,
            epochs=10,
            lr_schedule=schedule,
        )
        metrics = wandb_train_test.main(params)
        # Epoch 1 wins. Plateau reduces the LR after epoch 5 and early stopping fires at 6.
        assert rates == [params["lr"]] * 5 + [last_lr]
        assert metrics["best_epoch"] == 1

    def test_csv_only_reads_hyperparameters(self, inputs, params):
        from reproduce_math import read_configs

        path = inputs / "params.csv"
        params.setdefault("lr_schedule", self.csv_schedule)
        row = dict(params, eval_ckpt="ignore.pth", test_auc=1, use_wandb=1)
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            writer.writeheader()
            writer.writerow(row)
        assert read_configs(path, self.model_name, "Grade3", 0) == [dict(params, model_name=self.model_name)]
        with pytest.raises(ValueError, match="Missing"):
            read_configs(path, self.model_name, "Grade3")
        with path.open("a", newline="") as stream:
            csv.DictWriter(stream, fieldnames=row).writerow(row)
        with pytest.raises(ValueError, match="duplicate"):
            read_configs(path, self.model_name, "Grade3")

    @pytest.mark.parametrize("policy", ["omitted", "val_auc", "explicit"])
    def test_csv_lr_schedule(self, inputs, params, policy):
        from reproduce_math import read_configs

        expected = "val_auc" if policy == "val_auc" else self.csv_schedule
        path = inputs / f"{self.model_name}.csv"
        row = dict(params)
        row.pop("lr_schedule", None)
        if policy != "omitted":
            row["lr_schedule"] = expected
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            writer.writeheader()
            writer.writerow(row)
        [params] = read_configs(path, self.model_name, "Grade3", 0)
        assert params["lr_schedule"] == expected
        assert params["lr"] == row["lr"]

    @pytest.mark.parametrize(
        "flag,value", [("tf32", 2), ("lr_schedule", None), ("lr_schedule", "invalid")]
    )
    def test_csv_rejects_invalid_setting(self, inputs, params, flag, value):
        from reproduce_math import read_configs

        path = inputs / "params.csv"
        row = dict(params)
        row[flag] = self.invalid_schedule if value is None else value
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            writer.writeheader()
            writer.writerow(row)
        with pytest.raises(ValueError, match=flag):
            read_configs(path, self.model_name, "Grade3", 0)

    def test_preflight_does_not_start_wandb(self, inputs, monkeypatch):
        import wandb_train_test

        (inputs / f"{self.model_name}_embeddings.npz").unlink()
        tracker = Mock()
        monkeypatch.setattr(wandb_train_test, "init_wandb_run", tracker)
        with pytest.raises(FileNotFoundError, match="Grade3.zip"):
            wandb_train_test.main(
                dict(
                    data_dir=str(inputs),
                    save_dir=str(inputs),
                    model_name=self.model_name,
                    dataset="Grade3",
                    use_wandb=1,
                )
            )
        tracker.assert_not_called()
