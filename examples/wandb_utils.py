import os
import json
import uuid
import torch
import pandas as pd
from pycd.train.trainer import Trainer


def add_tracking_args(parser):
    """All example scripts save local records. Tracking is opt-in."""
    parser.add_argument("--use_wandb", type=int, choices=(0, 1), default=0,
                        help="Set to 1 to also track this run in W&B (default: local only).")
    parser.add_argument("--log_test", type=int, choices=(0, 1), default=0,
                        help="Set to 1 to send test metrics to W&B. Keep 0 while tuning.")


def require_wandb():
    """Keep the SDK optional until a user asks for tracking or sweeps."""
    try:
        import wandb
    except ModuleNotFoundError as exc:
        if exc.name != "wandb":
            raise
        wandb = None
    # A local wandb/ output directory can also be imported as a namespace.
    if not hasattr(wandb, "init"):
        raise ImportError(
            'Install W&B with python -m pip install -e ".[wandb]" from the '
            'repository root or train locally with --use_wandb 0.'
        )
    return wandb


def init_wandb_run(params):
    """Use the sweep's project for agents and allow a standalone project override."""
    if params.get("use_wandb") != 1:
        return None

    wandb = require_wandb()
    kwargs = {}
    if not os.getenv("WANDB_SWEEP_ID"):
        kwargs["project"] = (
            params.get("project_name")
            or os.getenv("WANDB_PROJECT")
            or f"pycd-{params.get('model_name', 'model')}"
        )
    if params.get("run_name"):
        kwargs["name"] = params["run_name"]
    wandb.init(**kwargs)
    return wandb


def log_metrics(wandb_instance, metrics):
    """Log metrics to wandb (if enabled)."""
    if wandb_instance:
        wandb_instance.log(metrics)

def log_model(wandb_instance, model_path, model=None, aliases=None):
    """Save model to wandb (if enabled)."""
    if wandb_instance:
        try:
            import os
            if not os.path.exists(model_path):
                print(f"warning: model file not found: {model_path}")
                # Try to find another model file in the same directory
                model_dir = os.path.dirname(model_path)
                model_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')]

                if model_files:
                    alt_path = os.path.join(model_dir, model_files[0])
                    print(f"find alternative model file: {alt_path}")
                    model_path = alt_path
                elif model is not None:
                    # If model object is provided, try to save it
                    print(f"try to save model to: {model_path}")
                    try:
                        torch.save(model.state_dict(), model_path)
                        if os.path.exists(model_path):
                            print(f"model saved successfully: {model_path}")
                        else:
                            print(f"error: cannot save model: {model_path}")
                            return
                    except Exception as save_e:
                        print(f"error: cannot save model: {save_e}")
                        return
                else:
                    print(f"cannot save model: file not found and no model object provided")
                    return
            
            # Verify file exists and is valid
            if os.path.exists(model_path) and os.path.isfile(model_path):
                file_size = os.path.getsize(model_path)
                if file_size == 0:
                    print(f"warning: model file size is 0: {model_path}")
                    return
                    
                print(f"Save model to wandb: {model_path} (size: {file_size} bytes)")
                artifact = wandb_instance.Artifact(
                    name=f"model-{wandb_instance.run.id}", 
                    type="model",
                    description="trained model checkpoint")
                artifact.add_file(model_path)
                wandb_instance.log_artifact(artifact, aliases=aliases)
            else:
                print(f"warning: model file not found or not a valid file: {model_path}")
        except Exception as e:
            print(f"warning: cannot save model to wandb: {e}")
            
def finish_run(wandb_instance):
    """Finish a wandb run (if enabled)."""
    if wandb_instance:
        wandb_instance.finish()

def _is_wandb_compatible(value):
    """
    Check if a value is compatible with wandb (only basic Python types allowed).
    """
    if isinstance(value, (str, int, float, bool)):
        return True
    elif isinstance(value, (list, tuple)):
        # All elements must be basic types
        return all(_is_wandb_compatible(item) for item in value)
    elif isinstance(value, dict):
        # All keys and values must be basic types
        return all(isinstance(k, str) and _is_wandb_compatible(v) for k, v in value.items())
    else:
        # Reject complex objects (tensors, models, graphs, etc.)
        return False

def collect_hyperparams(params, model_params):
    """
    Collect only basic-type hyperparameters, skipping complex objects.

    Args:
        params: full parameter dict
        model_params: model-specific parameter dict

    Returns:
        hyperparams: dict containing only basic-type hyperparameters
    """
    hyperparams = {}

    # Add basic training info
    basic_info = ['dataset', 'fold', 'seed', 'model_name']
    for key in basic_info:
        if key in params and _is_wandb_compatible(params[key]):
            hyperparams[key] = params[key]

    # Add training hyperparameters (basic types only)
    train_params = ['lr', 'batch_size', 'epochs', 'hidden_dims1', 'hidden_dims2',
                   'dropout1', 'dropout2', 'emb_dim', 'latent_dim', 'feature_dim',
                   'layers', 'n_hid', 'weight_decay', 'alr', 'ratio', 'k',
                   'lam_seq', 'lam_res']

    # Collect basic-type params from params dict
    for key, value in params.items():
        if key in train_params and _is_wandb_compatible(value):
            hyperparams[key] = value

    # Collect basic-type params from model_params dict
    for key, value in model_params.items():
        if key not in hyperparams and _is_wandb_compatible(value):
            hyperparams[key] = value

    return hyperparams



def save_test_predictions(test_loader, model, exp_dir, device='cuda', probabilities=None):
    """
    Save test set predictions to test_predictions.txt.

    Args:
        test_loader: test set data loader
        model: trained model
        exp_dir: experiment directory
        device: device
        probabilities: optional probabilities in sequential CDMDataset order
    """
    if probabilities is not None:
        dataset = test_loader.dataset
        return _write_test_predictions(exp_dir, {
            'user_id': dataset.user_idxs,
            'question_id': dataset.q_idxs,
            'correct': dataset.labels,
            'predict_correct': [int(p >= 0.5) for p in probabilities],
            'predict_proba': probabilities,
        })

    model.eval()
    predictions = []

    with torch.no_grad():
        for batch in test_loader:
            # Handle input based on batch format
            if len(batch) == 4:  # standard format: user_id, item_id, q_vector, label
                user_ids, item_ids, q_vectors, labels = batch
                user_ids = user_ids.to(device)
                item_ids = item_ids.to(device)
                q_vectors = q_vectors.to(device)
                labels = labels.to(device)

                # Forward pass
                try:
                    outputs = model(user_ids, item_ids, q_vectors)
                    if isinstance(outputs, tuple):  # handle tuple output
                        outputs = outputs[0]
                except Exception as e:
                    print(f"Model forward error: {e}")
                    continue
                    
            else:
                print(f"Unexpected batch format with {len(batch)} elements")
                continue
            
            # Convert to probabilities and predicted labels
            if outputs.dim() > 1:
                outputs = outputs.squeeze()
            
            probs = torch.sigmoid(outputs) if not torch.all((outputs >= 0) & (outputs <= 1)) else outputs
            pred_labels = (probs >= 0.5).float()
            
            # Collect results
            for i in range(len(user_ids)):
                # Safely extract tensor value, handling 0-dim tensors
                def safe_item(tensor):
                    if tensor.dim() == 0:  # scalar tensor
                        return tensor.item()
                    else:  # 1-D or higher
                        return tensor.cpu().item()

                predictions.append({
                    'user_id': int(safe_item(user_ids[i])),
                    'question_id': int(safe_item(item_ids[i])),
                    'correct': float(safe_item(labels[i])),
                    'predict_correct': int(safe_item(pred_labels[i])),
                    'predict_proba': float(safe_item(probs[i]))
                })
    
    return _write_test_predictions(exp_dir, predictions)


def _write_test_predictions(exp_dir, predictions):
    predictions_df = pd.DataFrame(predictions)
    predictions_path = os.path.join(exp_dir, 'test_predictions.txt')
    predictions_df.to_csv(predictions_path, index=False)
    print(f"Test predictions saved to: {predictions_path}")
    
    return predictions_path

class WandbTrainer:
    """Record training history locally and optionally mirror metrics to W&B."""
    def __init__(self, model, optimizer, scheduler=None, device='cpu',
             early_stop=None, ckpt_path=None, wandb_instance=None,
             trainer_class=None):
        # Create a real Trainer instance as an internal attribute
        trainer_cls = trainer_class or Trainer
        self.trainer = trainer_cls(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            early_stop=early_stop,
            ckpt_path=ckpt_path
        )
        self.wandb = wandb_instance

    def __getattr__(self, name):
        """Proxy undefined attributes/methods to the internal trainer instance."""
        return getattr(self.trainer, name)

    def fit(self, train_loader, val_loader, metrics_fn, epochs=10, extra_inputs=None, extra_params=None,
            history_path=None):
        """Train and log the same epoch metrics for both output modes."""
        best_metric = None
        best_epoch = -1
        params = extra_params if isinstance(extra_params, dict) else {}
        schedule = params.get('lr_schedule', 'val_auc')

        for epoch in range(1, epochs + 1):
            # Train and evaluate using the underlying trainer
            train_loss = self.trainer.train_epoch(train_loader, extra_inputs)
            val_metric = self.trainer.eval_epoch(val_loader, metrics_fn, extra_inputs,extra_params)

            current_lr = self.trainer.optimizer.param_groups[0]['lr']

            if self.trainer.scheduler is not None:
                try:
                    self.trainer.scheduler.step(train_loss if schedule == 'train_loss' else val_metric)
                except TypeError:
                    self.trainer.scheduler.step()

            improved = (best_metric is None or val_metric > best_metric)
            if improved:
                best_metric = val_metric
                best_epoch = epoch
                # Save best model checkpoint
                if self.trainer.ckpt_path:
                    torch.save(self.trainer.model.state_dict(), self.trainer.ckpt_path)

            # Persist the same training and validation metrics with or without W&B.
            metrics = {
                'epoch': epoch,
                'train_loss': float(train_loss),
                'valid_auc': float(val_metric),
                'best_valid_auc': float(best_metric),
                'best_epoch': best_epoch,
                'lr': float(current_lr),
            }
            if history_path is not None:
                with open(history_path, 'a', encoding='utf-8') as history:
                    history.write(json.dumps(metrics) + '\n')
            if self.wandb:
                self.log_metrics(dict(metrics, val_metric=val_metric))
                self.wandb.run.summary['best_valid_auc'] = best_metric
                self.wandb.run.summary['best_epoch'] = best_epoch

            print(f"[Epoch {epoch}] Train Loss: {train_loss:.4f}, Val Metric: {val_metric:.16f}")
            if improved and self.trainer.ckpt_path:
                print(f"  → Saved best model to {self.trainer.ckpt_path}")

            # Early stopping check
            if self.trainer.early_stop is not None:
                if self.trainer.early_stop.step(val_metric):
                    print(f"  → Early stopping at epoch {epoch}")
                    break

        # Load best checkpoint after training
        if self.trainer.ckpt_path and os.path.exists(self.trainer.ckpt_path):
            self.trainer.model.load_state_dict(torch.load(self.trainer.ckpt_path, weights_only=True))

        return best_metric, best_epoch

    def log_metrics(self, metrics):
        """Log metrics to wandb."""
        if self.wandb:
            self.wandb.log(metrics)
