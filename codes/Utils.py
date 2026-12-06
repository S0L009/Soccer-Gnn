import torch
import random
import wandb
import json
import numpy as np
from typing import Dict
import os
import joblib
from sklearn.metrics import r2_score, accuracy_score, precision_score, recall_score, f1_score


def load_json(
        path: str = 'config.json'
    ) -> Dict:
    
    with open(path, 'r') as f:
        data = json.load(f)
        return data
    
config = load_json()
SEED = config['SEED']


layers_to_plot = [
    'fc1', 
    'ndvi_regressor', 
    'height_regressor', 
    'species_classifier'
]


def set_seed(
        seed: int = SEED
    ) -> None:

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def worker_init_fn(
        worker_id: int, 
    ) -> None:

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def log_plot_values(
        data: Dict,
        step: int
    )-> None:

    wandb.log(data, step=step)

def inverse_scaler_transform(
        scaled_values: np.ndarray,
        scaler = load_saved_scaler()
    ) -> np.ndarray:

    inv_scaled_values = scaler.inverse_transform(scaled_values.reshape(-1, 1))
    return inv_scaled_values


def calculate_classification_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict:

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }


def get_first_last_layers(model: torch.nn.Module):
    layers = []
    for name, param in model.named_parameters():
        if any(layer_name in name for layer_name in layers_to_plot):
            # print(f"Logging gradients for layer: {name}")
            # index = name.index('.')
            # name = name[index + 1:]
            layers.append((name, param))

    return layers



def log_model_grads(model: torch.nn.Module, epoch: int) -> None:
    log_data = {}
    layers = get_first_last_layers(model)
    for name, param in layers:
        # if param.requires_grad and param.grad is not None:    # requires_grad - filters frozen layers, grad - filters layers didnt participate in the current backward pass
        log_data[f"grad_mean/{name}"] = param.grad.abs().mean().item()

    return log_data




def flexible_Device(
        prefer_gpu: bool = True
    ) -> torch.device:

    if prefer_gpu and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif prefer_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    return device



def save_checkpoint(
        checkpoint: Dict,
        path: str = 'checkpoint.pth'
    ) -> None:
    checkpoint.update({
        "py_rng_state": random.getstate(),
        "np_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    })
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")



def load_checkpoint(
        path: str = 'checkpoint.pth'
    ) -> Dict:

    checkpoint = torch.load(path, weights_only=False)

    random.setstate(checkpoint["py_rng_state"])
    np.random.set_state(checkpoint["np_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])

    print(f"Checkpoint loaded from {path}")
    return checkpoint





device = flexible_Device()