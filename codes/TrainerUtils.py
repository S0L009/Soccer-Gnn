import torch
from tqdm import tqdm
from Utils import r2_metric, weighted_r2_metric, log_model_grads, layers_to_plot, target_name_mapping, more_layers, calculate_classification_metrics
from collections import defaultdict
from torch.nn.functional import softmax
import numpy as np



def trainer(
        model: torch.nn.Module,
        dataloader,
        criterion,
        optimizer,
        scheduler,
        device,
        epoch,
        accumulation_steps,
        grad_log_freq=20
    ):
    
    model.train()


    running_losses_dt = {
        "total_loss": 0.0,
    }


    running_losses_dt.update({
        k: 0.0
        for k in more_layers
    })

    output_layer_names = list(target_name_mapping.keys()) + more_layers


    old_layers = {
        name : params.clone().detach()
        for name, params in model.named_parameters()
        if any(layer_name in name for layer_name in layers_to_plot)
    }

    optimizer.zero_grad()

    for batch_idx, (input_vector, targets, _) in tqdm(enumerate(dataloader), desc="Training: ", total=len(dataloader), leave=False):

        pred_dt = {}
        target_dt = {}

        input_vector = input_vector.to(device, non_blocking=True)

        outputs = model(input_vector)

        pred_dt = {
            k: outputs[k]
            for k in output_layer_names
        }
        target_dt = {
            t: targets[t].to(device, non_blocking=True)
            for t in output_layer_names
        }

        loss_dt = criterion(pred_dt, target_dt)
        loss_dt = {
            k : v / accumulation_steps
            for k, v in loss_dt.items()
        }
        loss_dt['total_loss'].backward()

        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(dataloader):
            optimizer.step()

            if (batch_idx + 1) != len(dataloader):
                optimizer.zero_grad()


        for k in running_losses_dt.keys():
            running_losses_dt[k] += (loss_dt[k].item() * accumulation_steps) * input_vector.size(0)


    scheduler.step()
    current_learning_rate = optimizer.param_groups[-1]['lr']
    epoch_loss = running_losses_dt['total_loss'] / len(dataloader.dataset)

    grad_logs = log_model_grads(model, epoch)

    loss_logs = {
        "loss/train": epoch_loss,
    }
    loss_logs.update({
        f"loss/{k}": running_losses_dt[k] / len(dataloader.dataset)
        for k in running_losses_dt.keys()
        if k != 'total_loss'
    })

    params_update = {
        # name
        f"param_update/{name[name.index('.') + 1:]}": (param - old_layers[name]).abs().mean().item()
        for name, param in model.named_parameters() 
        if any(layer_name in name for layer_name in layers_to_plot)
    }

    return epoch_loss, current_learning_rate, loss_logs, params_update, grad_logs



def validator(
        model,
        dataloader,
        criterion,
        device,
    ):

    model.eval()

    running_losses_dt = {
        "total_loss": 0.0,
    }

    running_losses_dt.update({
        k: 0.0
        for k in list(target_name_mapping.keys())               # Has the biomass keys
    })

    running_losses_dt.update({
        k: 0.0
        for k in more_layers
    })

    output_layer_names = list(target_name_mapping.keys()) + more_layers

    y_pred = defaultdict(list)
    y_true = defaultdict(list)

    y_pred_species = []
    y_true_species = []

    for i, (input_vector, targets, _) in tqdm(enumerate(dataloader), desc="Validating: ", total=len(dataloader), leave=False):

        pred_dt = {}
        target_dt = {}

        input_vector = input_vector.to(device, non_blocking=True)
        
        with torch.no_grad():
            outputs = model(input_vector)

            pred_dt = {
                k: outputs[k]
                for k in output_layer_names
            }
            target_dt = {
                t: targets[t].to(device, non_blocking=True)
                for t in output_layer_names
            }

            loss_dt = criterion(pred_dt, target_dt)
        
        for k in running_losses_dt.keys():
            running_losses_dt[k] += loss_dt[k].item() * input_vector.size(0)

        
        # calculate accuracy for `Species` classification
        species_preds = softmax(
            outputs['species'], 
            dim=1
        ).argmax(dim=1).cpu().detach().numpy()
        species_trues = targets['species'].cpu().detach().numpy()

        y_pred_species.extend(species_preds.tolist())
        y_true_species.extend(species_trues.tolist())
        


        # ============================
        for name in target_name_mapping.keys():
            batch_pred = outputs[name].cpu().numpy().flatten()
            batch_true = targets[name].cpu().numpy().flatten()
            
            y_pred[name].extend(batch_pred.tolist())
            y_true[name].extend(batch_true.tolist())

        
    total_y_true = []
    total_y_pred = []
    for key in y_true:
        total_y_true.extend(y_true[key])
        total_y_pred.extend(y_pred[key])

    r2_score = r2_metric(
            y_true=total_y_true,
            y_pred=total_y_pred
        )
        
    weighted_r2_score = weighted_r2_metric(
            y_true=y_true,
            y_pred=y_pred
    )


    metrics = {
        "metric/r2": r2_score,
        "metric/weighted_r2": weighted_r2_score
    }
    metrics_species = calculate_classification_metrics(
        y_true=np.array(y_true_species),
        y_pred=np.array(y_pred_species),
    )

    loss_logs = {
        "loss/val": running_losses_dt['total_loss'] / len(dataloader.dataset),
    }

    loss_logs.update({
        f"loss/val_{k}": running_losses_dt[k] / len(dataloader.dataset)
        for k in running_losses_dt.keys()
        if k != 'total_loss'
    })
    
    return loss_logs, metrics, metrics_species