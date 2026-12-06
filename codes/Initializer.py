import wandb
import torch
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, CosineAnnealingWarmRestarts
from TrainerUtils import trainer, validator
from DatasetClass import initialize_dataloader, initialize_dataset_for_kfold
from Utils import load_checkpoint, save_checkpoint, log_plot_values, device
from Utils import config, set_seed
from Model import BiomassModel, BiomassModelV2
from Loss import ResultLoss
from typing import Dict
import os

RUN_NAME = config["RUN_NAME"]
LOAD_CHECKPOINT = config["LOAD_CHECKPOINT"]
CHECKPOINT_EPOCH = config["CHECKPOINT_EPOCH"]
MODELS_PATH = config["MODELS_PATH"]
LEARNING_RATE = config["LEARNING_RATE"]
BATCH_SIZE = config["BATCH_SIZE"]
VIRTUAL_BATCH_SIZE = config["VIRTUAL_BATCH_SIZE"]
ACCUMULATION_STEPS = VIRTUAL_BATCH_SIZE // BATCH_SIZE
NUM_WORKERS = config["NUM_WORKERS"]
PREFETCH_FACTOR = config["PREFETCH_FACTOR"]
EPOCHS = config["EPOCHS"]
LR_SCHEDULER = config.get("LR_SCHEDULER", "step").lower()
SPECIFIC_FOLD_TO_RUN = config["SPECIFIC_FOLD_TO_RUN"]
USE_WANDB = config["USE_WANDB"]

if LOAD_CHECKPOINT:
    set_seed()


if os.path.exists(MODELS_PATH) is False:
    os.makedirs(MODELS_PATH)
    

def intialize_run(
        train_dataloader: torch.utils.data.DataLoader, 
        val_dataloader: torch.utils.data.DataLoader,
        g: torch.Generator,
        loaded_checkpoint: Dict = {},
        Fold_name: str = ""
):
    model = BiomassModelV2().to(device)
    optimizer = torch.optim.Adam([
        {"params": model.parameters(), "lr": LEARNING_RATE}
    ])
    

    if LR_SCHEDULER == "cosine_warm":
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2, eta_min=5e-5)
    elif LR_SCHEDULER == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=5e-5)
    else:
        scheduler = StepLR(optimizer, step_size=10, gamma=0.5)

    start_epoch = 0
    num_epochs = EPOCHS


    if LOAD_CHECKPOINT:

        model.load_state_dict(loaded_checkpoint["model_state_dict"])
        optimizer.load_state_dict(loaded_checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(loaded_checkpoint["scheduler_state_dict"])

        start_epoch = loaded_checkpoint["epoch"]
        print(f"Resuming training from epoch {start_epoch + 1}")
        num_epochs = (start_epoch + EPOCHS)                         # Continue training for additional epochs


    criterion = MultiLoss()

    for epoch in range(start_epoch, num_epochs):
        
        epoch_loss, current_lr, loss_logs, params_update, grad_logs = trainer(model, train_dataloader, criterion, optimizer, scheduler, device, epoch, accumulation_steps=ACCUMULATION_STEPS)
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}")

        val_loss_logs = {}
        if (epoch + 1) % 5 == 0 or (epoch + 1) == num_epochs:

            val_loss_logs, metrics, metrics_species = validator(model, val_dataloader, criterion, device)
            print(f"Validation Loss - epoch [{epoch + 1}/{num_epochs}]: {val_loss_logs['loss/val']:.4f}, r2_score: {metrics['metric/r2']:.4f}, weighted_r2: {metrics['metric/weighted_r2']:.4f}, Species - Acc: {metrics_species['accuracy']:.4f}, Prec: {metrics_species['precision']:.4f}, Rec: {metrics_species['recall']:.4f}, F1: {metrics_species['f1_score']:.4f}")

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "data_gen_state": g.get_state(),
                "epoch": epoch + 1,
                "loss": epoch_loss
            }
            if (epoch + 1) % 5 == 0 or (epoch + 1) == num_epochs:
                save_checkpoint(checkpoint, path=os.path.join(MODELS_PATH, Fold_name, f"checkpoint_epoch_{epoch + 1}.pth"))
            
        log_values = {
            "hyperparameter/learning_rate": current_lr
        }
        if val_loss_logs:
            log_values.update(val_loss_logs)
            log_values.update(metrics)
            log_values.update(metrics_species)

        log_values.update(loss_logs)
        log_values.update(params_update)
        log_values.update(grad_logs)

        if USE_WANDB:
            log_plot_values(log_values, step=epoch + 1)

    return


def main_kfold():
    g = torch.Generator()
    g.manual_seed(config['SEED'])

    folds = initialize_dataset_for_kfold(
        batch_size=BATCH_SIZE, 
        num_workers=NUM_WORKERS, 
        prefetch_factor=PREFETCH_FACTOR,
        g=g
    )


    for fold_idx, (train_dataloader, val_dataloader) in enumerate(folds):

        folder_path = f"Fold-{fold_idx + 1}"
        if SPECIFIC_FOLD_TO_RUN != -1 and fold_idx + 1 != SPECIFIC_FOLD_TO_RUN:
            print(f"Skipping Fold {fold_idx + 1} as per SPECIFIC_FOLD_TO_RUN setting.")
            continue

        path = os.path.join(MODELS_PATH, folder_path)
        
        if not os.path.exists(path):
            os.makedirs(path)

        wandb.init(
            project="csiro", 
            name=f"{RUN_NAME}-{folder_path}", 
            reinit=True
        )

        print(f"\n====== Starting training for Fold {fold_idx + 1} ======")

        intialize_run(
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            g=g,
            Fold_name=folder_path
        )

        print(f"====== Completed training for Fold {fold_idx + 1} ======\n\n")

    
    wandb.finish()


def main(
        loaded_checkpoint: Dict = {}
):
    g = torch.Generator()

    if LOAD_CHECKPOINT:
        g_state = loaded_checkpoint['data_gen_state']
        g.set_state(g_state)
    else:
        g.manual_seed(config['SEED'])
    

    Train_dataloader, Val_dataloader = initialize_dataloader(
        batch_size=BATCH_SIZE, 
        num_workers=NUM_WORKERS, 
        prefetch_factor=PREFETCH_FACTOR,
        g=g
    )

    if not os.path.exists(MODELS_PATH):
        os.makedirs(MODELS_PATH)
    
    if USE_WANDB:
        wandb.init(
            project="csiro",
            name=RUN_NAME,
        )

    print(f"\n====== Starting training for {RUN_NAME} ======")
    intialize_run(
        train_dataloader=Train_dataloader,
        val_dataloader=Val_dataloader,
        g=g,
        loaded_checkpoint=loaded_checkpoint
    )
    print(f"====== Completed training for {RUN_NAME} ======\n\n")

    if USE_WANDB:
        wandb.finish()
    

    



if __name__ == "__main__":
    loaded_checkpoint = {}
    if LOAD_CHECKPOINT:
        loaded_checkpoint = load_checkpoint(os.path.join(MODELS_PATH, f"checkpoint_epoch_{CHECKPOINT_EPOCH}.pth"))

    main(loaded_checkpoint)