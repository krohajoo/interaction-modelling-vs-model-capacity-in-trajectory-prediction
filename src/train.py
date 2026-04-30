import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import CSVLogger
from loss import average_displacement_error, average_nl_displacement_error, final_displacement_error, SocialLSTMLoss


class ModelLitWrapper(L.LightningModule):
    """Lightning wrapper for training, validation and testing trajectory models.

    Expects batches in the form:
    (x, xm), (y, ym)

    where:
    x:  (B, T_obs, A, 2)
    xm: (B, T_obs, A)
    y:  (B, T_pred, A, 2)
    ym: (B, T_pred, A)

    The wrapped model is trained with teacher forcing and evaluated autoregressively.
    """
    def __init__(self, model, criterion, lr=1e-3):
        super().__init__()
        self.model = model
        self.criterion = criterion
        self.lr = lr
        self.save_hyperparameters(ignore=["model", "criterion"])

    def forward(self, x, xm, y, ym, teacher_forcing=False, sample=False):
        return self.model(x, xm, y, ym, teacher_forcing=teacher_forcing, sample=sample)

    def training_step(self, batch, batch_idx):
        (x, xm), (y, ym) = batch

        pred = self(x, xm, y, ym, teacher_forcing=True)
        loss = self.criterion(pred, y, ym)

        ade = average_displacement_error(pred, y, ym)
        fde = final_displacement_error(pred, y, ym)
        nl_ade = average_nl_displacement_error(pred, y, ym)

        self.log("epoch_loss_train", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("epoch_ade_train", ade, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("epoch_fde_train", fde, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True)
        self.log("epoch_nl_ade_train", nl_ade, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True)

        self.log("step_ade_train", ade, on_step=True, on_epoch=False, prog_bar=True, sync_dist=True)
        self.log("step_fde_train", fde, on_step=True, on_epoch=False, prog_bar=False, sync_dist=True)
        self.log("step_nl_ade_train", nl_ade, on_step=True, on_epoch=False, prog_bar=False, sync_dist=True)

        return loss

    def validation_step(self, batch, batch_idx):
        (x, xm), (y, ym) = batch

        pred = self(x, xm, y, ym, teacher_forcing=False)
        loss = self.criterion(pred, y, ym)

        ade = average_displacement_error(pred, y, ym)
        fde = final_displacement_error(pred, y, ym)
        nl_ade = average_nl_displacement_error(pred, y, ym)

        self.log("epoch_loss_val", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("epoch_ade_val", ade, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("epoch_fde_val", fde, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True)
        self.log("epoch_nl_ade_val", nl_ade, on_step=False, on_epoch=True, prog_bar=False, sync_dist=True)

    def test_step(self, batch, batch_idx):
        (x, xm), (y, ym) = batch

        pred = self(x, xm, y, ym, teacher_forcing=False)

        loss = self.criterion(pred, y, ym)
        ade = average_displacement_error(pred, y, ym)
        fde = final_displacement_error(pred, y, ym)
        nl_ade = average_nl_displacement_error(pred, y, ym)

        self.log("test_loss", loss, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("test_ade", ade, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("test_fde", fde, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log("test_nl_ade", nl_ade, on_step=False, on_epoch=True, prog_bar=True, sync_dist=True)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        (x, xm), (y, ym) = batch
        pred = self(x, xm, y, ym, teacher_forcing=False)
        return {"pred": pred, "gt": y, "mask": ym}

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)


def train(model_fn, cv, seeds=(0,1,2), H=16):
    """Runs leave-one-out cross-validation over folds and seeds.

    For each fold and seed, this trains a fresh model, selects the checkpoint
    with the lowest validation ADE and evaluates it on the corresponding test set.
    """
    results = {}

    for fold, (train_loader, test_loader, val_loader) in cv:
        results[fold] = []

        for seed in seeds:
            L.seed_everything(seed, workers=True)

            logger = CSVLogger("logs", name=f"{model_fn().__class__.__name__}_{H}/{fold}/seed{seed}")

            ckpt = ModelCheckpoint(
                monitor="epoch_ade_val",
                mode="min",
                save_top_k=1,
                filename="{epoch:02d}-{epoch_ade_val:.4f}",
                auto_insert_metric_name=False
            )

            early_stop = EarlyStopping(
                monitor="epoch_ade_val",
                mode="min",
                patience=10,
                min_delta=1e-3
            )

            model = model_fn()
            criterion = SocialLSTMLoss()
            lit = ModelLitWrapper(model, criterion, lr=1e-3)

            trainer = L.Trainer(
                logger=logger,
                max_epochs=100,
                accelerator="gpu",
                devices=1,
                precision=32,
                callbacks=[ckpt, early_stop],
                log_every_n_steps=2,
                enable_checkpointing=True
            )

            trainer.fit(lit, train_loader, val_loader)
            test_result = trainer.test(dataloaders=test_loader, ckpt_path="best")

            results[fold].append({
                "seed": seed,
                "best_path": ckpt.best_model_path,
                "best_score": float(ckpt.best_model_score) if ckpt.best_model_score is not None else None,
                "test": test_result[0] if isinstance(test_result, list) and len(test_result) else test_result
            })
    return results