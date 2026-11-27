import lightning.pytorch as pl


class LogStats(pl.callbacks.Callback):
    def log_losses(self, batch, outputs, *, prefix='', on_step=True, on_epoch=True, **kwargs):
        metrics = {f'{prefix}loss': outputs['loss']}
        metrics.update({
            f'{prefix}loss_{k}': loss
            for k, loss in outputs['loss_per_dataset'].items()
        })
        metrics.update({
            f'{prefix}proj_{k}': loss
            for k, loss in outputs['projection_per_dataset'].items()
        })
        batch_size = next(iter(batch[0].values())).batch_size
        self.log_dict(metrics, on_step=on_step, on_epoch=on_epoch, sync_dist=True, batch_size=batch_size, **kwargs)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.log_losses(batch, outputs, on_step=False, prog_bar=True)

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.log_losses(batch, outputs, prefix='val_', on_step=False)


class ModelCheckpoint(pl.callbacks.ModelCheckpoint):
    CHECKPOINT_EQUALS_CHAR = '_'
