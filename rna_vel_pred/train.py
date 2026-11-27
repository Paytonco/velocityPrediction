from collections import defaultdict
from functools import partial
import pprint

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from pytorch_lightning.utilities import CombinedLoader
import lightning.pytorch as pl
from einops import reduce

from rna_vel_pred import callbacks
from rna_vel_pred import datasets
from rna_vel_pred import loggers
from rna_vel_pred import ml
from rna_vel_pred import models


class Lightning(pl.LightningModule):
    def __init__(self, params, ds_splits, model):
        super().__init__()
        self.params = params
        self.use_directionless_loss = True
        self.ds_splits = ds_splits
        self.model = model

    def configure_optimizers(self):
        lr = self.params['trainer']['learning_rate']
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        return dict(
            optimizer=optimizer,
            lr_scheduler=dict(
                scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, total_steps=self.params['trainer']['max_steps']),
            ),
        )

    def _dataloader(self, split, **kwargs):
        batch_size = kwargs.get('batch_size', self.params['trainer']['batch_size'])
        return CombinedLoader({
                s: DataLoader(data, batch_size=batch_size, **kwargs)
                for s, data in split.items()
            },
            mode='max_size'
        )

    def train_dataloader(self):
        return self._dataloader(self.ds_splits['train'])

    def val_dataloader(self):
        return self._dataloader(self.ds_splits['val'])

    def test_dataloader(self):
        return self._dataloader(self.ds_splits['test'])

    def predict_dataloader(self):
        return self._dataloader(self.ds_splits['predict'])

    def loss(self, input, target):
        if self.use_directionless_loss:
            input_r2 = reduce(input.square(), 'vel dim -> vel', 'sum')
            loss_zero_norm = (1 - input_r2).square()
            projection = reduce(
                (input * target),
                'vel dim -> vel',
                'sum',
            )
            return (1 - projection.square()).square().mean(), projection.abs().mean()
        else:
            input_r2 = reduce(input.square(), 'vel dim -> vel', 'sum')
            loss_zero_norm = (1 - input_r2).square()
            loss_cosine = reduce(
                0.5 * (input - target).square(),
                'vel dim -> vel',
                'sum',
            )
            return (loss_cosine + loss_zero_norm).mean(), loss_cosine

    def _do_step(self, batch, batch_idx):
        batch = batch[0]
        loss_per_dataset = {}
        projection_per_dataset = {}
        for k, v in batch.items():
            pred_vel = self.model(v)
            loss, projection = self.loss(pred_vel, v.poi_vel)
            loss_per_dataset[k] = loss
            projection_per_dataset[k] = projection
        loss = sum(loss_per_dataset.values()) / len(loss_per_dataset)
        return dict(loss=loss, loss_per_dataset=loss_per_dataset, projection_per_dataset=projection_per_dataset)

    def training_step(self, batch, batch_idx):
        return self._do_step(batch, batch_idx)

    def validation_step(self, batch, batch_idx):
        return self._do_step(batch, batch_idx)

    def test_step(self, batch, batch_idx):
        return self._do_step(batch, batch_idx)

    def predict_step(self, batches, _):
        pred = {}
        for split, batch in batches[0].items():
            if batch is not None:
                poi_vel_pred = self.model(batch)
                pred[split] = Data(
                    poi_t=batch.poi_t,
                    poi_pos=batch.poi_pos,
                    poi_vel=batch.poi_vel,
                    poi_vel_pred=poi_vel_pred,
                    poi_measurement_id=batch.poi_measurement_id,
                )
        return pred


def experiment_alt_id_to_dict(alt_id):
    params = defaultdict(dict)
    for ep in (
        models.ExperimentParameter.objects
        .filter(experiment__alt_id=alt_id)
        .select_related('parameter_group', 'parameter')
        .all()
    ):
        params[ep.parameter_group.parameter_group_name][ep.parameter.parameter_name] = ep.parse()
    return dict(params)


def file_dataset_alt_id_to_dict(alt_id):
    params = defaultdict(dict)
    for ep in (
        models.SavedDatasetFileParameter.objects
        .filter(saved_dataset_file__alt_id=alt_id)
        .select_related('parameter_group', 'parameter')
        .all()
    ):
        params[ep.parameter_group.parameter_group_name][ep.parameter.parameter_name] = ep.parse()
    return dict(params)


def train(dir_runs, dir_data, dir_data_processed, experiment_alt_id, device):
    params = experiment_alt_id_to_dict(experiment_alt_id)
    pprint.pp(params)

    ds_splits = {}
    for pg, pg_params in params.items():
        if pg.startswith('dataset_'):
            ds_enum = datasets.Dataset(pg)
            rng = datasets.get_dataset_rng(params['-ungrouped-']['rng_seed'], ds_enum)
            dataset_func = datasets.get_process_dataset_func(ds_enum)
            if (sf_alt_id := pg_params.pop('file_dataset_alt_id', None)) is not None:
                ds = datasets.get_saved_dataset(
                    dir_data_processed/f'{sf_alt_id}.nc',
                    partial(
                        dataset_func,
                        dir_data/f'{sf_alt_id}.h5ad',
                        **file_dataset_alt_id_to_dict(sf_alt_id)[f'file_{ds_enum}'],
                    ),
                )
            else:
                ds = datasets.make_measurement_dataset(
                    *dataset_func(rng, **{k: v for k, v in pg_params.items() if k not in ('neighbor_count', 'sparsity_step')})
                )
            graph_dataset = datasets.dataset_to_graph_dataset(pg_params, ds)
            pg_params['train_frac'] = .6
            pg_params['val_frac'] = .2
            graph_splits = datasets.split_torch_dataset(rng, graph_dataset, pg_params['train_frac'], pg_params['val_frac'])
            ds_splits[pg] = graph_splits
    ds_splits = {s: {_pg: ss[s] for _pg, ss in ds_splits.items()} for s in ds_splits[pg]}
    print(ds_splits)

    trainer = pl.Trainer(
        logger=loggers.CSVLogger(dir_runs/experiment_alt_id, name=None),
        max_steps=params['trainer']['max_steps'],
        accelerator=device,
        check_val_every_n_epoch=None,
        val_check_interval=params['trainer']['val_check_interval'],
        deterministic=True,
        callbacks=[
            callbacks.LogStats(),
            callbacks.ModelCheckpoint(
                dirpath=dir_runs/experiment_alt_id,
                filename='{step}',
                save_last='link',
                monitor='val_loss',
                save_top_k=2,
                save_on_train_epoch_end=False,
                enable_version_counter=False,
            ),
        ],
    )

    model = ml.Second()
    lightning = Lightning(params, ds_splits, model)

    if params['-ungrouped-']['fit']:
        trainer.fit(lightning)#, ckpt_path=ckpt_path)
    if params['-ungrouped-']['predict']:
        # TODO: loop through datasets, and predict for each
        raise NotImplementedError()
        # pred_splits_list = trainer.predict(lightning, ckpt_path=ckpt_path)
        # pred_ds = datasets.make_prediction_dataset(pred_vel)
        # pred_ds.to_netcdf(processed_file_path)
