import enum
from functools import partial
import hashlib
from pathlib import Path

import anndata
import numpy as np
import torch
import torch_geometric as tg
from torch_geometric.data import Data, InMemoryDataset
import polars as pl
import scvelo
import scanpy
import xarray as xr


def make_measurement_dataframe(t, pos, vel):
    return pl.DataFrame({
        't': t,
        **{f'pos_{i+1}': v for i, v in enumerate(pos.T)},
        **{f'vel_{i+1}': v for i, v in enumerate(vel.T)},
    })


def make_measurement_dataset(t, pos, vel):
    ds = xr.Dataset(
        data_vars={
            'velocity': (('measurement', 'component'), np.asarray(vel, dtype=np.float32)),
            'position': (('measurement', 'component'), np.asarray(pos, dtype=np.float32)),
        },
        coords={
            'component': [f'x_{i+1}' for i in range(pos.shape[1])],
            'pseudotime': ('measurement', np.asarray(t, dtype=np.float32)),
        },
    ).sortby('pseudotime')
    return ds.assign_coords(
        measurement=('measurement', np.arange(ds.sizes['measurement']))
    )


def make_prediction_dataset(coords, vel):
    return xr.Dataset(
        data_vars={
            'predicted_velocity': (('measurement', 'component'), np.asarray(vel, dtype=np.float32)),
        },
        coords=coords,
    )


class GraphDataset(InMemoryDataset):
    def __init__(self, data_list):
        super().__init__(None)
        self.data, self.slices = self.collate(data_list)


def dataset_to_graph_dataset(params, ds):
    node_count = params['neighbor_count'] + 1
    sparsity_step = params['sparsity_step']

    poi_count = ds.sizes['measurement']
    t = torch.as_tensor(ds.coords['pseudotime'].values)
    pos = torch.as_tensor(ds['position'].values)
    vel = torch.nn.functional.normalize(torch.as_tensor(ds['velocity'].values), dim=1)

    node_names = torch.arange(poi_count, dtype=torch.long)
    data_list = []
    labels = torch.arange(node_count, dtype=torch.long)
    edge_index = torch.stack([
        labels.repeat(node_count),
        labels.repeat_interleave(node_count),
    ])
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    for tgt in range(poi_count):
        partition, partition_offset = divmod(tgt, sparsity_step)
        candidates = node_names.roll(-partition_offset)[::sparsity_step]
        candidates = candidates[candidates.diff(prepend=candidates[:1] + sparsity_step).abs() == sparsity_step]
        neighbor_sets, all_partitions = tg.nn.knn_graph(candidates, node_count)
        node_src = candidates[neighbor_sets[all_partitions == partition]]
        neighborhood = Data(
            poi_pos=pos[[tgt]], poi_vel=vel[[tgt]], poi_t=t[[tgt]],
            pos=pos[node_src], vel=vel[node_src], t=t[node_src],
            edge_index=edge_index,
        )
        data_list.append(neighborhood)

    return GraphDataset(data_list)


def process_simple_motif(rng, measurement_count, initial_noise_scale):
    t = 3 * rng.random(measurement_count)
    y0 = initial_noise_scale * rng.random(measurement_count)
    x = t
    y = (y0 - 1) * np.exp(np.square(x) / 10) + 1
    pos = np.stack((x, y)).T
    vel = np.stack((np.ones(measurement_count), x / 5 * (y - 1))).T
    return t, pos, vel


def process_oscillation_motif(rng, measurement_count, initial_noise_scale):
    t = 2 * np.pi * rng.random(measurement_count)
    x0 = 1 + initial_noise_scale * (2 * rng.random(measurement_count) - 1)
    x = x0 * np.cos(t)
    y = -x0 * np.sin(t)
    pos = np.stack((x, y)).T
    vel = np.stack((y, -x)).T
    return t, pos, vel


def process_bifurcation_motif(rng, measurement_count, initial_noise_scale):
    t = 6 * rng.random(measurement_count)
    y0 = 1 + initial_noise_scale * (rng.random(measurement_count) / 2 + 0.5) * (2 * rng.binomial(1, 0.5, size=measurement_count) - 1)
    x = t
    y = (y0 - 1) * np.exp(np.square(x) / 10) + 1
    pos = np.stack((x, y)).T
    vel = np.stack((np.ones(measurement_count), x / 5 * (y - 1))).T
    return t, pos, vel


def process_detransition_motif(rng, measurement_count, initial_noise_scale):
    T = 5
    n_steps = 5_000
    dt = T / n_steps
    sigma = 0.5
    sqrt_dt = np.sqrt(dt)

    x = 1.0 + initial_noise_scale * rng.random(measurement_count)
    obs_steps = rng.integers(n_steps, size=measurement_count)
    t = obs_steps * dt

    def dot_y(x):
        a, b, c = x - 1, x - 2, x - 3
        f = -10 * a * b * c * (b * c + a * c + a * b) + 1
        return f

    x_obs = x.copy()
    for step in range(n_steps):
        mask = obs_steps == step
        if mask.any():
            x_obs[mask] = x[mask]
        f = dot_y(x)
        x = x + f * dt + sigma * sqrt_dt * rng.standard_normal(measurement_count)

    pos = np.stack((t, x_obs)).T
    vel = np.stack((np.ones(measurement_count), dot_y(x_obs))).T
    return t, pos, vel


def process_scvelo(raw_data, umap_dimension):
    scvelo.preprocessing.filter_genes(raw_data, min_shared_cells=20)  # scanpy.preprocessing.filter_genes(adata)
    scvelo.preprocessing.normalize_per_cell(raw_data)
    scanpy.preprocessing.log1p(raw_data)
    scanpy.preprocessing.highly_variable_genes(raw_data, n_top_genes=2000, subset=True)  # scanpy.preprocessing.filter_genes_dispersion(data, n_top_genes=2000)

    scanpy.preprocessing.neighbors(raw_data, n_neighbors=30)
    scvelo.preprocessing.moments(raw_data, n_pcs=30)

    scanpy.tools.umap(raw_data, n_components=umap_dimension)

    scvelo.tools.velocity(raw_data)
    scvelo.tools.velocity_graph(raw_data, show_progress_bar=False)
    scvelo.tools.velocity_embedding(raw_data, basis='umap')
    scvelo.tools.velocity_pseudotime(raw_data)

    t = raw_data.obs.velocity_pseudotime
    pos = raw_data.obsm['X_umap']
    vel = raw_data.obsm['velocity_umap']

    return t, pos, vel


def get_saved_dataset(processed_file_path, process_dataset_func=None):
    try:
        with xr.open_dataset(processed_file_path) as ds:
            return ds.load()
    except FileNotFoundError as e:
        if process_dataset_func is None:
            raise e

    ds = make_measurement_dataset(*process_dataset_func())
    processed_file_path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(processed_file_path)
    return ds


class Dataset(str, enum.Enum):
    SIMPLE = 'dataset_simple'
    OSCILLATION = 'dataset_oscillation'
    BIFURCATION = 'dataset_bifurcation'
    DETRANSITION = 'dataset_detransition'
    PANCREAS = 'dataset_pancreas'
    DENTATE_GYRUS = 'dataset_dentate_gyrus'
    BONEMARROW = 'dataset_bonemarrow'
    FOREBRAIN = 'dataset_forebrain'


def get_dataset_rng(rng_seed, ds_enum):
    ds_hash = int(hashlib.sha256(ds_enum.value.encode('utf-8')).hexdigest(), 16)
    return np.random.default_rng([rng_seed, ds_hash])


def split_torch_dataset(rng, dataset, train_frac, val_frac):
    perm = rng.permutation(len(dataset))
    train_end = int(len(dataset) * train_frac)
    val_end = int(len(dataset) * (train_frac + val_frac))
    return {
        s: dataset[i]
        for s, i in zip(('train', 'val', 'test'), np.split(perm, [train_end, val_end]))
    }


def get_process_dataset_func(ds_enum):
    match ds_enum:
        case Dataset.SIMPLE:
            return process_simple_motif
        case Dataset.OSCILLATION:
            return process_oscillation_motif
        case Dataset.BIFURCATION:
            return process_bifurcation_motif
        case Dataset.DETRANSITION:
            return process_detransition_motif
        case Dataset.PANCREAS:
            return process_pancreas
        case Dataset.DENTATE_GYRUS:
            return process_dentate_gyrus
        case Dataset.BONEMARROW:
            return process_bonemarrow
        case Dataset.FOREBRAIN:
            return process_forebrain
        case _:
            raise ValueError(f'Unknown dataset: {ds_enum}')


def process_pancreas(raw_file_path, umap_dimension=2):
    raw_data = scvelo.datasets.pancreas(file_path=raw_file_path)
    return process_scvelo(raw_data, umap_dimension)


def process_dentate_gyrus(raw_file_path, umap_dimension=2):
    raw_data = scvelo.datasets.dentategyrus(file_path=raw_file_path)
    return process_scvelo(raw_data, umap_dimension)


def process_bonemarrow(raw_file_path, umap_dimension=2):
    raw_data = scvelo.datasets.bonemarrow(file_path=raw_file_path)
    return process_scvelo(raw_data, umap_dimension)


def process_forebrain(raw_file_path, umap_dimension=2):
    # Unlike the other scVelo example datasets (.h5ad), forebrain is distributed as a
    # velocyto .loom file (genes x cells). Convert it once to a standard .h5ad
    # (cells x genes; X=spliced, layers spliced/unspliced) at raw_file_path.
    raw_file_path = Path(raw_file_path)
    if not raw_file_path.exists():
        loom_path = raw_file_path.with_suffix('.loom')
        loom_path.parent.mkdir(parents=True, exist_ok=True)
        loom_data = scvelo.datasets.forebrain(file_path=loom_path)
        loom_data.write_h5ad(raw_file_path)
        loom_path.unlink(missing_ok=True)
    raw_data = anndata.read_h5ad(raw_file_path)
    return process_scvelo(raw_data, umap_dimension)


if __name__ == '__main__':
    pass
    # _measurement_count = 4000
    # _rng = np.random.default_rng(seed=42)
    # dataset = make_measurement_dataset(*get_simple_motif(_rng, _measurement_count, 0.05))
    # print(dataset)
    import os
    from rna_vel_pred import utils
    if not os.getenv('DJANGO_SETTINGS_MODULE'):
        utils.initialize_django_in_notebook()

    from rna_vel_pred import models
    sf = models.SavedDatasetFile.objects.first()
    print(sf.alt_id)
    raw_data_dir = utils.DIR_ROOT/'data'
    processed_data_dir = raw_data_dir/'processed'
    processed_data_dir.mkdir(parents=True, exist_ok=True)
    _params = {p.parameter.parameter_name: p.parse() for p in sf.saveddatasetfileparameter_set.all()}
    print(_params)
    ds = get_saved_dataset(
        processed_data_dir/f'{sf.alt_id}.nc',
        partial(process_pancreas, raw_data_dir/f'{sf.alt_id}.h5ad', **_params)
    )
    print(ds)
