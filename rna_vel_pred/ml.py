import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric as tg
from torch_geometric.data import Data
import lightning.pytorch as pl
from einops import repeat

from rna_vel_pred import utils


class GeneralReLU(nn.Module):
    def __init__(self, leak=0., sub=0., maxv=None):
        super().__init__()
        self.leak = leak
        self.sub = sub
        self.maxv = maxv

    def forward(self, x):
        x = torch.nn.functional.leaky_relu(x, self.leak)
        x -= self.sub
        if self.maxv is not None:
            x.clamp_max_(self.maxv)
        return x


class Linear(nn.Module):
    def __init__(self, *args, act=None, **kwargs):
        super().__init__()
        self.linear = nn.Linear(*args, **kwargs)
        self.act = act

    def forward(self, input):
        output = self.linear(input)
        if self.act is not None:
            output = self.act(output)
        return output


class GraphConv(nn.Module):
    def __init__(self, *args, act=None, **kwargs):
        super().__init__()
        # self.conv = tg.nn.GraphConv(*args, **kwargs)
        self.conv = tg.nn.GATConv(*args, **kwargs)
        self.act = act

    def forward(self, x=None, edge_index=None):
        output = self.conv(x=x, edge_index=edge_index)
        if self.act is not None:
            output = self.act(x)
        return output


class NeighborDropout(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p

    def forward(self, edge_index):
        if self.training:
            mask = torch.bernoulli(self.p + 0. * edge_index[0].to(torch.float32)).to(bool)
            return edge_index[:, mask]
        else:
            return edge_index


class Second(nn.Module):
    def __init__(self):
        super().__init__()
        act = GeneralReLU(leak=0.2, sub=0.1)
        self.use_angle_input = False
        self.predict_cos_sin = False
        self.reorient_to_reference_orientation = False
        in_dim = 3 if self.use_angle_input else 4
        out_dim = 2 if self.predict_cos_sin else 1

        mult = 8
        hidden_dim = mult * in_dim
        self.weighter = nn.Sequential(
            Linear(hidden_dim, hidden_dim, act=act),
            Linear(hidden_dim, hidden_dim, act=act),
            Linear(hidden_dim, hidden_dim, act=act),
            Linear(hidden_dim, out_dim),
        )

        self.gnn = tg.nn.Sequential('x, edge_index, batch', [
            (nn.Identity(), 'x -> x'),
            (Linear(in_dim, hidden_dim, act=act), 'x -> x'),
            (Linear(hidden_dim, hidden_dim, act=act), 'x -> x'),
            (Linear(hidden_dim, hidden_dim, act=act), 'x -> x'),
            # (nn.Dropout1d(cfg.dropout_probability) if cfg.dropout_probability > 0 else nn.Identity(), 'x -> x'),
            (GraphConv(hidden_dim, hidden_dim, aggr='mean', negative_slope=act.leak, heads=4, act=act), 'x, edge_index -> x'),
            (tg.nn.LayerNorm(hidden_dim), 'x, batch -> x'),
        ])
        self.dropout = nn.Identity()#NeighborDropout(cfg.dropout_probability) if cfg.dropout_probability > 0 else nn.Identity()

        for m in self.modules():
            if isinstance(m, (nn.Linear, tg.nn.Linear)):
                print(type(m))
                nn.init.kaiming_normal_(m.weight, a=act.leak)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        if self.reorient_to_reference_orientation:
            reference_orientation_angle = 0.
            angle = torch.tensor(reference_orientation_angle)
            self.register_buffer('reference_orientation', torch.tensor([[angle.cos(), angle.sin()]]), persistent=False)

    def forward(self, batch):
        # normalize time and distance
        batch.edge_index = self.dropout(batch.edge_index)
        mbe_t = (batch.t - batch.poi_t[batch.batch])
        diff_pos = batch.pos - batch.poi_pos[batch.batch]
        r = diff_pos.pow(2).sum(1).sqrt()

        # deduce orientation of graph
        diff_pos_unit = utils.normalize(diff_pos)
        orientation = utils.normalize(tg.nn.global_mean_pool(diff_pos_unit, batch.batch))
        is_forward_time = (mbe_t > 0)[:, None]
        orientation_forward_only = utils.normalize(
            tg.nn.global_add_pool(diff_pos_unit * is_forward_time, batch.batch)
            / is_forward_time.sum()
        )

        if self.reorient_to_reference_orientation:
            # compute rotation that rotates graph to the reference orientation
            # the graph orientation is considered to be a counter-clockwise rotation of the reference orientation
            # therefore, we need to compute a clockwise rotation of the graph
            angle_from_reference = utils.vangle(self.reference_orientation, orientation)
            angle_to_reference = -angle_from_reference
            rotation_to_reference = torch.stack([
                torch.stack([angle_to_reference.cos(), -angle_to_reference.sin()]),
                torch.stack([angle_to_reference.sin(), angle_to_reference.cos()]),
            ]).permute(2, 0, 1)

            # rotate the graph clockwise
            diff_pos_unit = utils.mv(rotation_to_reference[batch.batch], diff_pos_unit)
            orientation = self.reference_orientation.expand(orientation.shape)

        # apply gnn
        orientation_batched = orientation[batch.batch]
        angular_features = self.get_angular_features(orientation_batched, diff_pos_unit)
        features = torch.stack((mbe_t, r, *angular_features), dim=1)
        fmean = tg.nn.global_mean_pool(features, batch.batch)[batch.batch]
        fdiff = features - fmean
        node_count_per_graph = tg.utils.degree(batch.batch)[:, None]
        fstd = (
            tg.nn.global_mean_pool(fdiff.square(), batch.batch)
            * (node_count_per_graph / (node_count_per_graph - 1))  # Bessel's correction
        ).sqrt()[batch.batch]
        features = self.gnn(x=fdiff / fstd, edge_index=batch.edge_index, batch=batch.batch)
        # features = self.gnn(x=features, edge_index=batch.edge_index)

        # construct predicted velocity
        predict_angle = False
        predict_cos_sin = False
        if predict_angle:
            features = tg.nn.global_mean_pool(features, batch.batch)
            angle_from_orientation = self.weighter(features).squeeze(1) * torch.pi
            rotation_from_orientation = torch.stack([
                torch.stack([angle_from_orientation.cos(), -angle_from_orientation.sin()]),
                torch.stack([angle_from_orientation.sin(), angle_from_orientation.cos()]),
            ]).permute(2, 0, 1)
            v = utils.mv(rotation_from_orientation, orientation)
        elif predict_cos_sin:
            """
            WARNING: this is unlikely to work well because the predicted cos and sin
            are not constrained to be consistent; that is, they are the cos and sin of different angles
            """
            features = tg.nn.global_mean_pool(features, batch.batch)
            cos_from_orientation, sin_from_orientation = self.weighter(features).squeeze(1).mT
            rotation_from_orientation = torch.stack([
                torch.stack([cos_from_orientation, -sin_from_orientation]),
                torch.stack([sin_from_orientation, cos_from_orientation]),
            ]).permute(2, 0, 1)
            v = utils.mv(rotation_from_orientation, orientation)
        else:
            weights = self.weighter(features)
            v = utils.normalize(
                tg.nn.global_add_pool(weights * diff_pos_unit, batch.batch)
            )

        if self.reorient_to_reference_orientation:
            # restore original graph orientation
            v = utils.mv(rotation_to_reference.mT, v)

        direct_vel_toward_forward = False
        if direct_vel_toward_forward:
            proj = (v * orientation_forward_only).sum(1, keepdim=True) * orientation_forward_only
            normal = v - proj
            v = normal - proj

        return v

    def get_angular_features(self, orientation, other):
        if self.use_angle_input:
            # normalize angle to [-1, 1]
            return [utils.vangle(orientation, other) / torch.pi]
        else:
            return [
                utils.vcos(orientation, other),
                utils.vsin(orientation, other),
            ]
