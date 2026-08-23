import torch
import numpy as np
import pandas as pd
from torch_geometric.data import Data

AVG_INFLOW_M3H = 180.0
BURST_THRESHOLD = AVG_INFLOW_M3H * 0.05
FLOW_NOISE_FLOOR = 0.001
INF_DIST = 1e9
TOLERANCE_HOPS = 6
DECAY = 2.0

class BattLeDIMDataset(torch.utils.data.Dataset):
    def __init__( self, pressure_df: pd.DataFrame, leak_df: pd.DataFrame, graph_dict: dict, sensor_nodes: list, pipe_endpoint_indices: dict,
            node_stats: dict, edge_stats: dict, pressure_stats: dict, window_size: int = 24, pipe_to_dist: dict = None):
        self.N = graph_dict['N']
        self.sensor_indices = graph_dict['sensor_indices']
        self.node_name_to_idx = graph_dict['node_name_to_idx']
        self.W = window_size
        self.pipe_to_dist = pipe_to_dist if pipe_to_dist is not None else {}

        x_base = graph_dict['data'].x.clone()
        ea_base = graph_dict['data'].edge_attr.clone()

        for feat_idx, (mu, sigma) in node_stats.items():
            x_base[:, feat_idx] = (x_base[:, feat_idx] - mu) / (sigma + 1e-8)

        for feat_idx, (mu, sigma) in edge_stats.items():
            ea_base[:, feat_idx] = (ea_base[:, feat_idx] - mu) / (sigma + 1e-8)

        self.x_base = x_base
        self.ea_base = ea_base
        self.edge_index = graph_dict['data'].edge_index.clone()

        pressure_norm = pressure_df.copy().astype(np.float32)
        for col in pressure_norm.columns:
            if col in pressure_stats:
                mu, sigma = pressure_stats[col]
                pressure_norm[col] = (pressure_norm[col] - mu) / (sigma + 1e-8)

        self.pressure_arr = pressure_norm.values
        self.sensor_cols = list(pressure_norm.columns)
        self.leak_arr = leak_df.values.astype(np.float32)
        self.leak_cols = list(leak_df.columns)

        self.sensor_col_to_node = {
            col: self.node_name_to_idx[col]
            for col in self.sensor_cols
            if col in self.node_name_to_idx
        }

        self.pipe_to_endpoints = pipe_endpoint_indices

        # no. sensors 
        T = len(pressure_df)
        self.valid_t = list(range(self.W - 1, T))
        self.T = T

    def __len__(self):
        return len(self.valid_t)

    def __getitem__(self, idx):
        t = self.valid_t[idx]

        window = self.pressure_arr[t - self.W + 1 : t + 1, :]
        pressure_node = torch.zeros(self.N, self.W, dtype=torch.float)

        for col_idx, col_name in enumerate(self.sensor_cols):
            if col_name in self.sensor_col_to_node:
                node_idx = self.sensor_col_to_node[col_name]
                pressure_node[node_idx, :] = torch.from_numpy( window[:, col_idx].copy() )

        leak_flows = self.leak_arr[t, :]
        n_active_any = int((leak_flows > FLOW_NOISE_FLOOR).sum())
        n_active_bursts = int((leak_flows > BURST_THRESHOLD).sum())
        y_det = torch.tensor(1.0 if n_active_bursts > 0 else 0.0)
        active_burst_indices = np.where(leak_flows > BURST_THRESHOLD)[0]

        if len(active_burst_indices) > 0:

            # init large dist
            dist_to_pipe = torch.ones(self.N, dtype=torch.float) * INF_DIST

            for pipe_idx in active_burst_indices:
                pipe_name = self.leak_cols[pipe_idx]
                if pipe_name not in self.pipe_to_endpoints:
                    continue
                if pipe_name in self.pipe_to_dist:
                    dist_array = torch.from_numpy(self.pipe_to_dist[pipe_name])
                    dist_to_pipe = torch.min(dist_to_pipe, dist_array)
                else:
                    u_idx, v_idx = self.pipe_to_endpoints[pipe_name]
                    fallback = torch.ones(self.N, dtype=torch.float) * INF_DIST
                    fallback[u_idx] = 0.0
                    fallback[v_idx] = 0.0
                    dist_to_pipe = torch.min(dist_to_pipe, fallback)

            # soft label
            dist_clamped = torch.clamp(dist_to_pipe, max=float(TOLERANCE_HOPS + 1))
            y_loc = torch.exp(-dist_clamped / DECAY)
            y_loc[dist_to_pipe > TOLERANCE_HOPS] = 0.0  # assihn zero above tol hops
            y_loc = y_loc / (y_loc.max() + 1e-8)
            dist_to_pipe = torch.clamp(dist_to_pipe, max=10.0)

        else:
            y_loc = torch.zeros(self.N, dtype=torch.float)
            dist_to_pipe = torch.ones(self.N, dtype=torch.float) * INF_DIST

        sample = Data(
            x = self.x_base.clone(),
            edge_index = self.edge_index.clone(),
            edge_attr = self.ea_base.clone(),
            pressure = pressure_node,
            y_det = y_det,
            y_loc = y_loc,
            dist_to_pipe = dist_to_pipe,
            t = torch.tensor(t, dtype=torch.long),
            n_active_pipes = torch.tensor(n_active_any, dtype=torch.long),
            n_active_bursts_field= torch.tensor(n_active_bursts, dtype=torch.long),
        )
        return sample


def compute_normalisation_stats(graph_dict: dict, pressure_df: pd.DataFrame, leak_df: pd.DataFrame):
    x  = graph_dict['data'].x.numpy()
    ea = graph_dict['data'].edge_attr.numpy()

    node_stats = {}
    for i in range(x.shape[1]):
        mu = float(x[:, i].mean())
        std = float(x[:, i].std()) + 1e-8
        node_stats[i] = (mu, std)

    edge_stats = {}
    for i in range(ea.shape[1]):
        vals = ea[:, i]
        nonzero = vals[vals != 0.0]
        if len(nonzero) > 0:
            mu = float(nonzero.mean())
            std = float(nonzero.std()) + 1e-8
        else:
            mu, std = 0.0, 1.0
        edge_stats[i] = (mu, std)

    pressure_stats = {}
    for col in pressure_df.columns:
        vals = pressure_df[col].values.astype(float)
        mu = float(vals.mean())
        std = float(vals.std()) + 1e-8
        pressure_stats[col] = (mu, std)

    return node_stats, edge_stats, pressure_stats
