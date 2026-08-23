import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv, global_mean_pool


class TemporalEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 64, window_size: int = 24):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=hidden_dim, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=5, padding=2)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = x.unsqueeze(1)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        return x.squeeze(-1)


class LeakGNN(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        node_feat_dim: int = 2,
        edge_feat_dim: int = 3,
        window_size: int = 24,
        hidden_dim: int = 64,
        dropout: float = 0.3,
        ablation_mask: dict = None,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.ablation_mask = ablation_mask or {}
        self.temporal_encoder = TemporalEncoder(hidden_dim, window_size)
        self.node_encoder = nn.Linear(node_feat_dim, hidden_dim)

        ## nnconv layers 1-4
        nn1 = nn.Sequential(nn.Linear(edge_feat_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim * hidden_dim))
        self.conv1 = NNConv(hidden_dim, hidden_dim, nn1, aggr='mean')

        nn2 = nn.Sequential(nn.Linear(edge_feat_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim * hidden_dim))
        self.conv2 = NNConv(hidden_dim, hidden_dim, nn2, aggr='mean')

        nn3 = nn.Sequential(nn.Linear(edge_feat_dim, hidden_dim),nn.ReLU(),nn.Linear(hidden_dim, hidden_dim * hidden_dim))
        self.conv3 = NNConv(hidden_dim, hidden_dim, nn3, aggr='mean')

        nn4 = nn.Sequential(nn.Linear(edge_feat_dim, hidden_dim),nn.ReLU(),nn.Linear(hidden_dim, hidden_dim * hidden_dim))
        self.conv4 = NNConv(hidden_dim, hidden_dim, nn4, aggr='mean')

        self.dropout = nn.Dropout(dropout)
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.layer_norm3 = nn.LayerNorm(hidden_dim)
        self.layer_norm4 = nn.LayerNorm(hidden_dim)

        # det & loc heads
        self.det_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Linear(hidden_dim // 2, 1))
        self.loc_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Linear(hidden_dim // 2, 1))

    def apply_ablation(self, x: torch.Tensor, edge_attr: torch.Tensor):
        if 'node' in self.ablation_mask and self.ablation_mask['node']:
            x = x.clone()
            for i in self.ablation_mask['node']:
                x[:, i] = 0.0

        if 'edge' in self.ablation_mask and self.ablation_mask['edge']:
            edge_attr = edge_attr.clone()
            for i in self.ablation_mask['edge']:
                edge_attr[:, i] = 0.0

        return x, edge_attr

    def _get_batched_sensor_indices(self, batch:torch.Tensor, sensor_indices: list, N_per_graph:int):
        device = batch.device
        B = int(batch.max().item()) + 1
        offsets = torch.arange(B, device=device) * N_per_graph 
        sensor_t = torch.tensor(sensor_indices, dtype=torch.long, device=device)
        global_idx = (offsets.unsqueeze(1) + sensor_t.unsqueeze(0)).reshape(-1)

        return global_idx

    def forward(self, data: object, sensor_indices: list):
        x = data.x 
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        pressure = data.pressure

        if hasattr(data, 'batch') and data.batch is not None:
            batch = data.batch
        else:
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)

        x, edge_attr = self.apply_ablation(x, edge_attr)
        h_init = self.node_encoder(x)
        all_sensor_idx = self._get_batched_sensor_indices(batch, sensor_indices, self.num_nodes)
        pressure_sensor = pressure[all_sensor_idx]
        
        h_temp = self.temporal_encoder(pressure_sensor)
        h_init = h_init.clone()
        h_init[all_sensor_idx] += h_temp

        # layer 1
        h1 = self.conv1(h_init, edge_index, edge_attr)
        h1 = F.relu(h1)
        h1 = self.dropout(h1)
        h1 = self.layer_norm1(h1 + h_init)

        # layer 2
        h2 = self.conv2(h1, edge_index, edge_attr)
        h2 = F.relu(h2)
        h2 = self.dropout(h2)
        h2 = self.layer_norm2(h2 + h1)

        # layer 3
        h3 = self.conv3(h2, edge_index, edge_attr)
        h3 = F.relu(h3)
        h3 = self.dropout(h3)
        h3 = self.layer_norm3(h3 + h2)

        # layer 4
        h4 = self.conv4(h3, edge_index, edge_attr)
        h4 = F.relu(h4)
        h4 = self.dropout(h4)
        h4 = self.layer_norm4(h4 + h3)

        
        h_graph     = global_mean_pool(h4, batch)
        y_det_logit = self.det_head(h_graph)
        y_loc_logit_raw = self.loc_head(h4).squeeze(-1)

        return y_det_logit, y_loc_logit_raw