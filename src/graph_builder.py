import wntr
import torch
import numpy as np
from torch_geometric.data import Data
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path


def compute_node_to_pipe_distances(edge_index, N, pipe_endpoint_indices):
    # adjacency matrix
    adj = np.zeros((N, N), dtype=bool)
    for i in range(edge_index.shape[1]):
        u = edge_index[0, i].item()
        v = edge_index[1, i].item()
        adj[u, v] = True
        adj[v, u] = True
    
    # distance matrix
    dist_matrix = shortest_path(csr_matrix(adj), directed=False, unweighted=True)
    dist_matrix[np.isinf(dist_matrix)] = 1e9
    
    # distince to pipe
    pipe_to_dist = {}
    for pipe_name, (u_end, v_end) in pipe_endpoint_indices.items():
        dist_to_pipe = np.minimum(dist_matrix[:, u_end], dist_matrix[:, v_end])
        pipe_to_dist[pipe_name] = dist_to_pipe.astype(np.float32)
    
    return pipe_to_dist


def build_graph(inp_path: str, sensor_nodes: list):
    wn = wntr.network.WaterNetworkModel(inp_path)

    node_names = sorted(wn.node_name_list)
    node_name_to_idx = {name: i for i, name in enumerate(node_names)}
    N = len(node_names)

    elevation = np.zeros(N, dtype=np.float32)
    base_demand = np.zeros(N, dtype=np.float32)

    # get node attributes
    for name in node_names:
        idx  = node_name_to_idx[name]
        node = wn.get_node(name)
        if hasattr(node, 'elevation') and node.elevation is not None:
            elevation[idx] = float(node.elevation)
        if hasattr(node, 'demand_timeseries_list'):
            bd = sum(
                d.base_value for d in node.demand_timeseries_list
                if d.base_value is not None
            )
            base_demand[idx] = float(bd)

    x = torch.tensor(np.stack([elevation, base_demand], axis=1), dtype=torch.float)

    edge_index_list = []
    edge_attr_list = []
    pipe_endpoint_indices = {}

    # get edge attributes
    for pipe_name, pipe in wn.pipes():
        u_idx = node_name_to_idx[pipe.start_node_name]
        v_idx = node_name_to_idx[pipe.end_node_name]

        length = float(pipe.length) 
        diameter = float(pipe.diameter) * 1000
        roughness = float(pipe.roughness)

        feat = [length, diameter, roughness]

        edge_index_list += [[u_idx, v_idx], [v_idx, u_idx]]
        edge_attr_list += [feat, feat]
        pipe_endpoint_indices[pipe_name] = (u_idx, v_idx)

    # get pumps
    for _, pump in wn.pumps():
        u = node_name_to_idx[pump.start_node_name]
        v = node_name_to_idx[pump.end_node_name]
        edge_index_list += [[u, v], [v, u]]
        edge_attr_list += [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    # getvalves
    for _, valve in wn.valves():
        u = node_name_to_idx[valve.start_node_name]
        v = node_name_to_idx[valve.end_node_name]
        edge_index_list += [[u, v], [v, u]]
        edge_attr_list += [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
    edge_attr = torch.tensor(edge_attr_list, dtype=torch.float)
    E_directed = edge_index.shape[1]

    # get node-pipe distances 
    edge_index_np = edge_index.numpy()
    pipe_to_dist = compute_node_to_pipe_distances(edge_index_np, N, pipe_endpoint_indices)

    # sensor names
    sensor_indices = [node_name_to_idx[s] for s in sensor_nodes if s in node_name_to_idx]

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.num_nodes = N

    print(f"Graph built: {N} nodes, {E_directed // 2} undirected edges, {len(sensor_indices)} sensors")

    return {
        'data': data,
        'node_names': node_names,
        'node_name_to_idx': node_name_to_idx,
        'sensor_indices': sensor_indices,
        'pipe_endpoint_indices': pipe_endpoint_indices,
        'pipe_to_dist': pipe_to_dist,
        'N': N,
        'E_undirected': E_directed // 2,
    }