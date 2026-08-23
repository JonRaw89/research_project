
ABLATION_CONDITIONS = {
    1: {'name': 'Full Model', 'mask': {}},
    2: {'name': '-Elevation', 'mask': {'node': [0]}},
    3: {'name': '-BaseDemand', 'mask': {'node': [1]}},
    4: {'name': '-Length', 'mask': {'edge': [0]}},
    5: {'name': '-Diameter', 'mask': {'edge': [1]}},
    6: {'name': '-Roughness', 'mask': {'edge': [2]}},
    7: {'name': 'TopologyOnly', 'mask': {'node': [0, 1], 'edge': [0, 1, 2]}},
}
SEEDS = [42, 123, 456]
CONDITIONS = [1, 1,  1,  2, 2,  2,  3, 3,  3,  4, 4,  4,  5, 5,  5,  6, 6,  6,  7, 7,  7]
SEED_LIST = [42,123,456,42,123,456,42,123,456,42,123,456,42,123,456,42,123,456,42,123,456]
