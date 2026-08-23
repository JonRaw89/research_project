import argparse
import sys
import json
import warnings
import torch

warnings.filterwarnings('ignore', message='TypedStorage is deprecated')
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

from torch_geometric.loader import DataLoader as PyGDataLoader
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

sys.path.insert(0, '.')
from torch.utils.data import WeightedRandomSampler
from src.graph_builder import build_graph
from src.dataset import BattLeDIMDataset, compute_normalisation_stats, BURST_THRESHOLD
from src.model import LeakGNN
from src.train import train_epoch, compute_val_loss, evaluate_localisation
from src.ablation import ABLATION_CONDITIONS


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=';', decimal=',')
    df = df.set_index(df.columns[0])
    return df


def evaluate_detection_with_threshold(model, loader, sensor_indices, device, threshold=None):
    model.eval()
    all_probs = []
    all_true = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            y_det_logit, _ = model(batch, sensor_indices)
            probs = torch.sigmoid(y_det_logit).squeeze(-1).cpu().numpy()
            true = batch.y_det.cpu().numpy()
            all_probs.extend(probs)
            all_true.extend(true)
            
    all_probs = np.array(all_probs)
    all_true = np.array(all_true)

    if len(np.unique(all_true)) < 2:
        print("WARN. Only one class in loader.")
        return {'auc_roc': np.nan, 'precision': np.nan, 'recall': np.nan, 'f1': np.nan, 'threshold': 0.5}

    auc = roc_auc_score(all_true, all_probs)

    if threshold is None:
        from sklearn.metrics import roc_curve
        fpr, tpr, thresholds = roc_curve(all_true, all_probs)
        j_idx = np.argmax(tpr - fpr)
        threshold = float(thresholds[j_idx])

    preds = (all_probs >= threshold).astype(int)
    precision = precision_score(all_true, preds, zero_division=0)
    recall = recall_score(all_true, preds, zero_division=0)
    f1 = f1_score(all_true, preds, zero_division=0)

    return {'auc_roc': auc, 'threshold': threshold, 'precision': precision, 'recall': recall, 'f1': f1}


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    condition = ABLATION_CONDITIONS[args.condition]
    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.job_id is not None:
        job_suffix = f"_job{args.job_id:04d}"
    else:
        job_suffix = ""

    print(f"{'='*60}")
    print(f"Condition {args.condition}: {condition['name']}  |  Seed: {args.seed}")
    print(f"Device: {device}")
    print(f"{'='*60}")

    print("Loading SCADA data...")
    p2018 = load_csv(data_dir/'2018'/'2018_SCADA_Pressures.csv')
    p2019 = load_csv(data_dir/'2019'/'2019_SCADA_Pressures.csv')
    l2018 = load_csv(data_dir/'2018'/'2018_Leakages.csv')
    l2019 = load_csv(data_dir/'2019'/'2019_Leakages.csv')

    sensor_nodes = list(p2018.columns)
    print(f"Sensor nodes: {len(sensor_nodes)}")

    # build graph 
    print("Building graph...")
    graph_dict = build_graph(str(data_dir / 'L-TOWN_Real.inp'), sensor_nodes)
    N = graph_dict['N']
    print(f"N={N}, S={len(graph_dict['sensor_indices'])}")

    STEPS_PER_YEAR = 105120

    # det holdout
    if args.holdout_start is not None and args.holdout_end is not None:
        H_start = args.holdout_start
        H_end = args.holdout_end
        buffer = args.holdout_buffer

        train_end = H_start - buffer
        val_start = H_end + buffer
        val_end = STEPS_PER_YEAR

        if train_end < 0:
            raise ValueError(f"Holdout start too close to start")
        if val_start > val_end:
            raise ValueError(f"Holdout end too close to end")

        print(f"Custom holdout: steps {H_start} to {H_end-1} (buffer={buffer})")
        print(f"Training: steps 0 to {train_end-1} ({train_end} steps)")
        print(f"Validation: steps {val_start} to {val_end-1} ({val_end - val_start} steps)")

        p_holdout = p2018.iloc[H_start:H_end]
        l_holdout = l2018.iloc[H_start:H_end]
        p_train = p2018.iloc[0:train_end] if train_end > 0 else pd.DataFrame()
        l_train = l2018.iloc[0:train_end] if train_end > 0 else pd.DataFrame()
        p_val = p2018.iloc[val_start:val_end]
        l_val = l2018.iloc[val_start:val_end]

    # default
    else:
        H_end = 20000
        H_start = 0
        buffer = 0
        train_end = H_end
        val_start = int(STEPS_PER_YEAR * 10 / 12)
        val_end = STEPS_PER_YEAR

        print(f"Default holdout: first {H_end} steps (no buffer)")
        print(f"Training: steps {H_end} to {val_start-1}")
        print(f"Validation: steps {val_start} to {val_end-1}")

        p_holdout = p2018.iloc[:H_end]
        l_holdout = l2018.iloc[:H_end]
        p_train = p2018.iloc[H_end:val_start]
        l_train = l2018.iloc[H_end:val_start]
        p_val = p2018.iloc[val_start:val_end]
        l_val = l2018.iloc[val_start:val_end]

    if len(p_train) == 0:
        raise ValueError("Training set empty.")
    if len(p_val) == 0:
        raise ValueError("Validation set empty.")
    if len(p_val) < 24:
        print(f"Warning: Validation set has only {len(p_val)} steps - requires 24.")

    holdout_burst = int((l_holdout.values > BURST_THRESHOLD).any(axis=1).sum())
    holdout_nonburst = len(l_holdout) - holdout_burst
    print(f"Detection holdout: {len(l_holdout)} steps ({holdout_nonburst} non-burst, {holdout_burst} burst)")

    n_train_burst = int((l_train.values > BURST_THRESHOLD).any(axis=1).sum())
    n_train_nonburst = len(l_train) - n_train_burst
    print(f"Train: {len(p_train)} steps ({n_train_nonburst} non-burst, {n_train_burst} burst)")
    print(f"Val: {len(p_val)} steps (loss-based early stopping)")
    print(f"Test: {len(p2019)} steps (2019)")

    node_stats, edge_stats, pressure_stats = compute_normalisation_stats(graph_dict, p_train, l_train)
    non_junctions = [n for n in ['R1', 'R2', 'T1'] if n in graph_dict['node_name_to_idx']]
    junction_mask = torch.ones(N, dtype=torch.bool)

    for name in non_junctions:
        junction_mask[graph_dict['node_name_to_idx'][name]] = False
    print(f"Junction mask: {junction_mask.sum().item()} junctions (excluded: {non_junctions})")

    pipe_to_dist = graph_dict.get('pipe_to_dist', {})

    common = dict(
        graph_dict=graph_dict,
        sensor_nodes=sensor_nodes,
        pipe_endpoint_indices=graph_dict['pipe_endpoint_indices'],
        node_stats=node_stats,
        edge_stats=edge_stats,
        pressure_stats=pressure_stats,
        window_size=24,
        pipe_to_dist=pipe_to_dist,
    )
    
    holdout_ds = BattLeDIMDataset(p_holdout, l_holdout, **common)
    train_ds = BattLeDIMDataset(p_train, l_train, **common)
    val_ds = BattLeDIMDataset(p_val, l_val, **common)
    test_ds = BattLeDIMDataset(p2019, l2019, **common)

    W = 24
    train_leak_vals = l_train.values[W - 1:]
    burst_mask = (train_leak_vals > BURST_THRESHOLD).any(axis=1)
    n_burst_train = int(burst_mask.sum())
    n_nonburst_train = int((~burst_mask).sum())
    print(f"Sampler: {n_burst_train} burst / {n_nonburst_train} non-burst valid steps (ratio ~{n_nonburst_train // max(n_burst_train, 1)}:1)")

    sample_weights = np.where(burst_mask, 1.0 / max(n_burst_train, 1), 1.0 / max(n_nonburst_train, 1))
    sampler = WeightedRandomSampler(weights=torch.DoubleTensor(sample_weights), num_samples=len(train_ds), replacement=True)
    train_loader = PyGDataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=2)
    val_loader = PyGDataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2)
    holdout_loader = PyGDataLoader(holdout_ds, batch_size=64, shuffle=False, num_workers=2)
    test_loader = PyGDataLoader(test_ds, batch_size=64, shuffle=False, num_workers=2)
    model = LeakGNN(
        num_nodes=N,
        node_feat_dim=2,
        edge_feat_dim=3,
        window_size=24,
        hidden_dim=64,
        dropout=0.3,
        ablation_mask=condition['mask'],
    ).to(device)

    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    sensor_indices = graph_dict['sensor_indices']
    w_pos = 1.0
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    patience = 10
    best_state = None
    history = []
    max_epochs = args.max_epochs

    print(f"\nTraining (max {max_epochs} epochs, patience={patience} on val_loss)...")

    for epoch in range(max_epochs):
        train_total, train_det, train_loc = train_epoch(
            model, train_loader, optimiser, sensor_indices,
            w_pos=w_pos, junction_mask=junction_mask, device=device,
        )
        val_loss = compute_val_loss(
            model, val_loader, sensor_indices,
            w_pos=w_pos, junction_mask=junction_mask, device=device,
        )

        print(f"  Ep {epoch+1:2d} | train_total={train_total:.4f} (det={train_det:.4f} loc={train_loc:.4f}) | val_loss={val_loss:.4f}" +
              (" <- best" if val_loss < best_val_loss else ""))

        history.append({'epoch': epoch, 'train_total': train_total, 'train_det': train_det, 'train_loc': train_loc, 'val_loss': val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1} (best: epoch {best_epoch+1}, val_loss={best_val_loss:.4f})")
                break

    model.load_state_dict(best_state)
    model.to(device)

    print(f"\nEvaluating best checkpoint (epoch {best_epoch+1})...")

    # Detection
    if holdout_burst == 0 or holdout_nonburst == 0:
        print("  WARNING: Holdout set has only one class. Using validation set for threshold tuning.")
        threshold_loader = val_loader
    else:
        threshold_loader = holdout_loader

    threshold_metrics = evaluate_detection_with_threshold(model, threshold_loader, sensor_indices, device, threshold=None)
    best_threshold = threshold_metrics['threshold']
    print(f"  Threshold from {'holdout' if threshold_loader == holdout_loader else 'validation'}: {best_threshold:.4f}")

    # Evaluate test set
    test_metrics = evaluate_detection_with_threshold(model, test_loader, sensor_indices, device, threshold=best_threshold)
    print(f"  Detection (2019 test) — AUC:{test_metrics['auc_roc']:.3f}  F1:{test_metrics['f1']:.3f}  "
          f"Precision:{test_metrics['precision']:.3f}  Recall:{test_metrics['recall']:.3f}")

    # Localalisation
    loc_metrics = evaluate_localisation(
        model, test_loader, sensor_indices,
        junction_mask=junction_mask, device=device,
        k_values=[1, 3, 5, 10],
    )
    print(f"Localisation (2019) — Top1:{loc_metrics['top1_acc']:.3f}  Top5:{loc_metrics['top5_acc']:.3f}  "
          f"Top10:{loc_metrics['top10_acc']:.3f}  MTD-rank:{loc_metrics['mtd_rank']:.1f}")

    model.eval()
    raw_probs, raw_true = [], []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            y_det_logit, _ = model(batch, sensor_indices)
            probs = torch.sigmoid(y_det_logit).squeeze(-1).cpu().numpy()
            true = batch.y_det.cpu().numpy()
            raw_probs.extend(np.atleast_1d(probs).tolist())
            raw_true.extend(np.atleast_1d(true).tolist())

    npz_fname = results_dir / f"c{args.condition:02d}_s{args.seed}{job_suffix}_det_preds.npz"
    np.savez(npz_fname, y_prob=np.array(raw_probs, dtype=np.float32), y_true=np.array(raw_true, dtype=np.float32))
    print(f"Saved raw detection predictions: {npz_fname}")

    ckpt_fname = results_dir / f"c{args.condition:02d}_s{args.seed}{job_suffix}_model.pt"
    torch.save({
        'model_state_dict': best_state,
        'condition': args.condition,
        'condition_name': condition['name'],
        'seed': args.seed,
        'best_epoch': best_epoch,
        'N_nodes': N,
        'hidden_dim': 64,
        'gnn_layers': 3,
    }, ckpt_fname)
    print(f"Saved model checkpoint: {ckpt_fname}")

    result = {
        'condition': args.condition,
        'condition_name': condition['name'],
        'ablation_mask': condition['mask'],
        'seed': args.seed,
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'w_pos': w_pos,
        'detection': test_metrics,
        'detection_threshold_source': 'holdout' if threshold_loader == holdout_loader else 'validation',
        'localisation': loc_metrics,
        'history': history,
        'n_train': len(train_ds),
        'n_val': len(val_ds),
        'n_holdout': len(holdout_ds),
        'det_eval_set': '2019_test',
        'n_test': len(test_ds),
        'N_nodes': N,
        'timestamp': datetime.now().isoformat(),
    }

    fname = results_dir / f"c{args.condition:02d}_s{args.seed}{job_suffix}.json"
    with open(fname, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"Saved metrics: {fname}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--condition', type=int, required=True, choices=range(1, 8))
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--data_dir', default='data')
    parser.add_argument('--results_dir', default='results')
    parser.add_argument('--max_epochs', type=int, default=50)
    parser.add_argument('--holdout_start', type=int, default=None)
    parser.add_argument('--holdout_end', type=int, default=None)
    parser.add_argument('--holdout_buffer', type=int, default=24)
    parser.add_argument('--job_id', type=int, default=None)
    main(parser.parse_args())