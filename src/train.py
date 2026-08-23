import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, roc_curve


def distance_weighted_bce_loss(logits: torch.Tensor, soft_targets: torch.Tensor, distances: torch.Tensor, sigma: float = 2.0, max_dist: float = 6.0):

    mask = distances <= max_dist
    if mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device)
    
    logits = logits[mask]
    soft_targets = soft_targets[mask]
    distances = distances[mask]
    
    weights = torch.exp(-distances / sigma)

    # normalise weights
    weights = weights / (weights.mean() + 1e-8)
    
    loss_per_node = F.binary_cross_entropy_with_logits(logits, soft_targets, reduction='none')
    loss = (loss_per_node * weights).sum() / (weights.sum() + 1e-8)

    return loss


def negative_localisation_loss(logits: torch.Tensor, reduction: str = 'mse'):
    if reduction == 'mse':
        return F.mse_loss(logits, torch.zeros_like(logits))
    elif reduction == 'bce':
        return F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
    else:
        print(f"Use valid reduction string: {reduction}")


def train_epoch(model: torch.nn.Module, loader: object,optimiser: torch.optim.Optimizer,
        sensor_indices: list, w_pos: float = 1.0, junction_mask:  torch.Tensor = None, device: str = 'cpu' ):
    
    model.train()
    total_loss_sum = 0.0
    det_loss_sum = 0.0
    loc_loss_sum = 0.0
    n_batches = 0
    pos_weight = torch.tensor([w_pos], device=device)

    for batch in loader:
        batch = batch.to(device)
        optimiser.zero_grad()

        y_det_logit, y_loc_logit = model(batch, sensor_indices)

        # detection
        y_det_true = batch.y_det.float().view(-1, 1)
        det_loss = F.binary_cross_entropy_with_logits(
            y_det_logit, y_det_true,
            pos_weight=pos_weight,
        )

        # localisation
        B = y_det_true.shape[0]
        leak_loss_sum = torch.tensor(0.0, device=device)
        n_leak = 0
        nonleak_loss_sum = torch.tensor(0.0, device=device)
        n_nonleak = 0
        jmask = junction_mask.to(device) if junction_mask is not None else None

        for b in range(B):
            node_mask = (batch.batch == b)
            loc_logits_b = y_loc_logit[node_mask]
            
            if jmask is not None:
                loc_logits_b = loc_logits_b[jmask]

            if y_det_true[b].item() > 0.5:
                targets_b = batch.y_loc[node_mask]
                distances_b = batch.dist_to_pipe[node_mask] if hasattr(batch, 'dist_to_pipe') else torch.ones_like(loc_logits_b) * 0.1

                if jmask is not None:
                    targets_b = targets_b[jmask]
                    distances_b = distances_b[jmask]

                loss_b = distance_weighted_bce_loss(loc_logits_b, targets_b, distances_b)
                leak_loss_sum += loss_b
                n_leak += 1

            else:
                loss_b = negative_localisation_loss(loc_logits_b, reduction='mse')
                nonleak_loss_sum += loss_b
                n_nonleak += 1

        leak_avg = leak_loss_sum / max(n_leak, 1)
        nonleak_avg = nonleak_loss_sum / max(n_nonleak, 1)
        loc_loss = leak_avg + 0.01 * nonleak_avg

        # calc loss
        loss = det_loss + 2.0 * loc_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()

        total_loss_sum += loss.item()
        det_loss_sum += det_loss.item()
        loc_loss_sum += loc_loss.item()
        n_batches += 1

    n = max(n_batches, 1)
    return total_loss_sum / n, det_loss_sum / n, loc_loss_sum / n


def compute_val_loss( model: torch.nn.Module, loader: object, sensor_indices: list,
        w_pos: float = 1.0, junction_mask: torch.Tensor = None, device: str = 'cpu'):

    model.eval()
    total = 0.0
    n = 0
    pos_weight = torch.tensor([w_pos], device=device)
    jmask = junction_mask.to(device) if junction_mask is not None else None

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            y_det_logit, y_loc_logit = model(batch, sensor_indices)

            y_det_true = batch.y_det.float().view(-1, 1)
            det_loss   = F.binary_cross_entropy_with_logits(y_det_logit, y_det_true, pos_weight=pos_weight)

            B = y_det_true.shape[0]
            loc_loss = torch.tensor(0.0, device=device)
            n_leak   = 0

            for b in range(B):
                node_mask = (batch.batch == b)
                loc_logits_b = y_loc_logit[node_mask]
                
                if jmask is not None:
                    loc_logits_b = loc_logits_b[jmask]
                
                if y_det_true[b].item() > 0.5:
                    targets_b = batch.y_loc[node_mask]
                    if hasattr(batch, 'dist_to_pipe'):
                        distances_b = batch.dist_to_pipe[node_mask]
                    else:
                        distances_b = torch.ones_like(loc_logits_b) * 0.1
                    
                    if jmask is not None:
                        targets_b = targets_b[jmask]
                        distances_b = distances_b[jmask]
                    
                    if len(loc_logits_b) == 0:
                        continue
                    
                    loss_b = distance_weighted_bce_loss(loc_logits_b, targets_b, distances_b)
                    loc_loss = loc_loss + loss_b
                    n_leak += 1
                else:
                    loss_b = negative_localisation_loss(loc_logits_b, reduction='mse')
                    loc_loss = loc_loss + 0.1 * loss_b
                    n_leak += 1

            if n_leak > 0:
                loc_loss = loc_loss / n_leak

            total += (det_loss + loc_loss).item()
            n += 1

    return total / max(n, 1)


def evaluate_detection(model: torch.nn.Module, loader: object, sensor_indices: list, device: str = 'cpu'):
    model.eval()
    all_probs = []
    all_true  = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            y_det_logit, _ = model(batch, sensor_indices)
            probs = torch.sigmoid(y_det_logit).squeeze(-1).cpu().numpy()
            true  = batch.y_det.cpu().numpy()
            all_probs.extend(np.atleast_1d(probs).tolist())
            all_true.extend(np.atleast_1d(true).tolist())

    all_probs = np.array(all_probs)
    all_true  = np.array(all_true)

    n_classes = len(np.unique(all_true))
    if n_classes < 2:
        return {'auc_roc': float('nan'), 'f1': float('nan'),
                'precision': float('nan'), 'recall': float('nan'),
                'threshold': 0.5, 'n_clean': int((all_true == 0).sum()),
                'n_leak': int((all_true == 1).sum())}

    fpr, tpr, thresholds = roc_curve(all_true, all_probs)
    j_idx = int(np.argmax(tpr - fpr))
    best_threshold = float(thresholds[j_idx])

    preds = (all_probs >= best_threshold).astype(int)

    return {
        'auc_roc': float(roc_auc_score(all_true, all_probs)),
        'f1': float(f1_score(all_true, preds, zero_division=0)),
        'precision': float(precision_score(all_true, preds, zero_division=0)),
        'recall': float(recall_score(all_true, preds, zero_division=0)),
        'threshold': best_threshold,
        'n_clean': int((all_true == 0).sum()),
        'n_leak': int((all_true == 1).sum()),
    }


def evaluate_localisation(model: torch.nn.Module, loader: object, sensor_indices: list, junction_mask: torch.Tensor = None,
        device: str = 'cpu', k_values: list = [1, 3, 5, 10]):

    model.eval()
    results_by_k = {k: [] for k in k_values}
    results_by_k_tolerant = {k: [] for k in k_values}
    mtd_ranks = []
    n_skipped = 0

    jmask_device = junction_mask.to(device) if junction_mask is not None else None
    jmask_cpu = jmask_device.cpu() if jmask_device is not None else None

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            y_det_logit, y_loc_logit = model(batch, sensor_indices)
            y_det_prob = torch.sigmoid(y_det_logit)
            B = int(batch.y_det.shape[0])

            for b in range(B):
                det_prob_b = y_det_prob[b].item() 

                if det_prob_b < 0.5:
                    n_skipped += 1
                    continue

                node_mask = (batch.batch == b)
                loc_logits_b = y_loc_logit[node_mask]

                # soft gating
                loc_logits_b = loc_logits_b * (0.5 + 0.5 * det_prob_b)

                loc_logits_b = loc_logits_b.cpu()
                loc_labels_b = batch.y_loc[node_mask].cpu()

                if jmask_cpu is not None:
                    loc_logits_b = loc_logits_b[jmask_cpu]
                    loc_labels_b = loc_labels_b[jmask_cpu]

                ranked = loc_logits_b.argsort(descending=True)

                # strict Top-K
                strict_nodes = (loc_labels_b > 0.99).nonzero(as_tuple=True)[0]
                if len(strict_nodes) == 0:
                    n_skipped += 1
                    continue

                for k in k_values:
                    top_k_set = set(ranked[:k].tolist())
                    correct   = any(n.item() in top_k_set for n in strict_nodes)
                    results_by_k[k].append(float(correct))

                # tolerant Top-K
                tolerant_nodes = (loc_labels_b > 0.01).nonzero(as_tuple=True)[0]
                for k in k_values:
                    top_k_set = set(ranked[:k].tolist())
                    correct_t = any(n.item() in top_k_set for n in tolerant_nodes)
                    results_by_k_tolerant[k].append(float(correct_t))

                # mtd rank
                ranks = [int((ranked == n).nonzero(as_tuple=True)[0].item()) for n in strict_nodes]
                mtd_ranks.append(float(min(ranks)))

    metrics = {}
    for k in k_values:
        metrics[f'top{k}_acc'] = float(np.mean(results_by_k[k])) if results_by_k[k] else 0.0
        metrics[f'top{k}_acc_tolerant'] = float(np.mean(results_by_k_tolerant[k])) if results_by_k_tolerant[k] else 0.0

    metrics['mtd_rank'] = float(np.mean(mtd_ranks)) if mtd_ranks else 0.0
    metrics['n_evaluated'] = sum(len(v) for v in results_by_k.values()) // len(k_values)
    metrics['n_skipped'] = n_skipped

    return metrics