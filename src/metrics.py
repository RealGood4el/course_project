import torch
from src.decoder import box_iou

class DetectionMetrics:
    def __init__(self, iou_threshold=0.5, score_threshold=0.5):
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.records = []
        self.num_gt = 0

    def update(self, predictions, ground_truth):
        if len(predictions) != len(ground_truth):
            raise ValueError('Число предсказаний и число ground truth не совпадает')
        for pred, truth in zip(predictions, ground_truth):
            truth = truth.detach().cpu()
            boxes, scores = pred['boxes'].detach().cpu(), pred['scores'].detach().cpu()
            self.num_gt += len(truth)
            matched = torch.zeros(len(truth), dtype=torch.bool)
            overlaps = box_iou(boxes, truth)
            for i in scores.argsort(descending=True, stable=True):
                tp = False
                if len(truth) and (~matched).any():
                    row = overlaps[i].masked_fill(matched, 0)
                    value, j = row.max(dim=0)
                    if value.item() >= self.iou_threshold:
                        matched[j] = True
                        tp = True
                self.records.append((float(scores[i]), int(tp)))


    def compute(self):
        records = sorted(self.records, key=lambda x: -x[0])
        chosen = [r for r in records if r[0] >= self.score_threshold]
        tp = sum(r[1] for r in chosen)
        fp = len(chosen) - tp
        fn = self.num_gt - tp
        precision = tp / max(tp+fp, 1)
        recall = tp / max(self.num_gt, 1)
        f1 = 2*precision*recall / max(precision+recall, 1e-12)
        ap = None if self.num_gt == 0 else 0.0
        if self.num_gt and records:
            flags = torch.tensor([r[1] for r in records], dtype=torch.float64)
            cumulative = flags.cumsum(0)
            recalls = cumulative / self.num_gt
            precisions = cumulative / torch.arange(1, len(records)+1, dtype=torch.float64)

            envelope = precisions.flip(0).cummax(0).values.flip(0)
            levels = torch.linspace(0, 1, 101, dtype=torch.float64)
            indexes = torch.searchsorted(recalls, levels)
            padded = torch.cat((envelope, torch.zeros(1, dtype=torch.float64)))
            ap = padded[indexes].mean().item()
        return {'ap50': ap,'precision': precision, 'recall': recall, 'f1': f1, 'tp': tp, 'fp': fp, 'fn': fn, 'gt': self.num_gt}
