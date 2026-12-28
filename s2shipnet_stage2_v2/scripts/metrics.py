"""Single-class, score-ordered, one-to-one IoU matching; 101-point AP50."""
import numpy as np
from ..models.sgplg import box_iou


def measure(predictions, ground_truth, iou=0.5):
    if set(predictions)!=set(ground_truth):
        raise ValueError('Prediction/annotation IDs differ')
    targets=sum(len(v) for v in ground_truth.values())
    events=[]
    for rid,boxes in predictions.items():
        matched=set()
        gt=ground_truth[rid]
        for p in sorted(boxes,key=lambda b:-b['score']):
            opts=[(box_iou(p['xyxy'],g),i) for i,g in enumerate(gt) if i not in matched]
            overlap,idx=max(opts,default=(0.0,-1))
            hit=overlap>=iou and idx>=0
            if hit:
                matched.add(idx)
            events.append((float(p['score']),int(hit)))
    events.sort(key=lambda e:-e[0])
    tp=sum(e[1] for e in events); fp=len(events)-tp; fn=targets-tp
    p=tp/max(tp+fp,1); r=tp/max(targets,1)
    f1=2*p*r/max(p+r,1e-12)
    if targets and events:
        hits=np.cumsum([e[1] for e in events]); rec=hits/targets
        prec=hits/np.arange(1,len(events)+1)
        ap=float(np.mean([prec[rec>=t].max(initial=0) for t in np.linspace(0,1,101)]))
    else:
        ap=0.0
    return {'images':len(ground_truth),'gt_boxes':targets,'predicted_boxes':len(events),
            'tp':tp,'fp':fp,'fn':fn,'precision':p,'recall':r,'f1':f1,'ap50':ap}
