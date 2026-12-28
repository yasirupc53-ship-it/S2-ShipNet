"""Label-independent SGPLG candidate generator. Input coordinates are normalized.
Feature activity and local feature contrast are combined with high-resolution
intensity/contrast. These are proposed intensity-based scattering proxies, not
calibrated physical backscatter or probabilities. No trained saliency head.
"""
import numpy as np


def robust_scale(x, low=50, high=99.5):
    x = np.asarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite saliency map")
    a,b = np.percentile(x, [low,high])
    if b-a < 1e-8:
        a,b = float(x.min()),float(x.max())
    if b-a < 1e-8:
        return np.zeros_like(x)
    return np.clip((x-a)/(b-a),0,1).astype(np.float32)


def saliency_maps(image, features):
    import cv2
    im = np.asarray(image,dtype=np.float32)
    f = np.asarray(features,dtype=np.float32)
    if im.shape != (1024,1024) or f.shape != (192,64,64):
        raise ValueError(f"Unexpected image/feature shape: {im.shape}, {f.shape}")
    if not np.isfinite(f).all() or not np.isfinite(im).all():
        raise ValueError("Nonfinite image or encoder output")
    if im.min()<0 or im.max()>1:
        raise ValueError("Expected [0,1] intensity")
    activity = np.sqrt(np.mean(f*f,axis=0))
    # Local context contrast in feature space: channel-wise difference from
    # a 5x5 spatial neighborhood, then RMS across channels.
    avg = np.stack([cv2.blur(channel,(5,5),borderType=cv2.BORDER_REFLECT_101)
                    for channel in f],axis=0)
    contrast = np.sqrt(np.mean((f-avg)**2,axis=0))
    feature = 0.5*robust_scale(activity) + 0.5*robust_scale(contrast)
    feature = cv2.resize(feature,(1024,1024),interpolation=cv2.INTER_LINEAR)
    # Two local context sizes: distinguish bright ship echoes from local sea/clutter.
    local = []
    for k in (31,81):
        mu = cv2.blur(im,(k,k),borderType=cv2.BORDER_REFLECT_101)
        sq = cv2.blur(im*im,(k,k),borderType=cv2.BORDER_REFLECT_101)
        sd = np.sqrt(np.maximum(sq-mu*mu,0))
        local.append(np.maximum(im-mu,0)/(sd+0.025))
    intensity = 0.55*robust_scale(im) + 0.45*robust_scale(np.maximum(*local))
    return feature.astype(np.float32),intensity.astype(np.float32)


def box_iou(a,b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0.0


def nms(boxes, threshold, maximum):
    out=[]
    for b in sorted(boxes,key=lambda x:(-x['score'],*x['xyxy'])):
        if all(box_iou(b['xyxy'],other['xyxy'])<=threshold for other in out):
            out.append(b)
            if len(out)>=maximum:
                break
    return out


def candidates(feature,intensity,profile,config):
    import cv2
    alpha=float(profile['feature_weight'])
    s=alpha*feature+(1-alpha)*intensity
    h,w=s.shape
    mask=(s>profile['threshold']).astype(np.uint8)
    for op,key in [(cv2.MORPH_OPEN,'opening'),(cv2.MORPH_CLOSE,'closing')]:
        k=profile[key]
        if k>1:
            kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k))
            mask=cv2.morphologyEx(mask,op,kernel)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    # Mean saliency of each connected component, including refined pixels.
    sums=np.bincount(labels.ravel(),weights=s.ravel(),minlength=n)
    proposals=[]
    for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
        if area<config['min_area'] or min(bw,bh)<config['min_side']:
            continue
        if bw*bh>h*w*config['max_box_fraction']:
            continue
        proposals.append({'xyxy':[float(x/w),float(y/h),float((x+bw)/w),float((y+bh)/h)],
                          'score': float(np.clip(sums[i]/area,0,1))})
    return nms(proposals,config['nms_iou'],config['max_candidates'])
