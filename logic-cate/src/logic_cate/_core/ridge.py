"""Fold-local standardized ridge fits and batched candidate scoring."""
import numpy as np



def scaled(z, w):
    center = np.average(z, axis=0, weights=w)
    scale = np.maximum(np.sqrt(np.average((z-center)**2, axis=0, weights=w)), 1e-8)
    return (z-center)/scale, center, scale


def arm_fit(z, y, w, *, alpha):
    xm = np.average(z, axis=0, weights=w); ym = np.average(y, weights=w)
    xc = z-xm
    beta = np.linalg.solve((xc.T*w)@xc/w.sum()+alpha*np.eye(z.shape[1]),
                           xc.T@(w*(y-ym))/w.sum())
    return float(ym-xm@beta), beta


def fit(z, residual, treatment, sample_weight=None, *, alpha):
    z = np.asarray(z, float)
    if z.ndim == 1: z = z[:, None]
    w = np.ones(len(z)) if sample_weight is None else np.asarray(sample_weight,float)
    zz, center, scale = scaled(z,w)
    arms=[]
    for a in (0,1):
        ix=np.asarray(treatment)==a
        b, beta=arm_fit(zz[ix],np.asarray(residual)[ix],w[ix],alpha=alpha)
        raw=beta/scale;arms.append((b-center@raw,raw))
    return float(arms[0][0]),tuple(arms[0][1]),float(arms[1][0]-arms[0][0]),tuple(arms[1][1]-arms[0][1])


def control(z, residual, sample_weight=None, *, alpha):
    z=np.asarray(z,float)
    if z.ndim==1:z=z[:,None]
    w=np.ones(len(z)) if sample_weight is None else np.asarray(sample_weight,float)
    zz,center,scale=scaled(z,w)
    b,beta=arm_fit(zz,np.asarray(residual),w,alpha=alpha);raw=beta/scale
    return float(b-center@raw),tuple(raw)


def scores(values_by_expression, selected, residual, a, weight, splits, penalty, *, alpha):
    from .predicate_invention import CandidateScore
    expressions=[e for e in values_by_expression if e not in selected]
    if not expressions:return []
    z=np.column_stack([values_by_expression[e] for e in expressions])
    s=np.column_stack([values_by_expression[e] for e in selected]) if selected else np.empty((len(a),0))
    q=s.shape[1]; losses=np.zeros((len(splits),len(expressions)))
    for fold,(tr,va) in enumerate(splits):
        zs,zc,zscale=scaled(z[tr],weight[tr]);zv=(z[va]-zc)/zscale
        ss,sc,sscale=scaled(s[tr],weight[tr]);sv=(s[va]-sc)/sscale
        for arm in (0,1):
            it=a[tr]==arm; iv=a[va]==arm
            w=weight[tr][it];target=residual[tr][it];ym=np.average(target,weights=w)
            xx=ss[it];xm=np.average(xx,axis=0,weights=w);xc=xx-xm
            gram=(xc.T*w)@xc/w.sum();rhs=xc.T@(w*(target-ym))/w.sum()
            for start in range(0,len(expressions),128):
                stop=min(start+128,len(expressions));b=stop-start
                zz=zs[it,start:stop];zm=np.average(zz,axis=0,weights=w);zz=zz-zm
                cross=(xc.T*w)@zz/w.sum()
                g=np.zeros((b,q+1,q+1));g[:,:q,:q]=gram
                g[:,:q,q]=cross.T;g[:,q,:q]=cross.T
                g[:,q,q]=np.sum(w[:,None]*zz**2,axis=0)/w.sum()
                g+=alpha*np.eye(q+1)[None]
                h=np.empty((b,q+1));h[:,:q]=rhs
                h[:,q]=(w*(target-ym))@zz/w.sum()
                beta=np.linalg.solve(g,h[...,None])[...,0]
                pred=ym+(sv[iv]-xm)@beta[:,:q].T+(zv[iv,start:stop]-zm)*beta[:,q]
                losses[fold,start:stop]+=np.sum(weight[va][iv,None]*(residual[va][iv,None]-pred)**2,axis=0)/weight[va].sum()
    mean=losses.mean(axis=0)
    complexity=np.array([sum(e.complexity for e in selected)+e.complexity for e in expressions])
    return [CandidateScore(expression=e,cross_validated_loss=float(v),penalized_score=float(v+penalty*c))
            for e,v,c in zip(expressions,mean,complexity)]

