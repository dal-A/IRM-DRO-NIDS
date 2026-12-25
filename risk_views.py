"""Read-only logits and risk definitions for accepted saved states.

No initialization, fitting, group reweighting or data selection is performed.
Learning risk is stable raw CE; record risk floors true-class probability at
1e-8; payoff clips record risk / 5 to [0,1]. Test weights derive solely from
the corresponding current training membership.
"""
import numpy as np
def logits(coef,intercept,x):
    if intercept is not None:return x@coef.T+intercept
    return np.column_stack([x,np.ones(len(x))])@coef.T
def losses(z,y):
    shifted=z-z.max(axis=1,keepdims=True)
    exp=np.exp(shifted);p=exp/exp.sum(axis=1,keepdims=True)
    learning=np.log(exp.sum(axis=1))-shifted[np.arange(len(y)),y]
    true=p[np.arange(len(y)),y];record=-np.log(np.clip(true,1e-8,1.))
    return learning,record,p,true
def grouped(learning,record,true,weights,group_names,y,predicted):
    rows=[]
    for name in sorted(set(group_names)):
        mask=group_names==name;sw=weights[y[mask]];den=sw.sum()
        learn=float(np.sum(sw*learning[mask])/den);risk=float(np.sum(sw*record[mask])/den)
        normal=mask&(y==1);false_alarm=int(np.sum(predicted[normal]!=1));normal_n=int(normal.sum())
        rows.append(dict(group_name=name,support=int(mask.sum()),class_weight_sum=float(den),learning_risk=learn,record_risk=risk,
            adversary_payoff=float(np.clip(risk/5,0,1)),floor_count=int(np.sum(true[mask]<1e-8)),correct=int(np.sum(predicted[mask]==y[mask])),
            accuracy=float(np.mean(predicted[mask]==y[mask])),normal_support=normal_n,alarm_count=false_alarm,alarm_fpr=false_alarm/normal_n if normal_n else None))
    return rows
