"""Read-only definitions of learning risk, recorded risk and adversarial payoff."""
from pathlib import Path
import numpy as np
import pandas as pd

def immutable_copy(a):
    result=np.array(a,copy=True);result.setflags(write=False);return result

def emit_snapshot(observer,epoch,coef,unique,q_before,q_after):
    observer(epoch=epoch,coef=immutable_copy(coef),unique=immutable_copy(unique),
             q_before=immutable_copy(q_before),q_after=immutable_copy(q_after))

def sample_losses(coef,x,y):
    augmented=np.concatenate([x,np.ones((len(x),1))],axis=1)
    logits=augmented@coef.T;shifted=logits-logits.max(axis=1,keepdims=True)
    exp=np.exp(shifted);prob=exp/exp.sum(axis=1,keepdims=True)
    # Stable raw CE values are diagnostic only: they never replace recorded
    # losses in the existing adversary or the existing analytic gradients.
    learning=np.log(exp.sum(axis=1))-shifted[np.arange(len(y)),y]
    true_prob=prob[np.arange(len(y)),y]
    record=-np.log(np.clip(true_prob,1e-8,1.0))
    return learning,record,prob,true_prob

def group_diagnostics(coef,x,y,groups,unique,class_weights):
    learning,record,prob,true_prob=sample_losses(coef,x,y)
    augmented=np.concatenate([x,np.ones((len(x),1))],axis=1)
    rows=[];gradients=[]
    for group in unique:
        mask=groups==group;sw=class_weights[y[mask]];norm=sw.sum()
        delta=prob[mask].copy();delta[np.arange(mask.sum()),y[mask]]-=1
        delta*=(sw/norm)[:,None];g=delta.T@augmented[mask];gradients.append(g)
        r=float(np.sum(sw*record[mask])/norm)
        rows.append({'group_id':int(group),'support':int(mask.sum()),
            'learning_risk':float(np.sum(sw*learning[mask])/norm),
            'record_risk':r,'adversary_payoff':float(np.clip(r/5.0,0,1)),
            'floor_count':int(np.sum(true_prob[mask]<1e-8))})
    gradients=np.asarray(gradients);deviation=gradients-gradients.mean(axis=0)
    omega=float(np.mean(np.sum(deviation**2,axis=(1,2))))
    coordinate_mean=float(np.mean(deviation**2))
    return rows,omega,coordinate_mean

class RiskRecorder:
    def __init__(self,output,model,x,y,groups,class_weights,group_names,
                 heldout=None,lambda_irm=0.1):
        self.output=Path(output);self.model=model;self.x=x;self.y=y
        self.groups=groups;self.class_weights=class_weights
        self.group_names=group_names;self.heldout=heldout;self.lam=lambda_irm
        self.group_rows=[];self.round_rows=[];self.heldout_rows=[]
        (self.output/'checkpoints').mkdir(parents=True,exist_ok=True)

    def __call__(self,*,epoch,coef,unique,q_before,q_after):
        rows,omega,coordinate_mean=group_diagnostics(coef,self.x,self.y,self.groups,unique,self.class_weights)
        for i,r in enumerate(rows):
            r.update({'model':self.model,'epoch':epoch,'group_name':self.group_names[int(unique[i])],
                'q_used':float(q_before[i]),'q_next':float(q_after[i])})
            self.group_rows.append(r)
        l2=float(1e-4*np.mean(coef**2))
        self.round_rows.append({'model':self.model,'epoch':epoch,'irm_omega':omega,
            'irm_coordinate_mean':coordinate_mean,'parameter_count':int(coef.size),
            'weighted_learning_risk':float(sum(q_before[i]*r['learning_risk'] for i,r in enumerate(rows))),
            'l2':l2,'lambda_irm':self.lam,
            'learner_objective':float(sum(q_before[i]*r['learning_risk'] for i,r in enumerate(rows))+self.lam*omega+l2)})
        np.savez_compressed(self.output/'checkpoints'/f'{self.model}_round{epoch:02d}.npz',
            coef=coef,q_used=q_before,q_next=q_after,unique=unique)
        if self.heldout is not None:
            hx,hy=self.heldout;learn,record,p,py=sample_losses(coef,hx,hy)
            sw=self.class_weights[hy]
            self.heldout_rows.append({'model':self.model,'epoch':epoch,'support':len(hy),
                'learning_risk':float(np.sum(sw*learn)/sw.sum()),
                'record_risk':float(np.sum(sw*record)/sw.sum()),
                'accuracy':float(np.mean(p.argmax(axis=1)==hy)),
                'floor_count':int(np.sum(py<1e-8))})

    def save(self):
        pd.DataFrame(self.group_rows).to_csv(self.output/'training_group_risks.csv',index=False)
        pd.DataFrame(self.round_rows).to_csv(self.output/'training_objective.csv',index=False)
        if self.heldout_rows:pd.DataFrame(self.heldout_rows).to_csv(self.output/'heldout_group_risks.csv',index=False)
