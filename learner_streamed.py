"""Full-source batch optimizer with bounded-memory reductions. No minibatch updates."""
import pathlib
import numpy as np
import pandas as pd
import run_experiments as core
SoftmaxModel=core.SoftmaxModel
DEFAULT_SEED=core.DEFAULT_SEED
LOSS_BOUND=core.LOSS_BOUND

def _norms(y,groups,unique,cw):
    return [cw[y[groups==g]].sum() for g in unique]

def _source_statistics(coef,x,y,groups,unique,cw,batch_size=50000,details=False):
    norms=_norms(y,groups,unique,cw);loss=np.zeros(len(unique));learning=np.zeros(len(unique));floor=np.zeros(len(unique),dtype=np.int64);grads=np.zeros((len(unique),*coef.shape))
    for start in range(0,len(y),batch_size):
        stop=min(start+batch_size,len(y));yy=y[start:stop];gg=groups[start:stop];aug=np.concatenate([x[start:stop],np.ones((stop-start,1))],axis=1);z=aug@coef.T;z-=z.max(1,keepdims=True);exp=np.exp(z);s=exp.sum(1,keepdims=True);prob=exp/s;py=prob[np.arange(len(yy)),yy];record=-np.log(np.clip(py,1e-8,1.))
        if details:raw=np.log(s[:,0])-z[np.arange(len(yy)),yy]
        for i,g in enumerate(unique):
            mask=gg==g
            if not mask.any():continue
            sw=cw[yy[mask]];delta=prob[mask].copy();delta[np.arange(mask.sum()),yy[mask]]-=1.;delta*=(sw/norms[i])[:,None];grads[i]+=delta.T@aug[mask];loss[i]+=np.sum(sw*record[mask])
            if details:learning[i]+=np.sum(sw*raw[mask]);floor[i]+=np.sum(py[mask]<1e-8)
    loss=np.asarray([v/n for v,n in zip(loss,norms)])
    if details:return loss,grads,np.asarray([v/n for v,n in zip(learning,norms)]),floor
    return loss,grads

def _group_statistics_chunked(coef,x,y,groups,unique,class_weights,batch_size=50000):
    return _source_statistics(coef,x,y,groups,unique,class_weights,batch_size)

def _penalty_chunked(coef,x,y,groups,unique,cw,deviations,batch_size=50000):
    norms=_norms(y,groups,unique,cw);result=np.zeros_like(coef)
    for start in range(0,len(y),batch_size):
        stop=min(start+batch_size,len(y));yy=y[start:stop];gg=groups[start:stop];aug=np.concatenate([x[start:stop],np.ones((stop-start,1))],axis=1);z=aug@coef.T;z-=z.max(1,keepdims=True);prob=np.exp(z);prob/=prob.sum(1,keepdims=True)
        for i,g in enumerate(unique):
            mask=gg==g
            if not mask.any():continue
            a=aug[mask];p=prob[mask];u=a@deviations[i].T;h=p*(u-(p*u).sum(1,keepdims=True));h*=(cw[yy[mask]]/norms[i])[:,None];result+=h.T@a
    return result*(2./len(unique))

class StreamedRiskRecorder:
    def __init__(self,output,model,x,y,groups,cw,names,lambda_irm=.1):
        self.out=pathlib.Path(output);self.model=model;self.x=x;self.y=y;self.groups=groups;self.cw=cw;self.names=names;self.lam=lambda_irm;self.group_rows=[];self.round_rows=[];(self.out/'checkpoints').mkdir()
    def __call__(self,*,epoch,coef,unique,q_before,q_after):
        record,g,learning,floor=_source_statistics(coef,self.x,self.y,self.groups,unique,self.cw,details=True);dev=g-g.mean(0);omega=float(np.mean(np.sum(dev*dev,axis=(1,2))));l2=float(1e-4*np.mean(coef*coef));objective=float(q_before@learning+self.lam*omega+l2)
        for i,group in enumerate(unique):self.group_rows.append(dict(model=self.model,epoch=epoch,group_id=int(group),group_name=self.names[int(group)],support=int(np.sum(self.groups==group)),learning_risk=float(learning[i]),record_risk=float(record[i]),adversary_payoff=float(np.clip(record[i]/5.,0,1)),floor_count=int(floor[i]),q_used=float(q_before[i]),q_next=float(q_after[i])))
        self.round_rows.append(dict(model=self.model,epoch=epoch,irm_omega=omega,irm_coordinate_mean=omega/coef.size,parameter_count=coef.size,weighted_learning_risk=float(q_before@learning),lambda_irm=self.lam,l2=l2,learner_objective=objective));np.savez_compressed(self.out/'checkpoints'/f'{self.model}_round{epoch:02d}.npz',coef=coef,q_used=q_before,q_next=q_after,unique=unique)
    def save(self):
        pd.DataFrame(self.group_rows).to_csv(self.out/'training_group_risks.csv',index=False);pd.DataFrame(self.round_rows).to_csv(self.out/'training_objective.csv',index=False)

def group_dro(x_train, y_train, groups, epochs=8, eta=0.7, lambda_irm=0.0, inner_steps=20, observer=None, seed=DEFAULT_SEED, *, update_group_weights=True, class_order, batch_size=50000):
    """Train Softmax with optional IRM and multiplicative group-weight updates.

    IRM-only uses lambda_irm=0.1 and update_group_weights=False: q remains
    exactly 1/E before and after each round. Defaults retain Group-DRO's
    existing updates. IRM differentiates Omega (sum over parameter coordinates,
    averaged over groups), not the local coordinate-mean diagnostic below.
    The learner uses raw-CE gradients; the adversary uses floored record risks.
    """
    unique = np.unique(groups)
    weights = np.ones(len(unique), dtype=np.float64) / len(unique)
    class_counts = np.bincount(y_train, minlength=len(class_order)).astype(np.float32)
    class_weights = len(y_train) / (len(class_order) * np.maximum(class_counts, 1.0))
    model = SoftmaxModel(x_train.shape[1], len(class_order), seed=seed)
    history = []
    first_moment = np.zeros_like(model.coef_)
    second_moment = np.zeros_like(model.coef_)
    adam_step = 0
    for epoch in range(epochs):
        if not update_group_weights:
            weights.fill(1.0 / len(unique))
        for _ in range(inner_steps):
            group_loss, group_gradients = _group_statistics_chunked(model.coef_, x_train, y_train, groups, unique, class_weights, batch_size=batch_size)
            mean_gradient = group_gradients.mean(axis=0)
            deviations = group_gradients - mean_gradient
            irm_penalty = np.mean(deviations ** 2)
            penalty_gradient = np.zeros_like(model.coef_)
            if lambda_irm:
                penalty_gradient = _penalty_chunked(model.coef_, x_train, y_train, groups, unique, class_weights, deviations, batch_size=batch_size)
            gradient = np.tensordot(weights, group_gradients, axes=(0, 0))
            gradient += lambda_irm * penalty_gradient
            gradient += 0.0002 * model.coef_ / model.coef_.size
            adam_step += 1
            first_moment = 0.9 * first_moment + 0.1 * gradient
            second_moment = 0.999 * second_moment + 0.001 * gradient ** 2
            first_hat = first_moment / (1.0 - 0.9 ** adam_step)
            second_hat = second_moment / (1.0 - 0.999 ** adam_step)
            model.coef_ -= 0.03 * first_hat / (np.sqrt(second_hat) + 1e-08)
        group_loss, _ = _group_statistics_chunked(model.coef_, x_train, y_train, groups, unique, class_weights, batch_size=batch_size)
        observer_weights_before = weights.copy() if observer is not None else None
        bounded_loss = np.clip(group_loss / LOSS_BOUND, 0.0, 1.0)
        if update_group_weights:
            weights *= np.exp(eta * (bounded_loss - bounded_loss.mean()))
            weights /= weights.sum()
        else:
            weights.fill(1.0 / len(unique))
        history.append({'epoch': epoch + 1, 'worst_group_loss': float(group_loss.max()), 'mean_loss': float(group_loss.mean()), **{f'group_weight_{int(g)}': float(w) for g, w in zip(unique, weights)}})
        if observer is not None:
            from risk_diagnostics import emit_snapshot
            emit_snapshot(observer, epoch + 1, model.coef_, unique, observer_weights_before, weights)
    return (model, pd.DataFrame(history))
