"""Reproduce preserved updates with diagnostics or leave-one-training-group-out.

No held-out loss is used for fitting, stopping, model selection or group weights.
"""
from pathlib import Path
import argparse,hashlib,json,platform,time,importlib.metadata
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits,threadpool_info
import run_experiments as core
from risk_diagnostics import RiskRecorder

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def pilot(frame,limit):
    frame=frame.copy();frame['_source_row']=np.arange(len(frame))
    n=len(frame)
    return pd.concat([g.sample(n=min(len(g),max(1,int(limit*len(g)/n))),random_state=42)
        for _,g in frame.groupby('target',sort=True)],axis=0).reset_index(drop=True)

def dense(x):return x.toarray() if hasattr(x,'toarray') else x

def encode_groups(frame):
    ids,names=pd.factorize(frame.protocol_type.astype(str)+'|'+frame.flag.astype(str))
    return ids,{i:str(n) for i,n in enumerate(names)}

def class_weights(y):
    counts=np.bincount(y,minlength=5).astype(np.float32)
    return len(y)/(5*np.maximum(counts,1.0))

def run_model(train,heldout,output,lam,name):
    x,hx,y,hy,num,pre=core.make_features(train,heldout)
    x,hx=dense(x),dense(hx);groups,names=encode_groups(train);cw=class_weights(y)
    observer=RiskRecorder(output,name,x,y,groups,cw,names,heldout=(hx,hy),lambda_irm=lam)
    model,history=core.group_dro(x,y,groups,lambda_irm=lam,observer=observer)
    observer.save();history.to_csv(output/'training_history.csv',index=False)
    pred=model.predict(hx)
    pd.DataFrame({'source':'official_train' if MODE=='logo' else 'official_test',
        'source_row':heldout['_source_row'].to_numpy(),'true_id':hy,'predicted_id':pred}).to_csv(output/'predictions.csv',index=False)
    np.savez_compressed(output/'final_model.npz',coef=model.coef_,
        scaler_mean=pre.named_transformers_['num'].mean_,
        scaler_var=pre.named_transformers_['num'].var_,class_weights=cw)
    pd.DataFrame({'encoded_feature':pre.get_feature_names_out()}).to_csv(output/'feature_names.csv',index=False)
    # Save fitted categorical values without pickle, preserving fold-only provenance.
    categories={col:[str(v) for v in values] for col,values in zip(['protocol_type','service','flag'],pre.named_transformers_['cat'].categories_)}
    (output/'preprocessing.json').write_text(json.dumps({'fit_rows':len(train),'source':'official_train',
        'numeric_columns':num,'categories':categories,'class_counts':np.bincount(y,minlength=5).tolist(),
        'group_names':names},indent=2),encoding='utf-8')
    return {'model':name,'train_rows':len(train),'heldout_rows':len(heldout),
        'training_classes':[core.LABELS[i] for i in np.unique(y)],
        'heldout_classes':[core.LABELS[i] for i in np.unique(hy)],**core.metrics(hy,pred)}

def main():
    global MODE
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['replay','logo'])
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--max-train',type=int,default=30000)
    p.add_argument('--max-test',type=int,default=12000);p.add_argument('--threads',type=int,default=2)
    args=p.parse_args();MODE=args.mode;out=args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):p.error('Output directory is not empty; choose a new directory.')
    out.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    meta={'mode':MODE,'status':'running','seed':42,'requested_max_train':args.max_train,
        'python':platform.python_version(),'packages':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scipy','scikit-learn','matplotlib','threadpoolctl']},
        'threads':args.threads,'formal_full_data_or_multiseed':False,
        'code_sha256':{p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
        'train_sha256':digest(core.DATA_DIR/'KDDTrain+.txt')}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    # The LOGO branch never opens KDDTest+.txt.
    train=pd.read_csv(core.DATA_DIR/'KDDTrain+.txt',names=core.COLS)
    train['target']=train.label.astype(str).map(core.map_label);train=pilot(train,args.max_train)
    meta['actual_pilot_train_rows']=len(train)
    train[['_source_row','target','protocol_type','flag']].to_csv(out/'pilot_membership.csv',index=False)
    summary=[]
    with threadpool_limits(limits=args.threads):
        meta['active_threadpools']=threadpool_info()
        if MODE=='replay':
            test=pd.read_csv(core.DATA_DIR/'KDDTest+.txt',names=core.COLS)
            test['target']=test.label.astype(str).map(core.map_label);test=pilot(test,args.max_test)
            meta.update({'requested_max_test':args.max_test,'actual_test_rows':len(test),
                'test_sha256':digest(core.DATA_DIR/'KDDTest+.txt')})
            for name,lam in [('Group-DRO',0.0),('IRM+DRO',0.1)]:
                folder=out/name;folder.mkdir();summary.append(run_model(train,test,folder,lam,name))
                print(f'completed replay {name}',flush=True)
        else:
            group=train.protocol_type.astype(str)+'|'+train.flag.astype(str)
            names=sorted(group.unique());meta['heldout_groups']=names;assignments=[]
            for i,name in enumerate(names,1):
                mask=group.eq(name);fit=train.loc[~mask].copy();held=train.loc[mask].copy()
                folder=out/f'fold_{i:02d}';folder.mkdir()
                membership=pd.concat([fit[['_source_row','target']].assign(role='fit'),held[['_source_row','target']].assign(role='heldout')])
                membership.to_csv(folder/'membership.csv',index=False)
                assert set(fit._source_row).isdisjoint(held._source_row)
                info=run_model(fit,held,folder,0.1,'IRM+DRO');info.update({'fold':i,'heldout_group':name})
                summary.append(info);assignments.extend({'source_row':int(row),'fold':i,'heldout_group':name} for row in held._source_row)
                print(f'completed LOGO {i}/{len(names)} {name}: fit={len(fit)}, heldout={len(held)}',flush=True)
            pd.DataFrame(assignments).to_csv(out/'heldout_assignments.csv',index=False)
            assert len(assignments)==len(train) and len({r['source_row'] for r in assignments})==len(train)
    pd.DataFrame(summary).to_csv(out/'summary.csv',index=False)
    meta.update({'status':'complete','seconds':time.perf_counter()-started,'runs':len(summary)})
    (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps({'status':'complete','mode':MODE,'runs':len(summary),'seconds':meta['seconds']}),flush=True)

if __name__=='__main__':main()
