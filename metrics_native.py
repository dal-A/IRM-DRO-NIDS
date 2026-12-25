"""Class-order-explicit metrics, preserving the accepted five-class definitions."""
import json,pathlib
import numpy as np,pandas as pd
def rate(n,d):return float(n/d) if d else None
def ids(values,count):
    a=np.asarray(values)
    if a.ndim==1 and not a.size:return a.astype(np.int64)
    if a.ndim!=1 or a.dtype.kind not in 'iu' or (a<0).any() or (a>=count).any():raise ValueError('Invalid explicit-class IDs')
    return a
def classification_metrics(y_true,predicted,*,class_order,normal_class='Normal'):
    labels=tuple(class_order);C=len(labels)
    if C<2 or len(set(labels))!=C or normal_class not in labels:raise ValueError('Invalid class schema')
    y,pred=ids(y_true,C),ids(predicted,C)
    if len(y)!=len(pred):raise ValueError('Truth/prediction lengths differ')
    cm=np.zeros((C,C),dtype=np.int64);np.add.at(cm,(y,pred),1);total=int(cm.sum());rows=[]
    for i,label in enumerate(labels):
        tp=int(cm[i,i]);support=int(cm[i].sum());ps=int(cm[:,i].sum());fn,fp=support-tp,ps-tp;tn=total-tp-fn-fp
        row=dict(class_id=i,class_label=label,support=support,predicted_support=ps,tp=tp,fp=fp,fn=fn,tn=tn)
        for name,num,den in [('precision',tp,tp+fp),('recall',tp,tp+fn),('f1',2*tp,2*tp+fp+fn),('fpr',fp,fp+tn)]:row.update({name:rate(num,den),name+'_numerator':num,name+'_denominator':den,name+'_available':den>0})
        rows.append(row)
    overall=dict(evaluated_rows=total,accuracy=rate(int(cm.trace()),total),accuracy_numerator=int(cm.trace()),accuracy_denominator=total,accuracy_available=total>0)
    for name in ['precision','recall','f1']:
        defined=[r[name] for r in rows if r[name] is not None];overall['macro_'+name]=float(np.mean(defined)) if defined else None;overall['macro_'+name+'_defined_classes']=len(defined)
    overall['weighted_f1']=rate(sum((r['f1'] or 0)*r['support'] for r in rows),total)
    if labels==('DoS','Normal','Probe','R2L','U2R'):overall.update(r2l_recall=rows[3]['recall'],u2r_recall=rows[4]['recall'])
    normal=rows[labels.index(normal_class)];overall.update(alarm_fpr=rate(normal['fn'],normal['support']),alarm_fpr_numerator=normal['fn'],alarm_fpr_denominator=normal['support'],alarm_fpr_available=normal['support']>0)
    normalized=np.divide(cm,cm.sum(axis=1,keepdims=True),out=np.full((C,C),np.nan),where=cm.sum(axis=1,keepdims=True)>0)
    return overall,pd.DataFrame(rows),cm,normalized
def save_evaluation(folder,view,y,pred,*,class_order):
    folder=pathlib.Path(folder);overall,per,cm,norm=classification_metrics(y,pred,class_order=class_order)
    per.to_csv(folder/f'per_class_{view}.csv',index=False,na_rep='NA')
    pd.DataFrame(cm,index=class_order,columns=class_order).rename_axis('true_class').to_csv(folder/f'confusion_counts_{view}.csv')
    pd.DataFrame(norm,index=class_order,columns=class_order).rename_axis('true_class').to_csv(folder/f'confusion_row_normalized_{view}.csv',na_rep='NA')
    (folder/f'overall_{view}.json').write_text(json.dumps(overall,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return overall
