"""Input schemas, label checks and train-only transformations."""
import hashlib
import math
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import run_experiments as core

SEEDS = [42, 21, 87, 123, 2026]
RATIOS = [1., .75, .50, .25]

def read_official(data_dir):
    frames = []
    for filename, source, count in [("KDDTrain+.txt", "official_train", 125973),
                                     ("KDDTest+.txt", "official_test", 22544)]:
        # No automatic download or mutation of the scientific input files.
        frame = pd.read_csv(data_dir / filename, header=None)
        if frame.shape != (count, 43) or frame.isna().any().any():
            raise ValueError(f"Invalid official input {filename}: shape={frame.shape}")
        frame.columns = core.COLS
        frame["target"] = frame.label.astype(str).map(core.map_label)
        frame["source"] = source
        frame["source_row"] = np.arange(len(frame))
        frame["record_id"] = source + ":" + frame.source_row.astype(str)
        frames.append(frame)
    return tuple(frames)

def select_minority(train,seed,ratio):
    if seed not in SEEDS or ratio not in RATIOS:
        raise ValueError('Outside the frozen seed/ratio schedule')
    if len(train)!=125973 or train.source_row.tolist()!=list(range(125973)):
        raise ValueError('Requires the full original ordered official training source')
    if ratio==1.0:
        return train.copy()
    keep=train.loc[~train.target.isin(['R2L','U2R']),'source_row'].tolist()
    for class_id in (3,4):
        ids=train.loc[train.target.eq(core.LABELS[class_id]),'source_row'].to_numpy()
        order=np.random.default_rng(np.random.SeedSequence([seed,class_id])).permutation(ids)
        keep.extend(order[:max(1,math.floor(len(ids)*ratio))].tolist())
    return train.iloc[sorted(keep)].copy().reset_index(drop=True)

def features(train,test,numeric,categorical):
    if set(numeric)&set(categorical) or {'id','attack_cat','label'}&set(numeric+categorical):raise ValueError('Feature schema includes identifiers/targets')
    pre=ColumnTransformer([('num',StandardScaler(),numeric),('cat',OneHotEncoder(handle_unknown='ignore'),categorical)],remainder='drop')
    x=pre.fit_transform(train[numeric+categorical]).astype(np.float32);tx=pre.transform(test[numeric+categorical]).astype(np.float32)
    x=x.toarray() if hasattr(x,'toarray') else x;tx=tx.toarray() if hasattr(tx,'toarray') else tx
    if not np.isfinite(x).all() or not np.isfinite(tx).all():raise ValueError('Nonfinite transformed data')
    return x,tx,pre


def encode(values,labels):
    index={v:i for i,v in enumerate(labels)}
    if not set(values)<=set(index):raise ValueError('Unknown native attack label')
    return np.array([index[v] for v in values],dtype=np.int64)

def canonical(frame,design):
    f=frame[design['inputs']].copy()
    if set(f.columns)&{'Label','Attack','IPV4_SRC_ADDR','IPV4_DST_ADDR'}:raise ValueError('Input contains target/endpoint')
    if not np.isfinite(f.to_numpy(dtype=np.float64)).all():raise ValueError('Nonfinite raw input; protocol does not impute or drop rows')
    for n in design['categorical_fields']:f[n]=f[n].map(lambda v:float(0. if v==0 else v).hex())
    return f


def dense32(z):
    z=z.astype(np.float32).toarray() if hasattr(z,'toarray') else z;z=np.ascontiguousarray(z,dtype='<f4');z[z==0]=0.
    if not np.isfinite(z).all():raise ValueError('Nonfinite transformed input')
    return z


def make_preprocessor(design):return ColumnTransformer([('num',StandardScaler(),design['numeric_fields']),('cat',OneHotEncoder(handle_unknown='ignore'),design['categorical_fields'])],remainder='drop')


def groups(frame):return np.select([frame.PROTOCOL.eq(6),frame.PROTOCOL.eq(17)],[0,1],default=2).astype(np.uint8)


def truth(frame):
    a=frame.Label.to_numpy()
    if not np.isin(a,[0,1]).all() or not np.array_equal(a==0,frame.Attack.eq('Benign').to_numpy()):raise ValueError('Native binary label does not match provided attack label')
    return a.astype(np.uint8)


def hashes(z):return [hashlib.sha256(row.tobytes(order='C')).digest() for row in z]


def reader(path,design,chunksize=None):return pd.read_csv(path,usecols=design['inputs']+['Label','Attack'],dtype={**{n:'float64' for n in design['inputs']},'Label':'int64','Attack':'str'},keep_default_na=False,chunksize=chunksize)
