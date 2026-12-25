"""Name-based, deterministic one-shot scaling of an accepted test baseline."""
import hashlib,json
import numpy as np

DELTAS=(0.0,0.1,0.2,0.3)

def matrix_digest(matrix):
    """Include shape, dtype and ordered C bytes in the feature fingerprint."""
    a=np.asarray(matrix)
    header=json.dumps({'shape':list(a.shape),'dtype':a.dtype.str},sort_keys=True,separators=(',',':')).encode('ascii')
    h=hashlib.sha256(header+b'\n');h.update(np.ascontiguousarray(a).tobytes(order='C'));return h.hexdigest()

def numeric_indices(feature_names,numeric_feature_names):
    names=list(feature_names);raw=list(numeric_feature_names)
    if len(names)!=len(set(names)) or len(raw)!=38 or len(set(raw))!=38:
        raise ValueError('Unique transformed names and exactly 38 unique frozen numeric names required')
    expected={'num__'+n for n in raw}
    if {n for n in names if n.startswith('num__')}!=expected or not expected.issubset(names):
        raise ValueError('Transformed numeric names do not match the frozen schema')
    if any(not (n in expected or n.startswith('cat__')) for n in names):
        raise ValueError('Unknown or leaked transformed feature')
    return np.array([names.index('num__'+n) for n in raw],dtype=np.int64)

def apply_shift(baseline,feature_names,numeric_feature_names,delta,*,expected_baseline_sha256):
    """Always start from the fingerprinted unshifted baseline; never chain views.

    Returns an independent read-only float32 array, including at zero shift.
    Encoding values, record order and the input matrix remain unchanged.
    """
    if isinstance(delta,(bool,np.bool_)) or not isinstance(delta,(int,float,np.integer,np.floating)) or float(delta) not in DELTAS:
        raise ValueError('Delta must be one of 0, .1, .2, .3')
    if not isinstance(baseline,np.ndarray) or baseline.ndim!=2 or baseline.dtype!=np.float32:
        raise ValueError('Requires the accepted dense two-dimensional float32 baseline')
    if baseline.shape[1]!=len(feature_names) or not np.isfinite(baseline).all():
        raise ValueError('Invalid feature shape or nonfinite baseline')
    if matrix_digest(baseline)!=expected_baseline_sha256:
        raise ValueError('Baseline fingerprint mismatch; shifted inputs cannot be chained')
    indices=numeric_indices(feature_names,numeric_feature_names)
    result=np.array(baseline,copy=True,order='C')
    if delta:
        # Identical float32 in-place multiply semantics to the legacy 20% code.
        result[:,indices]*=1.0+float(delta)
    if not np.isfinite(result).all():raise ValueError('Shift generated nonfinite values')
    result.setflags(write=False)
    return result
