"""Conservative SO(3) lower bounds using exact native rotation-vector domains."""
import math
import numpy as np


def max_sinusoid(a,b,lo,hi):
    """Exact maximum of a*sin(t)+b*cos(t) on a closed interval."""
    result=np.maximum(a*math.sin(lo)+b*math.cos(lo),a*math.sin(hi)+b*math.cos(hi))
    phase=np.arctan2(a,b)
    for k in range(-3,4):
        t=phase+2*math.pi*k
        result=np.maximum(result,np.where((t>=lo)&(t<=hi),np.hypot(a,b),-np.inf))
    return result


def vector_box_bound(v,xlo,xhi,ylo,yhi):
    """Angle to closest [sin(y),-sin(x)cos(y),cos(x)cos(y)] vector.
    Any rotation's SO(3) distance is at least its action on a unit vector.
    """
    amax=max_sinusoid(-v[...,1],v[...,2],xlo,xhi)
    amin=-max_sinusoid(v[...,1],-v[...,2],xlo,xhi)
    cuts=sorted([ylo,yhi]+[math.pi/2+k*math.pi for k in range(-3,4) if ylo<math.pi/2+k*math.pi<yhi])
    dot=np.full(v.shape[:-1],-np.inf)
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        a=amax if math.cos((lo+hi)/2)>=0 else amin
        dot=np.maximum(dot,max_sinusoid(v[...,0],a,lo,hi))
    return np.degrees(np.arccos(dot.clip(-1,1)))


def rotation_box_lower_bound(m,low,high):
    col=vector_box_bound(m[..., :,2],low[0],high[0],low[1],high[1])
    row=vector_box_bound(m[...,0,[2,1,0]],low[2],high[2],low[1],high[1])
    return np.maximum(col,row)


def partitioned_rotation_box_bound(m,low,high):
    """Couple row/column bounds through the SAME small Y interval.
    For a union of Y intervals, min(max(column bound,row bound)) is still a
    conservative lower bound on rotation distance over the complete domain.
    """
    count=math.ceil((high[1]-low[1])/math.radians(10))+1
    cuts=sorted(set(np.linspace(low[1],high[1],count).tolist()+[math.pi/2+k*math.pi for k in range(-3,4) if low[1]<math.pi/2+k*math.pi<high[1]]))
    best=np.full(m.shape[:-2],np.inf)
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        col=vector_box_bound(m[..., :,2],low[0],high[0],lo,hi)
        row=vector_box_bound(m[...,0,[2,1,0]],low[2],high[2],lo,hi)
        best=np.minimum(best,np.maximum(col,row))
    return best
