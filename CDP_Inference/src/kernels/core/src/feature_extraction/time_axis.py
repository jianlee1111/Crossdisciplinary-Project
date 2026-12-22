"""Phase-relative temperature clocks; subtract microseconds before conversion."""
from decimal import Decimal
import numpy as np

def phase_microseconds(stamps):
    values=[Decimal(str(x)) for x in stamps]
    if not values or any(not x.is_finite() for x in values) or any(b<=a for a,b in zip(values,values[1:])):
        raise ValueError('Invalid phase timestamps')
    return np.array([float((x-values[0])/Decimal(1000000)) for x in values],dtype=float)

def endpoint_indices(t,target,tol):
    # Compare against the bounds directly, not abs(t-target), which loses
    # precision precisely at the inclusive +/- 1 microsecond boundary.
    return np.flatnonzero((t>=target-tol)&(t<=target+tol))
