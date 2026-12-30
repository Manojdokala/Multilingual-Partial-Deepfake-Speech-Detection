"""Timestamp alignment: 20ms model frames, with ambiguous/unlabelled regions masked."""
from __future__ import annotations
from math import ceil

def frame_targets(intervals: list[list], duration: float, hop: float=0.02) -> list[int]:
    """Conservative target: assign a class iff entire model frame lies inside a single
    known class interval. Frames crossing a boundary or ignored zone remain -1.
    Intervals use seconds and are ordered/nonoverlapping.
    """
    if duration <= 0 or hop <= 0: raise ValueError("duration and hop must be positive")
    out=[]
    previous=0.0
    for a,b,lab in intervals:
        if a < previous-1e-6 or not 0 <= a < b <= duration+1e-6 or lab not in (-1,0,1):
            raise ValueError("invalid annotation interval")
        previous=b
    j=0
    for i in range(ceil(duration/hop - 1e-9)):
        a=i*hop
        b=min((i+1)*hop,duration)
        while j<len(intervals) and intervals[j][1] <= a+1e-7:
            j+=1
        if j<len(intervals) and intervals[j][0]<=a+1e-7 and intervals[j][1]>=b-1e-7 and intervals[j][2] in (0,1):
            out.append(intervals[j][2])
        else:
            out.append(-1)
    return out
