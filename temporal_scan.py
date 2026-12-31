"""Adaptive temporal sampling and multi-frame evidence for SheetCut 2.2."""
import cv2
import numpy as np
from visual_events import Visual


def rate(meta, base, target):
    # FFmpeg resamples into a regular timeline. Never drop below the shot clock.
    auto = 16 if meta["duration_s"] <= 900 else (12 if meta["duration_s"] <= 3600 else 8)
    return max(base, min(meta["fps"], target or auto))


class AdaptiveVisual(Visual):
    def __init__(self, fps):
        super().__init__(fps)
        self.probes = self.bursts = 0
        self.reference = None
        self.previous_probe = None
        self.last_detail = -1000
        self.tokens = 6.0
        self.last_t = 0
        self.mode = 'idle'
        self.since = 0
        self.spans = []
        self.last_motion = -1000
        self.anchor = None
        self.max_delta = 0
        self.peak_t = 0
        self.tracked = []
        self.grid = np.empty((16,16,12),np.float32)

    def probe(self, bgr, t):
        # 4x4 pixels per tile. The cheap native comparison uses the last
        # detailed image, allowing multiple small changes to accumulate.
        thumb = cv2.resize(bgr, (64,64), interpolation=cv2.INTER_LINEAR)
        if self.reference is None:
            self.reference = thumb
        g = self.grid
        self.lib.sc_grid(self.reference.ctypes.data,thumb.ctypes.data,64,64,g.ctypes.data)
        peak = float(g[:,:,3].max())
        area = float(g[:,:,4].mean())
        # A second, adjacent-frame test keeps the activity timeline independent
        # of how many intermediate samples the scheduler rejects.
        adj = 0 if self.previous_probe is None else cv2.norm(thumb,self.previous_probe,cv2.NORM_L1)/thumb.size
        self.probes += 1
        self.tokens = min(6.,self.tokens + (t-self.last_t)*.005)
        self.last_t = t
        elapsed = t-self.last_detail
        local = peak >= 7 and area < .12
        significant = peak >= 18 or area >= .012
        # Sustained movement is capped. Short local bursts use spare detail slots.
        burst = (local or area>.55) and self.tokens>=1
        due = bool(self.pending and self.pending[0][0]<=t)
        take = elapsed>=450 or due or burst or ((significant or peak>=3.5) and elapsed>=118)
        if adj > .55 or (local and adj > .03):
            self.last_motion = t
        self.timeline(t, thumb)
        self.previous_probe = thumb
        if take:
            if burst and elapsed<118:
                self.tokens-=1
                self.bursts+=1
            self.reference=thumb
            self.last_detail=t
            self.observe(bgr,t)

    def observe(self,bgr,t):
        # New observations are registered by settle() on the next detailed
        # frame. Track them here as well so one-frame reversals are visible.
        super().observe(bgr,t)
        for item in reversed(self.pending):
            if item[1][0]!=t:break
            _,event,y,x,old,new=item
            contrast=float(np.abs(new-old).max())
            if contrast>=16:
                self.tracked.append((event,y,x,old,new,contrast))

    def settle(self,t,g):
        # Check the same tile on subsequent detailed frames. A bounded
        # observation window avoids claiming how long an action really lasted.
        survivors=[]
        for event,y,x,old,new,contrast in self.tracked:
            dt=t-event[0]
            value=g[y,x,:3]
            back=np.abs(value-old).max() < .30*contrast
            near=np.abs(value-new).max() < .42*contrast
            if back:
                event[2]+=' back@%d'%dt
                if dt<=250:
                    event[1]+=75
                continue
            if dt>=900:
                if near and dt<=1450:
                    event[2]+=' still@%d'%dt
                    event[1]+=20
                continue
            survivors.append((event,y,x,old,new,contrast))
        self.tracked=survivors
        super().settle(t,g)

    def episode(self,t,thumb,complete):
        """Compare the last quiet thumbnail with peak and end of a burst."""
        if self.mode=='quiet':
            return [self.since,t,'low change'] if t-self.since>=1200 else None
        if self.anchor is None or t<=self.since:
            return None
        delta = cv2.absdiff(self.anchor,thumb).max(axis=2)
        changed = delta >= 25
        if not changed.any() and self.max_delta<.2:
            return None
        net = 100*float(changed.mean())
        # Peak frame difference versus the same anchor, not pixel travel.
        detail='peak=%dms %.2f%% -> end=%.2f%%'%(self.peak_t,self.max_delta,net)
        if complete and net<=self.max_delta*.1:
            detail+=' near-return'
        if not complete:
            detail+=' open'
        return [self.since,t,detail]

    def timeline(self,t,thumb):
        state='active' if t-self.last_motion<375 else 'quiet'
        if self.mode!=state:
            span=self.episode(t,thumb,True)
            if span:
                self.spans.append(span)
            self.since=t
            self.mode=state
            self.anchor=self.previous_probe if state=='active' else None
            self.max_delta=0
            self.peak_t=t
        if self.anchor is not None:
            diff=cv2.absdiff(self.anchor,thumb).max(axis=2)
            moved=100*float(np.count_nonzero(diff>=25))/diff.size
            if moved>self.max_delta:
                self.max_delta=moved
                self.peak_t=t
        if len(self.spans)>2048:
            # Keep one span out of each adjacent pair across the timeline.
            self.spans=[max(self.spans[i:i+2],key=lambda r:r[1]-r[0])
                        for i in range(0,len(self.spans),2)]

    def section(self,budget):
        if budget<1400:
            return super().section(budget)
        header=('# TEMPORAL EVIDENCE (original ms)\n'
                'Secondary probes=%d, target %.3g fps; adaptive spatial checks=%d. back@N: first observed return near prior tile color after N ms; '
                'still@N: near changed color on later check. Times approximate. A match does not prove continuous duration.\n'
                %(self.probes,self.fps,self.frame_count))
        spans=list(self.spans)
        if self.previous_probe is not None:
            tail=self.episode(self.last_t,self.previous_probe,False)
            if tail:
                spans.append(tail)
        legend=('Activity windows: % of 64x64 probe pixels changed vs pre-window image at peak and end. '
                'End includes settling time. open=video ended mid-window. Low change does not imply unimportant.\n')
        space=budget//4-len(header)-len(legend)
        if spans and space>0:
            lines=[]
            for s,e,kind in sorted(spans,key=lambda r:r[1]-r[0],reverse=True):
                line='%d-%d %s\n'%(s,e,kind)
                if len(line)<=space:
                    lines.append((s,line))
                    space-=len(line)
            if lines:
                header+=legend+''.join(line for _,line in sorted(lines))
        info=super().section(budget-len(header)-8)
        return header+info.replace('VISUAL CHANGES (sampled','VISUAL CHANGES (probe ceiling',1)
