"""Generic two-encoder similarity fusion; no fixture labels or per-image rules."""
import time
import numpy as np
from shein_icon_matchers import MobileClip2IconMatcher,assignment


class MobileClipPairFusion:
    def __init__(self):
        self.left=MobileClip2IconMatcher('S0');self.right=MobileClip2IconMatcher('S2')
        self.parameters=self.left.parameters+self.right.parameters
        self.transform=self.left.transform;self.reference_name='mobileclip2_s0'

    def encode(self,batch):return self.left.encode(batch)

    def match(self,references,targets,step=30):
        started=time.monotonic();parts=[self.left.match(references,targets,step),self.right.match(references,targets,step)]
        standardized=[]
        for part in parts:
            matrix=np.array(part['scores'])
            standardized.append((matrix-matrix.mean(axis=1,keepdims=True))/np.maximum(matrix.std(axis=1,keepdims=True),1e-6))
        score=.75*standardized[0]+.25*standardized[1]
        return {**assignment(score),'method':'mobileclip2_s0_s2_fusion','parameters':self.parameters,
          'seconds':time.monotonic()-started,'rotation_step':step,'weights':[.75,.25],'parts':parts}
