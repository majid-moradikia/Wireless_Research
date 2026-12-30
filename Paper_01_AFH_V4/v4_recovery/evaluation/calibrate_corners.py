#!/usr/bin/env python3
"""Four additional p/tau corners; independent dynamic streams in a new namespace."""
import calibrate as c
c.P['calibration']['train_cases']={'corner_005_1000':[.05,1000],'corner_005_4000':[.05,4000],'corner_015_1000':[.15,1000],'corner_015_4000':[.15,4000]}
# Preserve identical training blocks / atoms; add a prefix only to case-specific
# fresh conditional path and noise RNG roles (ci != 0).
orig=c.rng
def rng(*keys):
 if len(keys)==6 and keys[0] in (2,3):return orig(*keys,991)
 return orig(*keys)
c.rng=rng
if __name__=='__main__':c.run('train',2)
