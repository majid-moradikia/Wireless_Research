"""Root worker: wait for independently completed training-only locks, then
evaluate assigned groups. No shared aggregate write while other worker runs."""
from pathlib import Path
import time
import replay_stability as R
ctx=None
for mode in ("high","low"):
    for group in ("train2","train3"):
        f=R.HERE4/(group+"_"+mode)
        while not (f/"schedule_lock.json").is_file():time.sleep(2)
        R.lock_verify(f)
        if ctx is None:ctx=R.make_eval_context()
        R.evaluate(group,mode,ctx)
