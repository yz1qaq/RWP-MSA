"""Private GPU replay of R10. Paths refer to a checked v1.1.0 plus R8 workspace."""
from physical10 import *
@torch.inference_mode()
def run(key,previous,out,phase):
    profile()
    assert not out.exists()
    out.mkdir(parents=True)
    for a in references(key):
        loc=out/str(a.fold)
        src=previous/"runs"/"matrix"/key/str(a.fold)
        if phase=="grid":grid(a,src,loc)
        elif phase=="slots":
            from slots10 import study
            study(a,src,loc)
        elif phase=="other":
            from other10 import study
            study(a,src,loc)
        else:raise ValueError(phase)
    print("Completed",phase,key,flush=True)
if __name__=="__main__":
    if not __debug__:raise SystemExit('Use Python without -O')
    run(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
