"""Scene-independent allocation for the 500 ms mean per complete cap.

The estimator knows only the training image tensor, the cap and the
elapsed time since host upload began. It has no state between files.
"""
def duration(elapsed,n,width,height,level):
    # Fitting cost grows with the number of pixels in a training pass.
    # A slow reconstruction consumes part of the available training time
    # but can no longer eliminate almost all of it.
    load=max(-1.,min(1.,(n*width*height*1.e-6-265.)/170.))
    pressure=max(-.115,min(.14,elapsed-.258))
    # Leave time for each codec's own output path and fluctuations in
    # final synchronization. Direct row packing has a shorter tail.
    base={500000:.439,1000000:.433,2000000:.431,4000000:.446,8000000:.449}[level]
    end=base+.057*load+.56*pressure
    return max(.137,min(.262,end-elapsed))
