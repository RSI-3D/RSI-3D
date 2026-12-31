"""Trade feature scale and iteration count against the number of uploaded pixels."""
from math import sqrt


def settings(n,w,h,tier):
    if tier==1:
        # Keep the descriptor count high when few views are available.
        base=max(1.,sqrt(218./n))
        scale=min(1.10,min(1184,993*base)/max(w,h))
        k=128*round(16*min(1.25,base))
        return scale,dict(K=k+256,KM=k,KW=k+256,nbr=14,extra=3,
            vote_k=384,always=8,gp_q=60,it0=2,interim=165,min_inl=11,hyps=1,
            ra_l1=2,ra_gm=4,lud_rounds=1,ratio_rounds=2,scaled_rounds=5,cg_rounds=4,
            ba_rounds=2,focal_samples=(30,55),focal_steps=20),dict(iterations=3,short=7)
    scale=min(1.,max(.28, min(945.,810.*sqrt(225./n))/max(w,h)))
    k=128*round(max(13,min(18,15*sqrt(225./n))))
    return scale,dict(K=k,KM=k,KW=k,nbr=13,extra=3,vote_k=256,always=8,
        gp_q=42,interim=140,it0=2,hyps=1,min_inl=10,sync=False,
        ra_l1=2,ra_gm=3,lud_rounds=0,scaled_rounds=4,cg_rounds=4,ratio_rounds=1,ratio_per=48,
        ba_rounds=2,focal_samples=(30,55),focal_steps=20),dict(iterations=0,short=7)
