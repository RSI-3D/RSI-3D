"""Moment-match redundant splats with similar appearance and overlapping support."""
import torch
import torch.nn.functional as F
from utils.general_utils import build_rotation,inverse_sigmoid


def _quaternion(frame):
    a,b,c=frame[:,0].unbind(1)
    d,e,f=frame[:,1].unbind(1)
    g,h,i=frame[:,2].unbind(1)
    diag=torch.stack((1+a+e+i,1+a-e-i,1-a+e-i,1-a-e+i),1).clamp_min(0)
    candidates=torch.stack((torch.stack((diag[:,0],h-f,c-g,d-b),1),
                            torch.stack((h-f,diag[:,1],b+d,c+g),1),
                            torch.stack((c-g,b+d,diag[:,2],f+h),1),
                            torch.stack((d-b,c+g,f+h,diag[:,3]),1)),1)
    return F.normalize(candidates[torch.arange(len(frame),device=frame.device),diag.argmax(1)],dim=1)


@torch.no_grad()
def merge_surface_splats(model, visibility_mass, passes=1,limit=3.2):
    if visibility_mass is None or len(model.get_xyz)<32: return
    for _ in range(passes):
        n=len(model.get_xyz)
        order=model.spatial_order(model.get_xyz)
        xyz=model.get_xyz[order]
        scale=model.get_scaling[order].clamp_min(1.e-9)
        rgb=.28209479*model._features_dc[order,0]
        directional=model._features_rest[order,:3].contiguous()
        rot=build_rotation(model._rotation[order])
        sizes,axes=scale.sort(dim=1)
        normal=rot.gather(2,axes[:,:1,None].expand(-1,3,-1)).squeeze(-1)
        smoothed=scale.maximum(.32*sizes[:,1:2])
        inv=(rot/smoothed[:,None,:].square())@rot.transpose(1,2)
        # Six unique entries of the symmetric inverse covariance.
        metric=inv[:,[0,1,2,0,0,1],[0,1,2,1,2,2]].contiguous()
        flat=sizes[:,0]/sizes[:,1]
        area=sizes[:,1]*sizes[:,2]
        index=torch.arange(n,device=xyz.device)
        best=xyz.new_full((n,),limit)
        partner=index.clone()
        for shift in range(1,9):
            delta=xyz[shift:]-xyz[:-shift]
            x,y,z=delta.unbind(1)
            bilinear=torch.stack((x*x,y*y,z*z,2*x*y,2*x*z,2*y*z),1)
            dist=(bilinear*(metric[shift:]+metric[:-shift])).sum(1)*.5
            colors=(rgb[shift:]-rgb[:-shift]).square().sum(1)
            angular=.07957747*(directional[shift:]-directional[:-shift]).square().sum((1,2))
            ratio=area[shift:]/area[:-shift].clamp_min(1.e-15)
            aligned=(normal[shift:]*normal[:-shift]).sum(1).abs()
            cost=dist+45.*colors+9.*angular+.20*ratio.clamp(1.e-5,1.e5).log().square()
            bad=(ratio>3.) | (ratio<1./3.) | (colors>.035) | (angular>.050)
            bad |= (flat[shift:]<.58)&(flat[:-shift]<.58)&(aligned<.75)
            cost.masked_fill_(bad,1.e6)
            better=cost<best[:-shift]
            best[:-shift]=torch.where(better,cost,best[:-shift])
            partner[:-shift]=torch.where(better,index[shift:],partner[:-shift])
            better=cost<best[shift:]
            best[shift:]=torch.where(better,cost,best[shift:])
            partner[shift:]=torch.where(better,index[:-shift],partner[shift:])
        matches=((partner>index)&(partner[partner]==index)).nonzero().flatten()
        other=partner[matches]
        a,b=order[matches],order[other]
        opacity=model.get_opacity[:,0]
        prune=(visibility_mass<.014)&(opacity<.11)
        prune|=(visibility_mass<.001)&(opacity<.35)&(model.denom[:,0]<1)
        if a.numel():
            # The alpha union is the sum of two Gaussians minus their product.
            # Match its projected optical mass and its first two spatial moments.
            delta=xyz[other]-xyz[matches]
            r1,r2=rot[matches],rot[other]
            cov1=(r1*scale[matches,None].square())@r1.transpose(1,2)
            cov2=(r2*scale[other,None].square())@r2.transpose(1,2)
            tangent=r1.gather(2,axes[matches,1:][:,None,:].expand(-1,3,2))
            def projected_area(cov):
                projected=tangent.transpose(1,2)@cov@tangent
                det=projected[:,0,0]*projected[:,1,1]-projected[:,0,1]*projected[:,1,0]
                return det.clamp_min(1.e-28).sqrt()
            total=cov1+cov2
            size=total.diagonal(dim1=1,dim2=2).sum(1).clamp_min(1.e-16)
            regular=1.e-6*torch.eye(3,device=total.device)
            inverse=torch.linalg.solve_ex(total/size[:,None,None]+regular,
                        torch.cat((delta[:,:,None],cov1),dim=2)/size[:,None,None]).result
            product_center=(cov1@inverse[:,:,:1]).squeeze(2)
            product_cov=cov1-cov1@inverse[:,:,1:]
            overlap=(-.5*(delta*inverse[:,:,0]).sum(1)).clamp(-18.,0.).exp()
            m1=opacity[a]*projected_area(cov1)
            m2=opacity[b]*projected_area(cov2)
            mp=opacity[a]*opacity[b]*projected_area(product_cov)*overlap
            mp=mp.minimum(.85*m1.minimum(m2))
            mass=(m1+m2-mp).clamp_min(1.e-16)
            shift=(m2[:,None]*delta-mp[:,None]*product_center)/mass[:,None]
            model._xyz[a]=xyz[matches]+shift
            outer=lambda vector: vector[:,:,None]*vector[:,None,:]
            cov=(m1[:,None,None]*cov1+m2[:,None,None]*(cov2+outer(delta))
                 -mp[:,None,None]*(product_cov+outer(product_center)))/mass[:,None,None]-outer(shift)
            cov=.5*(cov+cov.transpose(1,2))
            unit=cov.diagonal(dim1=1,dim2=2).sum(1).clamp_min(1.e-18)
            eig,frame=torch.linalg.eigh(cov/unit[:,None,None])
            sig=(eig.clamp_min(1.e-9)*unit[:,None]).sqrt()
            frame[:,:,2]=torch.cross(frame[:,:,0],frame[:,:,1],dim=1)
            peak_bound=torch.lerp(opacity[a].maximum(opacity[b]),1.-(1.-opacity[a])*(1.-opacity[b]),overlap)
            raw_peak=mass/projected_area(cov).clamp_min(1.e-16)
            peak=raw_peak.minimum(peak_bound).clamp(1.e-5,.985)
            sig[:,1:]*=(raw_peak/peak).clamp(1.,1.8).sqrt()[:,None]
            model._scaling[a]=sig.log()
            model._rotation[a]=_quaternion(frame)
            model._opacity[a,0]=inverse_sigmoid(peak)
            w=((m2-.5*mp)/mass)[:,None].clamp(0.,1.)
            for features in (model._features_dc,model._features_rest):
                features[a]=torch.lerp(features[a],features[b],w[:,:,None])
            for group in model.optimizer.param_groups:
                state=model.optimizer.state.get(group["params"][0])
                if state and group["name"] in ("opacity","rotation","scaling"):
                    for key in ("exp_avg","exp_avg_sq"): state[key].index_fill_(0,a,0.)
            prune[b]=True
            prune[a]=False
            visibility_mass[a]+=visibility_mass[b]
        visibility_mass=visibility_mass[~prune]
        model.prune_points(prune)
