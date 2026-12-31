#pragma once
// Estimate smooth color errors during the last visits to each training view.
// "backup" holds three signed floating-point residual planes, never RGB images.
// A tent integrates the current staggered pixel grid in sensor coordinates.
__global__ void collectError(Camera cam,Workspace w,Lens lens,Schedule s){
    if(unsigned(*w.count)>unsigned(w.capacity))return;
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    int v=blockIdx.y*blockDim.y+threadIdx.y;
    if(u>=s.cols || v>=s.rows)return;
    int size=s.cols*s.rows, j=v*s.cols+u, plane=cam.width*cam.height;
    float *grid=reinterpret_cast<float*>(s.backup)+j;
    float sx=float(cam.width)/s.cols, sy=float(cam.height)/s.rows;
    float px=(u+.5f)*sx-.5f+cam.dx,py=(v+.5f)*sy-.5f+cam.dy;
    sx=fmaxf(1.f,sx*.89f);
    sy=fmaxf(1.f,sy*.89f);
    int x0=max(0,__float2int_ru(px-sx)), x1=min(cam.width-1,__float2int_rd(px+sx));
    int y0=max(0,__float2int_ru(py-sy)), y1=min(cam.height-1,__float2int_rd(py+sy));
    float4 adj=*cam.offset;
    float3 diff={};
    float total=0.f;
    float ax=1.f/sx,ay=1.f/sy;
    for(int y=y0;y<=y1;y++){
        float wy=1.f-fabsf(float(y)-py)*ay;
        for(int x=x0;x<=x1;x++){
            int i=y*cam.width+x;
            float4 col=w.colors[i];
            float3 raw={float(cam.pixel(i)),float(cam.pixel(i+plane)),float(cam.pixel(i+2*plane))};
            float3 target=lens.compensate(cam,raw,x,y);
            target=target+(xyz(adj)+(target-float3{.45f,.45f,.45f})*adj.w)*.89f;
            float3 d=target-xyz(col);
            float wt=wy*(1.f-fabsf(float(x)-px)*ax);
            total+=wt;
            wt*=__saturatef(2.3f-2.3f*col.w);
            diff.x+=wt*fmaxf(-.36f,fminf(.36f,d.x));
            diff.y+=wt*fmaxf(-.36f,fminf(.36f,d.y));
            diff.z+=wt*fmaxf(-.36f,fminf(.36f,d.z));
        }
    }
    float w1=s.basis*.001f;
    diff=diff*(w1/fmaxf(1.e-6f,total));
    grid[0]=(1.f-w1)*grid[0]+.30f*diff.x+.55f*diff.y+.15f*diff.z;
    grid[size]=(1.f-w1)*grid[size]+diff.x-diff.y;
    grid[2*size]=(1.f-w1)*grid[2*size]+diff.z-diff.y;
}
