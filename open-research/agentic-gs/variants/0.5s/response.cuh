#pragma once
// Robust local regression of the late-stage radiance error. Each pass
// supplies a staggered set of samples in a group of 4x4 full pixels.
// The grid contains only learned coefficients, not the observations.
__device__ int quantize(float v) {
    return __float2int_rn(fminf(127.f,fmaxf(-127.f,512.f*v)));
}
// Factor the fitted coefficients into a low frequency opponent-color
// average and four regularized brightness coefficients. Each brightness
// term pools alternating pixel phases from its two-by-two region.
__device__ int gradientLevel(float v){
    int b=min(7,__float2int_rn(1.36f*__log2f(1.f+100.f*fabsf(v))));
    return 7+(v<0.f?-b:b);
}
__global__ void estimateBands(Camera cam, Lens lens, Workspace w,
                             signed char *output,int width,int height,
                             float history,float precision,float detail,float *geom,float invRadius,Camera full) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width*height || unsigned(*w.count)>unsigned(w.capacity)) return;
    int x=2*(i%width),y=2*(i/width),plane=cam.width*cam.height;
    float3 sum={};
    float weight=0;
    int xoff=__float2int_rn(.5f*(full.width+1)-cam.width-2.f*cam.dx);
    int yoff=__float2int_rn(.5f*(full.height+1)-cam.height-2.f*cam.dy);
    int area=full.width*full.height;
    float reds[4],blues[4];
    float values[4],conf[4];
    const float3 luma={.30f,.55f,.15f};
    #pragma unroll
    for (int j=0;j<4;j++) {
        int u=min(cam.width-1,x+(j&1)),v=min(cam.height-1,y+(j>>1));
        int k=u+v*cam.width;
        float3 t={cam.image[k],cam.image[k+plane],cam.image[k+2*plane]};
        float3 e=lens.compensate(cam,t,u,v)-xyz(w.colors[k]);
        float p=rsqrtf(1.f+precision*dot(e,e));
        conf[j]=p;
        reds[j]=e.x-e.y;
        blues[j]=e.z-e.y;
        values[j]=dot(e,luma);
        // Fit a tangent pair for the high-frequency brightness residual.
        int fx=2*u+xoff,fy=2*v+yoff;
        float slopes[4], observed=0.f, predicted=0.f;
        float band[4];
        #pragma unroll
        for(int b=0;b<4;b++){
            int dx=(b==1)-(b==0),dy=(b==3)-(b==2);
            int at=min(full.width-1,max(0,fx+dx))+full.width*min(full.height-1,max(0,fy+dy));
            int ray=min(cam.width-1,max(0,u+dx))+cam.width*min(cam.height-1,max(0,v+dy));
            float3 raw={full.image[at],full.image[at+area],full.image[at+2*area]};
            float obs=dot(raw,luma),g=dot(xyz(w.colors[ray]),luma);
            slopes[b]=obs-.5f*g;
            // The gap between second differences at two radii is
            // insensitive to constant, affine and quadratic signals.
            // Store a regularized fine-scale curvature in each axis.
            int at2=min(full.width-1,max(0,fx+2*dx))+full.width*min(full.height-1,max(0,fy+2*dy));
            float3 edge={full.image[at2],full.image[at2+area],full.image[at2+2*area]};
            band[b]=obs-.25f*dot(edge,luma);
            observed+=obs;
            predicted+=g;
        }
        int tx=gradientLevel(slopes[1]-slopes[0]);
        int ty=gradientLevel(slopes[3]-slopes[2]);
        output[(6+j)*width*height+i]=tx|(ty<<4);
        // Reduce staggered sample aliasing by filtering the error.
        // The model stencil is twice as wide as the target stencil,
        // so compensate its second derivative by a factor of four.
        float curv=.25f*observed-dot(t,luma)-.25f*(.25f*predicted-dot(xyz(w.colors[k]),luma));
        int hx=gradientLevel(band[0]+band[1]-1.5f*dot(t,luma));
        int hy=gradientLevel(band[2]+band[3]-1.5f*dot(t,luma));
        output[(10+j)*width*height+i]=hx|(hy<<4);
        float shift=.19f*curv;
        values[j]+=shift;
        e.x+=shift;e.y+=shift;e.z+=shift;
        sum=sum+e*p;
        weight+=p;
    }
    int stride=width*height;
    float3 mean=sum*(1.f/fmaxf(weight,.0001f));
    float a=dot(mean,luma);
    float beta=output[i]>-128 ? history:0;
    if(i==0) {
        // Grid reference coordinates shift by half a cell between the
        // two sample parities. Track the effective optical center.
        float dx=cam.width*.5f+cam.dx-width;
        float dy=cam.height*.5f+cam.dy-height;
        geom[9]=dx+beta*(geom[9]-dx);
        geom[10]=dy+beta*(geom[10]-dy);
        geom[11]=1.f;
    }
    // Regularize the fine deviations from each opponent-color fit
    // and project onto horizontal and vertical Haar detail modes.
    int tones=0;
    #pragma unroll
    for(int c=0;c<2;c++){
        float dx=0.f,dy=0.f;
        #pragma unroll
        for(int j=0;j<4;j++){
            float v=c? blues[j]-(mean.z-mean.y):reds[j]-(mean.x-mean.y);
            float a=256.f*v*(.68f+.32f*conf[j])*rsqrtf(1.f+165.f*v*v);
            dx+=j&1?a:-a;
            dy+=j&2?a:-a;
        }
        // Closest signed direction in the table, with zero, two
        // axial magnitudes and the four diagonals.
        float x=fabsf(dx),y=fabsf(dy),m=fmaxf(x,y);
        float small=4.f*m-8.f,big=16.f*m-128.f,diagonal=7.f*(x+y)-49.f;
        int axis=x>=y?1+int(dx<0.f):3+int(dy<0.f);
        int key=big>small?4+axis:small>0.f?axis:0;
        if(diagonal>fmaxf(0.f,fmaxf(small,big)))key=9+int(dx<0.f)+2*int(dy<0.f);
        tones|=key<<(4*c);
    }
    output[i+14*stride]=tones;
    #pragma unroll
    for(int j=0;j<6;j++){
        float estimate;
        if(j<4){
            float u=values[j]-a;
            float gain=detail*(.45f+.55f*conf[j]);
            estimate=a+gain*u*rsqrtf(1.f+50.f*u*u);
        } else {
            estimate=(j==4 ? mean.x-mean.y : mean.z-mean.y)*2.f;
        }
        int k=i+j*stride;
        output[k]=quantize(estimate*(1.f-beta)+float(output[k])*(beta/512.f));
    }
}
extern "C" void learnBands(const Camera *cam,const Schedule *sched,const Workspace *workspace,
                          signed char *output,int width,int height,float history,float precision,float detail,float *geom,const Camera *full) {
    Lens lens={sched->linear,sched->quartic,sched->pedestal,sched->curve};
    estimateBands<<<(width*height+127)/128,128>>>(*cam,lens,*workspace,output,width,height,history,precision,detail,geom,sched->invRadius,*full);
}
