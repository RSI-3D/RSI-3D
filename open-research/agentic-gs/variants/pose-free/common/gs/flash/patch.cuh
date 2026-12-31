// Subpixel track refinement by inverse compositional patch registration.
// One warp per observation. Reuse the same normal matrix through all steps
// at a given patch size. Fit a local affine warp plus contrast and offset.
struct View {
    float3 r[3],c;
};
__device__ __forceinline__ float dot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ __forceinline__ float3 operator+(float3 a,float3 b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ __forceinline__ float3 operator-(float3 a,float3 b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ __forceinline__ float3 operator*(float3 a,float f){return {a.x*f,a.y*f,a.z*f};}
__device__ __forceinline__ float3 unit(float3 d){return d*rsqrtf(dot(d,d)+1.e-20f);}
__device__ __forceinline__ float sat(float v){return fminf(1.f,fmaxf(v,0.f));}
__device__ __forceinline__ float total(float v){
    #pragma unroll
    for(int j=16;j>0;j>>=1)v+=__shfl_xor_sync(0xffffffff,v,j);
    return v;
}
struct Image {
    const unsigned char* p;
    int w,h;
    __device__ float get(float u,float v) const {
        u=fminf(fmaxf(u,0.f),w-1.001f);v=fminf(fmaxf(v,0.f),h-1.001f);
        int x=int(u),y=int(v);
        const unsigned char* a=p+y*w+x;
        float b=a[0]+(a[1]-a[0])*(u-x);
        float d=a[w]+(a[w+1]-a[w])*(u-x);
        return (b+(d-b)*(v-y))*(1.f/255.f)-.5f;
    }
};
struct Map {
    float x,y,a,b,c,d;
    __device__ void compose(const float* update,float radius) {
        // Apply an inverse local translation and affine increment.
        float scale=1.f/fmaxf(.45f,update[6]);
        float u=update[0]*scale,v=update[1]*scale;
        scale*=1.f/radius;
        float aa=update[2]*scale,ab=update[3]*scale;
        float ac=update[4]*scale,ad=update[5]*scale;
        float damp=fminf(1.f,1.f/sqrtf(.5f*(u*u+v*v)+16.f*(aa*aa+ab*ab+ac*ac+ad*ad)+1.e-8f));
        aa=1.f+damp*aa;ad=1.f+damp*ad;ab*=damp;ac*=damp;
        float t=1.f/(aa*ad-ab*ac);
        float A=(a*ad-b*ac)*t,B=(-a*ab+b*aa)*t;
        float C=(c*ad-d*ac)*t,D=(-c*ab+d*aa)*t;
        a=A;b=B;c=C;d=D;
        x-=damp*(A*u+B*v);
        y-=damp*(C*u+D*v);
    }
};
__device__ float align(const Image& src,const Image& target,float2 q,Map& map,float radius,int steps){
    int l=threadIdx.x&31;
    float J[3][8],w[3],u[3],v[3];
    float sum=0,mean=0,var=0;
    #pragma unroll
    for(int k=0;k<3;k++){
        int pos=l+32*k;
        pos+=1+(pos>=8?1:0)+(pos>=88?1:0);
        u[k]=(pos%10-4.5f)*(1.f/4.5f);v[k]=(pos/10-4.5f)*(1.f/4.5f);
        w[k]=expf(-1.5f*(u[k]*u[k]+v[k]*v[k]));
        float x=q.x+u[k]*radius,y=q.y+v[k]*radius;
        float gx=.5f*(src.get(x+1,y)-src.get(x-1,y));
        float gy=.5f*(src.get(x,y+1)-src.get(x,y-1));
        float I=src.get(x,y);
        J[k][0]=gx;J[k][1]=gy;
        J[k][2]=gx*u[k];J[k][3]=gx*v[k];
        J[k][4]=gy*u[k];J[k][5]=gy*v[k];
        J[k][6]=I;J[k][7]=1.f;
        sum+=w[k];mean+=w[k]*I;var+=w[k]*I*I;
    }
    sum=total(sum);mean=total(mean);var=total(var)-mean*mean/sum;
    if(!(var>.00008f*sum))return 0;
    // Form the normal matrix. Lane r stores row r and specializes its
    // right-hand side for all 96 patch samples.
    float H[8],B[8];
    #pragma unroll
    for(int i=0;i<8;i++){
        H[i]=0.f;
        B[i]=(l==i);
    }
    float texture=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        #pragma unroll
        for(int j=0;j<=i;j++){
            float v=0;
            #pragma unroll
            for(int k=0;k<3;k++)v+=J[k][i]*J[k][j]*w[k];
            v=total(v);
            if(l==i)H[j]=v;
            if(l==j)H[i]=v;
            if(i<2&&i==j)texture+=v;
        }
    }
    #pragma unroll
    for(int j=0;j<8;j++){
        if(l==j)H[j]+=j==6?.0001f*var:j==7?.000001f:(j<2?.008f:.018f)*(texture+.01f);
    }
    #pragma unroll
    for(int j=0;j<8;j++){
        float r=1.f/fmaxf(1.e-9f,__shfl_sync(0xffffffff,H[j],j));
        float k=l==j?0.f:H[j];
        #pragma unroll
        for(int i=0;i<8;i++){
            float a=__shfl_sync(0xffffffff,H[i],j)*r;
            float b=__shfl_sync(0xffffffff,B[i],j)*r;
            H[i]=l==j?a:H[i]-k*a;
            B[i]=l==j?b:B[i]-k*b;
        }
    }
    float result=0;
    for(int it=0;it<=steps;it++){
        float value[3],rhs[8],delta[8],tt=0;
        #pragma unroll
        for(int k=0;k<3;k++){
            float x=map.x+(map.a*u[k]+map.b*v[k])*radius;
            float y=map.y+(map.c*u[k]+map.d*v[k])*radius;
            float t=target.get(x,y);
            value[k]=t*w[k];
            tt+=value[k]*t;
        }
        #pragma unroll
        for(int i=0;i<8;i++){
            float a=0.f;
            #pragma unroll
            for(int k=0;k<3;k++)a+=value[k]*J[k][i];
            rhs[i]=total(a);
        }
        float cov=rhs[6]-mean*rhs[7]/sum;
        float norm=total(tt)-rhs[7]*rhs[7]/sum;
        result=cov*rsqrtf(fmaxf(1.e-12f,norm*var));
        if(it==steps || result<.12f)break;
        float a=0;
        #pragma unroll
        for(int i=0;i<8;i++)a+=B[i]*rhs[i];
        #pragma unroll
        for(int i=0;i<8;i++)delta[i]=__shfl_sync(0xffffffff,a,i);
        map.compose(delta,radius);
    }
    return result;
}
extern "C" __global__ void patch(int count,const int* ref,const int* point,const int* cam,
      const float2* xy,const float* sigma,const float3* xyz,const View* views,const unsigned char* gray,
      int width,int height,float step,float cx,float cy,int iterations,float2* shift,float* confidence){
    int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(i>=count)return;
    int j=ref[point[i]];
    if(j==i)return;
    int a=cam[j],b=cam[i];
    View A=views[a],D=views[b];
    float3 x=xyz[point[i]];
    float3 u=x-A.c,v=x-D.c;
    float3 n=unit(u)+unit(v);
    float za=dot(A.r[2],u),zb=dot(D.r[2],v);
    if(za<=0||zb<=0||dot(n,n)<1.5f)return;
    float3 l=A.r[0]-u*(dot(n,A.r[0])/dot(n,u));
    float3 m=A.r[1]-u*(dot(n,A.r[1])/dot(n,u));
    float3 r=(D.r[0]-D.r[2]*(dot(D.r[0],v)/zb))*(za/zb);
    float3 s=(D.r[1]-D.r[2]*(dot(D.r[1],v)/zb))*(za/zb);
    float2 q={(xy[j].x+cx)/step-.5f,(xy[j].y+cy)/step-.5f};
    float2 z={(xy[i].x+cx)/step-.5f,(xy[i].y+cy)/step-.5f};
    Map W{z.x,z.y,dot(l,r),dot(m,r),dot(l,s),dot(m,s)};
    float det=W.a*W.d-W.b*W.c;
    if(det<.16f||det>6.f)return;
    float radius=fminf(10.f,fmaxf(4.5f,sigma[j]*2.2f/step));
    if(q.x<radius+1||q.y<radius+1||q.x>=width-radius-2||q.y>=height-radius-2)return;
    Image S{gray+(long long)a*width*height,width,height};
    Image T{gray+(long long)b*width*height,width,height};
    float score=align(S,T,q,W,radius,iterations);
    if(score<.55f)return;
    if(radius>5.f)score=align(S,T,q,W,4.f,4);
    float dx=W.x-z.x,dy=W.y-z.y;
    float ratio=(W.a*W.d-W.b*W.c)/det;
    float mag=sqrtf(dx*dx+dy*dy);
    float limit=fminf(4.f,1.2f+.52f*sigma[i]/step);
    if(!(ratio>.45f && ratio<2.2f && mag<limit && score>.62f))return;
    if((threadIdx.x&31)==0){
        shift[i]={dx*step,dy*step};
        confidence[i]=sat((score-.62f)/.32f)*sat(3.f*(1.f-mag/limit));
    }
}
