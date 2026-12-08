kernel void wg2_filter(device const half* w [[buffer(0)]],device half* u [[buffer(1)]],constant WG2& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
 if(i>=s.ci*s.co)return;
 float a[4][3];
 for(uint j=0;j<3;j++){
  float x=float(w[i*9+j]),y=float(w[i*9+3+j]),z=float(w[i*9+6+j]);
  a[0][j]=x;a[1][j]=(x+y+z)*0.5f;a[2][j]=(x-y+z)*0.5f;a[3][j]=z;
 }
 for(uint r=0;r<4;r++){
  float x=a[r][0],y=a[r][1],z=a[r][2];
  float4 v=float4(x,(x+y+z)*0.5f,(x-y+z)*0.5f,z);
  for(uint c=0;c<4;c++)u[(r*4+c)*s.co*s.ci+i]=half(v[c]);
 }
}

kernel void wg2_input(device const float* x [[buffer(0)]],device half* v [[buffer(1)]],constant WG2& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
 if(i>=s.rows*s.ci)return;
 uint t=s.base+i/s.ci,c=i%s.ci,tw=(s.w+1)/2;
 int yy=int(t/tw)*2-1,xx=int(t%tw)*2-1;
 float d[4][4],a[4][4];
 for(uint r=0;r<4;r++)for(uint j=0;j<4;j++){
  int y=yy+int(r),z=xx+int(j);
  d[r][j]=(y>=0&&z>=0&&y<int(s.h)&&z<int(s.w))?float(half(x[(uint(y)*s.w+uint(z))*s.ci+c])):0.f;
 }
 for(uint j=0;j<4;j++){
  a[0][j]=d[0][j]-d[2][j];a[1][j]=d[1][j]+d[2][j];a[2][j]=d[2][j]-d[1][j];a[3][j]=d[1][j]-d[3][j];
 }
 for(uint r=0;r<4;r++){
  float4 z=float4(a[r][0]-a[r][2],a[r][1]+a[r][2],a[r][2]-a[r][1],a[r][1]-a[r][3]);
  for(uint j=0;j<4;j++)v[(r*4+j)*s.rows*s.ci+i]=half(z[j]);
 }
}

kernel void wg2_input_half(device const half* x [[buffer(0)]],device half* v [[buffer(1)]],constant WG2& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
 if(i>=s.rows*s.ci)return;
 uint t=s.base+i/s.ci,c=i%s.ci,tw=(s.w+1)/2;
 int yy=int(t/tw)*2-1,xx=int(t%tw)*2-1;
 float d[4][4],a[4][4];
 for(uint r=0;r<4;r++)for(uint j=0;j<4;j++){
  int y=yy+int(r),z=xx+int(j);
  d[r][j]=(y>=0&&z>=0&&y<int(s.h)&&z<int(s.w))?float(half(x[(uint(y)*s.w+uint(z))*s.ci+c])):0.f;
 }
 for(uint j=0;j<4;j++){
  a[0][j]=d[0][j]-d[2][j];a[1][j]=d[1][j]+d[2][j];a[2][j]=d[2][j]-d[1][j];a[3][j]=d[1][j]-d[3][j];
 }
 for(uint r=0;r<4;r++){
  float4 z=float4(a[r][0]-a[r][2],a[r][1]+a[r][2],a[r][2]-a[r][1],a[r][1]-a[r][3]);
  for(uint j=0;j<4;j++)v[(r*4+j)*s.rows*s.ci+i]=half(z[j]);
 }
}

kernel void wg2_output(device const float* m [[buffer(0)]],device const half* bias [[buffer(1)]],device float* y [[buffer(2)]],constant WG2& s [[buffer(3)]],uint i [[thread_position_in_grid]]){
 if(i>=s.rows*s.co)return;
 uint t=s.base+i/s.co,c=i%s.co,tw=(s.w+1)/2,yy=(t/tw)*2,xx=(t%tw)*2;
 float a[2][4];
 for(uint j=0;j<4;j++){
  float p=m[j*s.rows*s.co+i],q=m[(4+j)*s.rows*s.co+i],r=m[(8+j)*s.rows*s.co+i],z=m[(12+j)*s.rows*s.co+i];
  a[0][j]=p+q+r;a[1][j]=q-r-z;
 }
 for(uint r=0;r<2;r++)if(yy+r<s.h){
  y[((yy+r)*s.w+xx)*s.co+c]=a[r][0]+a[r][1]+a[r][2]+float(bias[c]);
  if(xx+1<s.w)y[((yy+r)*s.w+xx+1)*s.co+c]=a[r][1]-a[r][2]-a[r][3]+float(bias[c]);
 }
}

kernel void wg2_gemm(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device float* y [[buffer(2)]], constant WG2& s [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    x+=g.z*s.rows*s.ci;w+=g.z*s.co*s.ci;y+=g.z*s.rows*s.co;
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.rows && z<depth)
                v=*reinterpret_cast<device const half4*>(x+r*s.ci+z);
            *reinterpret_cast<threadgroup half4*>(a+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        for(uint i=tid;i<N*K/4;i+=128){
            uint n=n0+i/(K/4),z=start+(i%(K/4))*4;
            half4 v=0;
            if(n<s.co&&z<depth)v=*reinterpret_cast<device const half4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup half4*>(bt+(i/(K/4))*LD+(i%(K/4))*4)=v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            if(r<s.rows&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0];
            if(r<s.rows&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1];
        }
    }
}

kernel void wg2_input_batch(device const float* x [[buffer(0)]],device half* v [[buffer(1)]],constant WG2Batch& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
 uint per=s.rows*s.ci;if(i>=per*s.batch)return;
 uint branch=i/per,local=i%per;
 x+=branch*s.h*s.w*s.ci;
 uint t=s.base+local/s.ci,c=local%s.ci,tw=(s.w+1)/2;
 int yy=int(t/tw)*2-1,xx=int(t%tw)*2-1;
 float d[4][4],a[4][4];
 for(uint r=0;r<4;r++)for(uint j=0;j<4;j++){
  int y=yy+int(r),z=xx+int(j);
  d[r][j]=(y>=0&&z>=0&&y<int(s.h)&&z<int(s.w))?float(half(x[(uint(y)*s.w+uint(z))*s.ci+c])):0.f;
 }
 for(uint j=0;j<4;j++){
  a[0][j]=d[0][j]-d[2][j];a[1][j]=d[1][j]+d[2][j];a[2][j]=d[2][j]-d[1][j];a[3][j]=d[1][j]-d[3][j];
 }
 for(uint r=0;r<4;r++){
  float4 z=float4(a[r][0]-a[r][2],a[r][1]+a[r][2],a[r][2]-a[r][1],a[r][1]-a[r][3]);
  for(uint j=0;j<4;j++)v[(r*4+j)*per*s.batch+i]=half(z[j]);
 }
}

kernel void wg2_input_half_batch(device const half* x [[buffer(0)]],device half* v [[buffer(1)]],constant WG2Batch& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
 uint per=s.rows*s.ci;if(i>=per*s.batch)return;
 uint branch=i/per,local=i%per;
 x+=branch*s.h*s.w*s.ci;
 uint t=s.base+local/s.ci,c=local%s.ci,tw=(s.w+1)/2;
 int yy=int(t/tw)*2-1,xx=int(t%tw)*2-1;
 float d[4][4],a[4][4];
 for(uint r=0;r<4;r++)for(uint j=0;j<4;j++){
  int y=yy+int(r),z=xx+int(j);
  d[r][j]=(y>=0&&z>=0&&y<int(s.h)&&z<int(s.w))?float(half(x[(uint(y)*s.w+uint(z))*s.ci+c])):0.f;
 }
 for(uint j=0;j<4;j++){
  a[0][j]=d[0][j]-d[2][j];a[1][j]=d[1][j]+d[2][j];a[2][j]=d[2][j]-d[1][j];a[3][j]=d[1][j]-d[3][j];
 }
 for(uint r=0;r<4;r++){
  float4 z=float4(a[r][0]-a[r][2],a[r][1]+a[r][2],a[r][2]-a[r][1],a[r][1]-a[r][3]);
  for(uint j=0;j<4;j++)v[(r*4+j)*per*s.batch+i]=half(z[j]);
 }
}

kernel void wg2_output_batch(device const float* m [[buffer(0)]],device const half* bias [[buffer(1)]],device float* y [[buffer(2)]],constant WG2Batch& s [[buffer(3)]],uint i [[thread_position_in_grid]]){
 uint per=s.rows*s.co;if(i>=per*s.batch)return;
 uint branch=i/per,local=i%per;
 y+=branch*s.h*s.w*s.co;
 uint t=s.base+local/s.co,c=local%s.co,tw=(s.w+1)/2,yy=(t/tw)*2,xx=(t%tw)*2;
 float a[2][4];
 for(uint j=0;j<4;j++){
  float p=m[j*per*s.batch+i],q=m[(4+j)*per*s.batch+i],r=m[(8+j)*per*s.batch+i],z=m[(12+j)*per*s.batch+i];
  a[0][j]=p+q+r;a[1][j]=q-r-z;
 }
 for(uint r=0;r<2;r++)if(yy+r<s.h){
  y[((yy+r)*s.w+xx)*s.co+c]=a[r][0]+a[r][1]+a[r][2]+float(bias[c]);
  if(xx+1<s.w)y[((yy+r)*s.w+xx+1)*s.co+c]=a[r][1]-a[r][2]-a[r][3]+float(bias[c]);
 }
}

// F(4,3): separable transforms. FP32 arithmetic, FP16 transformed
// operands, FP32 GEMM accumulation/output transform. Opt-in precision path.
constant float WG4_G[6][3]={{.25f,0,0},{-1.f/6,-1.f/6,-1.f/6},{-1.f/6,1.f/6,-1.f/6},{1.f/24,1.f/12,1.f/6},{1.f/24,-1.f/12,1.f/6},{0,0,1}};
constant float WG4_B[6][6]={{4,0,-5,0,1,0},{0,-4,-4,1,1,0},{0,4,-4,-1,1,0},{0,-2,-1,2,1,0},{0,2,-1,-2,1,0},{0,4,0,-5,0,1}};
constant float WG4_A[4][6]={{1,1,1,1,1,0},{0,1,-1,2,-2,0},{0,1,1,4,4,0},{0,1,-1,8,-8,1}};
kernel void wg4_filter(device const half* w [[buffer(0)]],device half* u [[buffer(1)]],constant WG2& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
 if(i>=s.ci*s.co)return;
 float a[6][3];
 #pragma clang loop unroll(full)
 for(uint r=0;r<6;r++)for(uint j=0;j<3;j++){
  float v=0;for(uint k=0;k<3;k++)v+=WG4_G[r][k]*float(w[i*9+k*3+j]);a[r][j]=v;
 }
 #pragma clang loop unroll(full)
 for(uint r=0;r<6;r++)for(uint j=0;j<6;j++){
  float v=0;for(uint k=0;k<3;k++)v+=a[r][k]*WG4_G[j][k];u[(r*6+j)*s.co*s.ci+i]=half(v);
 }
}
template<typename T>
inline void wg4_input_impl(device const T* x,device half* v,constant WG2& s,uint i){
 if(i>=s.rows*s.ci)return;
 uint t=s.base+i/s.ci,c=i%s.ci,tw=(s.w+3)/4;
 int yy=int(t/tw)*4-1,xx=int(t%tw)*4-1;
 float d[6][6],a[6][6];
 #pragma clang loop unroll(full)
 for(uint r=0;r<6;r++)for(uint j=0;j<6;j++){
  int y=yy+int(r),z=xx+int(j);
  d[r][j]=(y>=0&&z>=0&&y<int(s.h)&&z<int(s.w))?float(half(x[(uint(y)*s.w+uint(z))*s.ci+c])):0.f;
 }
 #pragma clang loop unroll(full)
 for(uint r=0;r<6;r++)for(uint j=0;j<6;j++){
  float z=0;for(uint k=0;k<6;k++)z+=WG4_B[r][k]*d[k][j];a[r][j]=z;
 }
 #pragma clang loop unroll(full)
 for(uint r=0;r<6;r++)for(uint j=0;j<6;j++){
  float z=0;for(uint k=0;k<6;k++)z+=a[r][k]*WG4_B[j][k];v[(r*6+j)*s.rows*s.ci+i]=half(z);
 }
}
kernel void wg4_input(device const float* x [[buffer(0)]],device half* v [[buffer(1)]],constant WG2& s [[buffer(2)]],uint i [[thread_position_in_grid]]){wg4_input_impl(x,v,s,i);}
kernel void wg4_input_half(device const half* x [[buffer(0)]],device half* v [[buffer(1)]],constant WG2& s [[buffer(2)]],uint i [[thread_position_in_grid]]){wg4_input_impl(x,v,s,i);}
kernel void wg4_output(device const float* m [[buffer(0)]],device const half* bias [[buffer(1)]],device float* y [[buffer(2)]],constant WG2& s [[buffer(3)]],uint i [[thread_position_in_grid]]){
 if(i>=s.rows*s.co)return;
 uint t=s.base+i/s.co,c=i%s.co,tw=(s.w+3)/4,yy=(t/tw)*4,xx=(t%tw)*4;
 float a[4][6];
 #pragma clang loop unroll(full)
 for(uint r=0;r<4;r++)for(uint j=0;j<6;j++){
  float z=0;for(uint k=0;k<6;k++)z+=WG4_A[r][k]*m[(k*6+j)*s.rows*s.co+i];a[r][j]=z;
 }
 #pragma clang loop unroll(full)
 for(uint r=0;r<4;r++)for(uint j=0;j<4;j++)if(yy+r<s.h&&xx+j<s.w){
  float z=0;for(uint k=0;k<6;k++)z+=a[r][k]*WG4_A[j][k];y[((yy+r)*s.w+xx+j)*s.co+c]=z+float(bias[c]);
 }
}

kernel void wg_up_filter(device const half* w [[buffer(0)]],device half* u [[buffer(1)]],constant WG2& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
 if(i>=s.ci*s.co)return;
 float a[4][3];
 for(uint j=0;j<3;j++){
  float x=float(w[i*9+j]),y=float(w[i*9+3+j]),z=float(w[i*9+6+j]);
  a[0][j]=x;a[1][j]=(x+y+z)*0.5f;a[2][j]=(x-y+z)*0.5f;a[3][j]=z;
 }
 for(uint r=0;r<4;r++){
  float x=a[r][0],y=a[r][1],z=a[r][2];
  float4 v=float4(x,(x+y+z)*0.5f,(x-y+z)*0.5f,z);
  if(r!=2)for(uint c=0;c<4;c++)if(c!=2)u[((r-(r==3))*3+c-(c==3))*s.co*s.ci+i]=half(v[c]);
 }
}
// One output 2x2 tile corresponds to one input pixel. The nearest
// expansion repeats the center sample in both axes, making transform
// row/column 2 identically zero. Only the 3x3 nonzero plane grid remains.
kernel void wg_up_input(device const float* x [[buffer(0)]],device half* v [[buffer(1)]],constant WG2& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
 if(i>=s.rows*s.ci)return;
 uint t=s.base+i/s.ci,c=i%s.ci,w=s.w/2,h=s.h/2;
 int yy=int(t/w),xx=int(t%w);
 float d[3][3],a[3][3];
 for(uint r=0;r<3;r++)for(uint j=0;j<3;j++){
  int y=yy+int(r)-1,z=xx+int(j)-1;
  d[r][j]=(y>=0&&z>=0&&y<int(h)&&z<int(w))?float(half(x[(uint(y)*w+uint(z))*s.ci+c])):0.f;
 }
 for(uint j=0;j<3;j++){a[0][j]=d[0][j]-d[1][j];a[1][j]=d[1][j]+d[1][j];a[2][j]=d[1][j]-d[2][j];}
 for(uint r=0;r<3;r++){
  float3 z=float3(a[r][0]-a[r][1],a[r][1]+a[r][1],a[r][1]-a[r][2]);
  for(uint j=0;j<3;j++)v[(r*3+j)*s.rows*s.ci+i]=half(z[j]);
 }
}
kernel void wg_up_output(device const float* m [[buffer(0)]],device const half* bias [[buffer(1)]],device float* y [[buffer(2)]],constant WG2& s [[buffer(3)]],uint i [[thread_position_in_grid]]){
 if(i>=s.rows*s.co)return;
 uint t=s.base+i/s.co,c=i%s.co,tw=s.w/2,yy=(t/tw)*2,xx=(t%tw)*2;
 float a[2][3];
 for(uint j=0;j<3;j++){
  float p=m[j*s.rows*s.co+i],q=m[(3+j)*s.rows*s.co+i],z=m[(6+j)*s.rows*s.co+i];
  a[0][j]=p+q;a[1][j]=q-z;
 }
 for(uint r=0;r<2;r++){
  y[((yy+r)*s.w+xx)*s.co+c]=a[r][0]+a[r][1]+float(bias[c]);
  y[((yy+r)*s.w+xx+1)*s.co+c]=a[r][1]-a[r][2]+float(bias[c]);
 }
}

kernel void wg2_output_add(device const float* m [[buffer(0)]],device const half* bias [[buffer(1)]],device float* y [[buffer(2)]],constant WG2& s [[buffer(3)]],uint i [[thread_position_in_grid]]){
 if(i>=s.rows*s.co)return;
 uint t=s.base+i/s.co,c=i%s.co,tw=(s.w+1)/2,yy=(t/tw)*2,xx=(t%tw)*2;
 float a[2][4];
 for(uint j=0;j<4;j++){
  float p=m[j*s.rows*s.co+i],q=m[(4+j)*s.rows*s.co+i],r=m[(8+j)*s.rows*s.co+i],z=m[(12+j)*s.rows*s.co+i];
  a[0][j]=p+q+r;a[1][j]=q-r-z;
 }
 for(uint r=0;r<2;r++)if(yy+r<s.h){
  y[((yy+r)*s.w+xx)*s.co+c]+=a[r][0]+a[r][1]+a[r][2]+float(bias[c]);
  if(xx+1<s.w)y[((yy+r)*s.w+xx+1)*s.co+c]+=a[r][1]-a[r][2]-a[r][3]+float(bias[c]);
 }
}

kernel void wg4_output_add(device const float* m [[buffer(0)]],device const half* bias [[buffer(1)]],device float* y [[buffer(2)]],constant WG2& s [[buffer(3)]],uint i [[thread_position_in_grid]]){
 if(i>=s.rows*s.co)return;
 uint t=s.base+i/s.co,c=i%s.co,tw=(s.w+3)/4,yy=(t/tw)*4,xx=(t%tw)*4;
 float a[4][6];
 #pragma clang loop unroll(full)
 for(uint r=0;r<4;r++)for(uint j=0;j<6;j++){
  float z=0;for(uint k=0;k<6;k++)z+=WG4_A[r][k]*m[(k*6+j)*s.rows*s.co+i];a[r][j]=z;
 }
 #pragma clang loop unroll(full)
 for(uint r=0;r<4;r++)for(uint j=0;j<4;j++)if(yy+r<s.h&&xx+j<s.w){
  float z=0;for(uint k=0;k<6;k++)z+=a[r][k]*WG4_A[j][k];y[((yy+r)*s.w+xx+j)*s.co+c]+=z+float(bias[c]);
 }
}

kernel void wg2_input_norm(device const float* x [[buffer(0)]],device half* v [[buffer(1)]],device const half* nw [[buffer(2)]],device const half* nb [[buffer(3)]],device const float* st [[buffer(4)]],constant WG2& s [[buffer(5)]],uint i [[thread_position_in_grid]]){
 if(i>=s.rows*s.ci)return;
 uint t=s.base+i/s.ci,c=i%s.ci,tw=(s.w+1)/2;
 int yy=int(t/tw)*2-1,xx=int(t%tw)*2-1;
 float d[4][4],a[4][4];
 for(uint r=0;r<4;r++)for(uint j=0;j<4;j++){
  int y=yy+int(r),z=xx+int(j);
  float val=0.f;
  if(y>=0&&z>=0&&y<int(s.h)&&z<int(s.w)){
   uint g=c/(s.ci/32);
   float q=(x[(uint(y)*s.w+uint(z))*s.ci+c]-st[g*2])*st[g*2+1]*float(nw[c])+float(nb[c]);
   val=float(half(q/(1+exp(-q))));
  }
  d[r][j]=val;
 }
 for(uint j=0;j<4;j++){
  a[0][j]=d[0][j]-d[2][j];a[1][j]=d[1][j]+d[2][j];a[2][j]=d[2][j]-d[1][j];a[3][j]=d[1][j]-d[3][j];
 }
 for(uint r=0;r<4;r++){
  float4 z=float4(a[r][0]-a[r][2],a[r][1]+a[r][2],a[r][2]-a[r][1],a[r][1]-a[r][3]);
  for(uint j=0;j<4;j++)v[(r*4+j)*s.rows*s.ci+i]=half(z[j]);
 }
}

kernel void wg4_input_norm(device const float* x [[buffer(0)]],device half* v [[buffer(1)]],device const half* nw [[buffer(2)]],device const half* nb [[buffer(3)]],device const float* st [[buffer(4)]],constant WG2& s [[buffer(5)]],uint i [[thread_position_in_grid]]){
 if(i>=s.rows*s.ci)return;
 uint t=s.base+i/s.ci,c=i%s.ci,tw=(s.w+3)/4;
 int yy=int(t/tw)*4-1,xx=int(t%tw)*4-1;
 float d[6][6],a[6][6];
 #pragma clang loop unroll(full)
 for(uint r=0;r<6;r++)for(uint j=0;j<6;j++){
  int y=yy+int(r),z=xx+int(j);
  float val=0.f;
  if(y>=0&&z>=0&&y<int(s.h)&&z<int(s.w)){
   uint g=c/(s.ci/32);
   float q=(x[(uint(y)*s.w+uint(z))*s.ci+c]-st[g*2])*st[g*2+1]*float(nw[c])+float(nb[c]);
   val=float(half(q/(1+exp(-q))));
  }
  d[r][j]=val;
 }
 #pragma clang loop unroll(full)
 for(uint r=0;r<6;r++)for(uint j=0;j<6;j++){
  float z=0;for(uint k=0;k<6;k++)z+=WG4_B[r][k]*d[k][j];a[r][j]=z;
 }
 #pragma clang loop unroll(full)
 for(uint r=0;r<6;r++)for(uint j=0;j<6;j++){
  float z=0;for(uint k=0;k<6;k++)z+=a[r][k]*WG4_B[j][k];v[(r*6+j)*s.rows*s.ci+i]=half(z);
 }
}

kernel void wg2_gemm_aligned(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device float* y [[buffer(2)]], constant WG2& s [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    x+=g.z*s.rows*s.ci;w+=g.z*s.co*s.ci;y+=g.z*s.rows*s.co;
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/8;i+=128){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
              *reinterpret_cast<device const uint4*>(x+r*depth+z);
        }
        for(uint i=tid;i<N*K/8;i+=128){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
              *reinterpret_cast<device const uint4*>(w+n*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            *reinterpret_cast<device float2*>(y+r*s.co+n)=float2(c[i][j].thread_elements()[0],c[i][j].thread_elements()[1]);
        }
    }
}
