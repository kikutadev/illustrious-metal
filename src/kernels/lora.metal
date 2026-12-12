// Check the exact stored FP16 bits, not an FP32 intermediate. Nonfinite
// output is rejected before the buffer can be published.
inline void store_lora_checked(device half* dst,uint index,half value,device atomic_uint* bad) {
    dst[index]=value;
    if((as_type<ushort>(value)&0x7c00u)==0x7c00u)
        atomic_fetch_or_explicit(bad,1u,memory_order_relaxed);
}

// Tucker convolution: Down[R,C] and Mid[R,R,KH,KW] -> Down'[R,C,KH,KW].
kernel void lora_contract_mid(device const float* down [[buffer(0)]],
 device const float* mid [[buffer(1)]],device float* output [[buffer(2)]],
 constant uint* p [[buffer(3)]],uint id [[thread_position_in_grid]]) {
    if(id>=p[3])return;
    uint r=p[0], c=p[1], spatial=p[2], k=id%spatial, col=(id/spatial)%c, row=id/(c*spatial);
    float sum=0.f;
    for(uint t=0;t<r;t++)sum=fma(mid[(row*r+t)*spatial+k],down[t*c+col],sum);
    output[id]=sum;
}

// Matrix LoHa: two independent products with an elementwise multiplication.
// Only threadgroup tiles and a scalar accumulator per output are required.
inline float lora_tile_dot(device const float* up,device const float* down,
 threadgroup float (&a)[16][16],threadgroup float (&b)[16][16],
 uint row,uint col,uint o,uint i,uint rank,uint tid) {
    float sum=0.f;
    for(uint t=0;t<rank;t+=16){
        uint u=t+tid/16,v=t+tid%16;
        a[tid/16][tid%16]=(u<rank&&col<i)?down[u*i+col]:0.f;
        b[tid/16][tid%16]=(row<o&&v<rank)?up[row*rank+v]:0.f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<16;j++)sum=fma(b[tid/16][j],a[j][tid%16],sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return sum;
}
kernel void lora_merge_hadamard(device const float* a [[buffer(0)]],
 device const float* b [[buffer(1)]],device const float* c [[buffer(2)]],
 device const float* d [[buffer(3)]],device half* w [[buffer(4)]],
 device atomic_uint* bad [[buffer(5)]],constant uint* p [[buffer(6)]],
 uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    uint row=g.y*16+tid/16,col=g.x*16+tid%16,o=p[0],i=p[1];
    threadgroup float ta[16][16],tb[16][16];
    float x=lora_tile_dot(a,b,ta,tb,row,col,o,i,p[2],tid);
    float y=lora_tile_dot(c,d,ta,tb,row,col,o,i,p[3],tid);
    if(row<o&&col<i){uint ix=row*i+col;store_lora_checked(w,ix,half(float(w[ix])+as_type<float>(p[4])*(x*y)),bad);}
}
// Direct Kronecker factors, including a spatial kernel in the second factor.
kernel void lora_merge_kron(device const float* a [[buffer(0)]],
 device const float* b [[buffer(1)]],device half* w [[buffer(2)]],
 device atomic_uint* bad [[buffer(3)]],constant uint* p [[buffer(4)]],
 uint ix [[thread_position_in_grid]]) {
    if(ix>=p[0])return;
    uint i=p[1],bo=p[2],bi=p[3],row=ix/i,col=ix%i;
    float delta=a[(row/bo)*(i/bi)+col/bi]*b[(row%bo)*bi+col%bi];
    store_lora_checked(w,ix,half(float(w[ix])+as_type<float>(p[4])*delta),bad);
}
inline float lora_dot(device const float* up,device const float* down,
 uint row,uint col,uint i,uint r) {
    float sum=0.f;
    for(uint t=0;t<r;t++)sum=fma(up[row*r+t],down[t*i+col],sum);
    return sum;
}
// Match ComfyUI's two normalization conventions: output-axis uses the
// current base weight norm; input-axis uses the weight with the LoRA delta.
kernel void lora_dora_norm(device const float* up [[buffer(0)]],
 device const float* down [[buffer(1)]],device const half* w [[buffer(2)]],
 device float* norm [[buffer(3)]],constant uint* p [[buffer(4)]],
 uint group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    uint o=p[0],i=p[1],r=p[2],spatial=i/p[3],axis=p[4];
    uint count=axis?i:o*spatial;
    float alpha=as_type<float>(p[5]),sum=0.f;
    for(uint j=tid;j<count;j+=256){
        uint row=axis?group:j/spatial,col=axis?j:group*spatial+j%spatial;
        float v=float(w[row*i+col]);
        if(!axis)v+=alpha*lora_dot(up,down,row,col,i,r);
        sum=fma(v,v,sum);
    }
    threadgroup float partial[256];partial[tid]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint step=128;step>0;step/=2){
        if(tid<step)partial[tid]+=partial[tid+step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(tid==0)norm[group]=sqrt(partial[0])+0x1p-23f;
}
kernel void lora_dora_apply(device const float* up [[buffer(0)]],
 device const float* down [[buffer(1)]],device half* w [[buffer(2)]],
 device const float* magnitude [[buffer(3)]],device const float* norm [[buffer(4)]],
 device atomic_uint* bad [[buffer(5)]],constant uint* p [[buffer(6)]],
 uint ix [[thread_position_in_grid]]) {
    uint o=p[0],i=p[1],r=p[2];
    if(ix>=o*i)return;
    uint row=ix/i,col=ix%i,g=p[4]?row:col/(i/p[3]);
    float base=float(w[ix]),strength=as_type<float>(p[6]);
    float target=(base+as_type<float>(p[5])*lora_dot(up,down,row,col,i,r))*(magnitude[g]/norm[g]);
    if(!isfinite(norm[g]))atomic_fetch_or_explicit(bad,1u,memory_order_relaxed);
    store_lora_checked(w,ix,half(strength==1.f?target:base+strength*(target-base)),bad);
}

// Rank-one sliders are an outer product; no padded matrix tiles or barriers.
kernel void lora_merge_rank1(device const half* up [[buffer(0)]],
 device const half* down [[buffer(1)]],device half* w [[buffer(2)]],
 device atomic_uint* bad [[buffer(3)]],constant uint* p [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]]) {
    uint row=g.y, col=g.x*256+tid, i=p[1];
    if(row>=p[0]||col>=i)return;
    uint ix=row*i+col;
    float sum=float(up[row])*float(down[col]);
    store_lora_checked(w,ix,half(float(w[ix])+as_type<float>(p[3])*sum),bad);
}

// One 64x64 output tile: Up[O,R] times Down[R,I], FP32 accumulation.
// Store the merged checkpoint directly, including edge tiles.
kernel void lora_merge(device const half* x [[buffer(0)]],device const half* w [[buffer(1)]],
 device half* y [[buffer(2)]],device atomic_uint* bad [[buffer(3)]],constant uint* s [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s[2];
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K;i+=128){
            uint r=r0+i/K,k=start+i%K;
            a[(i/K)*LD+i%K]=(r<s[0]&&k<depth)?x[r*depth+k]:half(0);
        }
        for(uint i=tid;i<N*K;i+=128){
            uint n=n0+i/K,k=start+i%K;
            bt[(i/K)*LD+i%K]=(n<s[1]&&k<depth)?w[k*s[1]+n]:half(0);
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
            float scale=as_type<float>(s[3]);
            if(r<s[0]&&n<s[1])store_lora_checked(y,r*s[1]+n,half(float(y[r*s[1]+n])+scale*c[i][j].thread_elements()[0]),bad);
            if(r<s[0]&&n+1<s[1])store_lora_checked(y,r*s[1]+n+1,half(float(y[r*s[1]+n+1])+scale*c[i][j].thread_elements()[1]),bad);
        }
    }
}

kernel void lora_merge_float(device const float* up [[buffer(0)]],device const float* down [[buffer(1)]],device half* w [[buffer(2)]],device atomic_uint* bad [[buffer(3)]],constant uint* p [[buffer(4)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    uint row=g.y*16+tid/16,col=g.x*16+tid%16,o=p[0],i=p[1],rank=p[2];
    threadgroup float a[16][16],b[16][16];
    float sum=0.f;
    for(uint t=0;t<rank;t+=16){
        uint u=t+tid/16,v=t+tid%16;
        a[tid/16][tid%16]=(u<rank&&col<i)?down[u*i+col]:0.f;
        b[tid/16][tid%16]=(row<o&&v<rank)?up[row*rank+v]:0.f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<16;j++)sum=fma(b[tid/16][j],a[j][tid%16],sum);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(row<o&&col<i){uint ix=row*i+col;store_lora_checked(w,ix,half(float(w[ix])+as_type<float>(p[3])*sum),bad);}
}
