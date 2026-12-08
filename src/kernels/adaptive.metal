// Cache the residual before the spatial transformer's outer skip addition.
kernel void spatial_delta(device const float* z [[buffer(0)]],device half* d [[buffer(1)]],constant uint& n [[buffer(2)]],uint i [[thread_position_in_grid]]){
 if(i<n)d[i]=half(z[i]);
}
kernel void spatial_reuse(device const float* x [[buffer(0)]],device const half* d [[buffer(1)]],device float* y [[buffer(2)]],constant uint& n [[buffer(3)]],uint i [[thread_position_in_grid]]){
 if(i<n)y[i]=x[i]+float(d[i]);
}

// One group per 256-element segment; reduce absolute input difference and
// reference magnitude. The host reduces only the resulting pairs per branch.
kernel void spatial_change(device const float* x [[buffer(0)]],device const half* ref [[buffer(1)]],device float2* out [[buffer(2)]],constant uint& n [[buffer(3)]],uint tid [[thread_index_in_threadgroup]],uint gid [[threadgroup_position_in_grid]]){
 uint i=gid*256+tid;
 float v=i<n?float(ref[i]):0.f;
 float a=i<n?abs(x[i]-v):0.f,b=abs(v);
 threadgroup float2 sums[8];
 float2 q=float2(simd_sum(a),simd_sum(b));
 if(tid%32==0)sums[tid/32]=q;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(tid==0){float2 r=0;for(uint j=0;j<8;j++)r+=sums[j];out[gid]=r;}
}

kernel void ffn_down_cache32(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 device half* delta [[buffer(4)]], constant Conv& s [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][2];
    for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=128){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
        }
        for(uint i=tid;i<N*K/8;i+=128){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            float d0=c[i][j].thread_elements()[0]+float(b[n]);
            float d1=c[i][j].thread_elements()[1]+float(b[n+1]);
            y[r*s.co+n]+=d0;
            y[r*s.co+n+1]+=d1;
            delta[r*s.co+n]=half(d0);
            delta[r*s.co+n+1]=half(d1);
        }
    }
}

kernel void ffn_down_cache64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 device half* delta [[buffer(4)]], constant Conv& s [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=128){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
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
            float d0=c[i][j].thread_elements()[0]+float(b[n]);
            float d1=c[i][j].thread_elements()[1]+float(b[n+1]);
            y[r*s.co+n]+=d0;
            y[r*s.co+n+1]+=d1;
            delta[r*s.co+n]=half(d0);
            delta[r*s.co+n+1]=half(d1);
        }
    }
}

// One group per contiguous 4 or 8 spatial tokens. Choose the closest
// disjoint adjacent pair in the normalized FP16 feature space.
kernel void ffn_merge_local(device const half* x [[buffer(0)]],device half* z [[buffer(1)]],
    device uint* chosen [[buffer(2)]],constant uint2& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],uint gid [[threadgroup_position_in_grid]]) {
    uint c=p.x,g=p.y,base=gid*g*c;
    threadgroup float partial[4][4];
    threadgroup uint pair;
    float sums[4]={0,0,0,0};
    for(uint k=tid;k<c;k+=128){
        for(uint j=0;j<g/2;j++){
            float d=float(x[base+2*j*c+k])-float(x[base+(2*j+1)*c+k]);
            sums[j]+=d*d;
        }
    }
    for(uint j=0;j<g/2;j++){
        float v=simd_sum(sums[j]);
        if(tid%32==0)partial[j][tid/32]=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){
        float best=INFINITY;uint pick=0;
        for(uint j=0;j<g/2;j++){
            float d=partial[j][0]+partial[j][1]+partial[j][2]+partial[j][3];
            if(d<best){best=d;pick=2*j;}
        }
        pair=pick;chosen[gid]=pick;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<(g-1)*c;i+=128){
        uint r=i/c,k=i%c;
        uint orig=r+(r>pair);
        float v=float(x[base+orig*c+k]);
        if(r==pair)v=0.5f*(v+float(x[base+(orig+1)*c+k]));
        z[gid*(g-1)*c+i]=half(v);
    }
}
kernel void ffn_unmerge_add(device const float* d [[buffer(0)]],device const uint* chosen [[buffer(1)]],
    device float* y [[buffer(2)]],constant uint* p [[buffer(3)]],uint i [[thread_position_in_grid]]){
    uint c=p[0],g=p[1];
    if(i>=p[2])return;
    uint r=i/c,k=i%c,group=r/g,local=r%g;
    uint pick=chosen[group];
    uint src=group*(g-1)+local-(local>pick);
    y[i]+=d[src*c+k];
}

kernel void ffn_down_merge32(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 device const uint* chosen [[buffer(4)]], constant Conv& s [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    // k=1 is ordinary row-major grid; k=2/4 groups adjacent M tiles.
    // stride holds the number of valid M tiles in the current chunk.
    if(s.k>1){
        g=uint2(g.x/s.k,g.y*s.k+g.x%s.k);
        if(g.y>=s.stride)return;
    }
    constexpr uint M=64,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][2];
    for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        // Aligned tiles only: each lane loads 16 contiguous bytes.
        for(uint i=tid;i<M*K/8;i+=128){
            uint r=r0+i/(K/8), z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(a+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(x+r*s.ci+z);
        }
        for(uint i=tid;i<N*K/8;i+=128){
            uint n=n0+i/(K/8),z=start+(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                bb[j].thread_elements()[0]=bt[(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<4;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            uint dest,second=0xffffffffu;
            if(s.up==64){
                dest=chosen[2*r];second=chosen[2*r+1];
            }else{
                uint group=r/(s.up-1),local=r%(s.up-1),pick=chosen[group];
                dest=group*s.up+local+(local>pick);
                if(local==pick)second=dest+1;
            }
            float d0=c[i][j].thread_elements()[0]+float(b[n]);
            float d1=c[i][j].thread_elements()[1]+float(b[n+1]);
            y[dest*s.co+n]+=d0;
            y[dest*s.co+n+1]+=d1;
            if(second!=0xffffffffu){
                y[second*s.co+n]+=d0;
                y[second*s.co+n+1]+=d1;
            }
        }
    }
}

// Rank 32 disjoint neighbouring pairs per 64-row window by relative L2.
// SIMD groups cooperate over channels, then a deterministic rank selects
// a fixed budget. Each compact row carries one or two unique destinations.
kernel void ffn_merge_ranked(device const half* x [[buffer(0)]],
 device half* z [[buffer(1)]],device uint2* dest [[buffer(2)]],
 constant uint2& p [[buffer(3)]],uint tid [[thread_index_in_threadgroup]],
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
 uint gid [[threadgroup_position_in_grid]]){
 uint c=p.x,drop=p.y,n=64-drop,base=gid*64;
 threadgroup float score[32];
 threadgroup uint selected[32];
 threadgroup uint2 map[64];
 for(uint j=sg;j<32;j+=4){
   float d=0.f,m=0.f;
   for(uint k=lane;k<c;k+=32){
     float a=float(x[(base+2*j)*c+k]),b=float(x[(base+2*j+1)*c+k]);
     float e=a-b;d+=e*e;m+=a*a+b*b;
   }
   float dd=simd_sum(d),mm=simd_sum(m);
   if(lane==0){float v=dd/max(mm,1e-12f);score[j]=isfinite(v)?v:INFINITY;}
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(tid<32){
   uint rank=0;float v=score[tid];
   for(uint j=0;j<32;j++)rank+=uint(score[j]<v||(score[j]==v&&j<tid));
   selected[tid]=uint(rank<drop);
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(tid==0){
   uint r=0;
   for(uint j=0;j<32;j++){
     uint a=base+2*j;
     if(selected[j])map[r++]=uint2(a,a+1);
     else{map[r++]=uint2(a,0xffffffffu);map[r++]=uint2(a+1,0xffffffffu);}
   }
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(tid<n)dest[gid*n+tid]=map[tid];
 for(uint i=tid;i<n*c;i+=128){
   uint r=i/c,k=i%c;uint2 m=map[r];
   float v=float(x[m.x*c+k]);
   if(m.y!=0xffffffffu)v=0.5f*(v+float(x[m.y*c+k]));
   z[gid*n*c+i]=half(v);
 }
}
