kernel void split_qkv(device const float* x [[buffer(0)]],device float* q [[buffer(1)]],device float* k [[buffer(2)]],device float* v [[buffer(3)]],constant uint2& s [[buffer(4)]],uint i [[thread_position_in_grid]]){
    if(i>=s.x*s.y)return;uint r=i/s.y,c=i%s.y,base=r*s.y*3+c;q[i]=x[base];k[i]=x[base+s.y];v[i]=x[base+2*s.y];
}

kernel void qkv_direct(device const float* x [[buffer(0)]], device const half* qw [[buffer(1)]],
 device const half* kw [[buffer(2)]], device const half* vw [[buffer(3)]],
 device float* q [[buffer(4)]], device float* k [[buffer(5)]], device float* v [[buffer(6)]],
 constant Conv& s [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const half* w=g.z==0?qw:(g.z==1?kw:vw);
    device float* y=g.z==0?q:(g.z==1?k:v);
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth)
                v=half4(*reinterpret_cast<device const float4*>(x+r*s.ci+z));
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
            if(r<s.oh*s.ow&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0];
            if(r<s.oh*s.ow&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1];
        }
    }
}

kernel void qkv_direct_half(device const float* x [[buffer(0)]], device const half* qw [[buffer(1)]],
 device const half* kw [[buffer(2)]], device const half* vw [[buffer(3)]],
 device half* q [[buffer(4)]], device half* k [[buffer(5)]], device half* v [[buffer(6)]],
 constant Conv& s [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const half* w=g.z==0?qw:(g.z==1?kw:vw);
    device half* y=g.z==0?q:(g.z==1?k:v);
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth)
                v=half4(*reinterpret_cast<device const float4*>(x+r*s.ci+z));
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
            if(r<s.oh*s.ow&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0];
            if(r<s.oh*s.ow&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1];
        }
    }
}

kernel void qkv_aligned32(device const half* x [[buffer(0)]], device const half* qw [[buffer(1)]],
 device const half* kw [[buffer(2)]],device const half* vw [[buffer(3)]],device half* q [[buffer(4)]],device half* k [[buffer(5)]],device half* v [[buffer(6)]],
 constant Conv& s [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const half* w=g.z==0?qw:(g.z==1?kw:vw);device half* y=g.z==0?q:(g.z==1?k:v);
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
            y[r*s.co+n]=c[i][j].thread_elements()[0];
            y[r*s.co+n+1]=c[i][j].thread_elements()[1];
        }
    }
}

kernel void qkv_aligned64(device const half* x [[buffer(0)]], device const half* qw [[buffer(1)]],
 device const half* kw [[buffer(2)]],device const half* vw [[buffer(3)]],device half* q [[buffer(4)]],device half* k [[buffer(5)]],device half* v [[buffer(6)]],
 constant Conv& s [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const half* w=g.z==0?qw:(g.z==1?kw:vw);device half* y=g.z==0?q:(g.z==1?k:v);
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
            y[r*s.co+n]=c[i][j].thread_elements()[0];
            y[r*s.co+n+1]=c[i][j].thread_elements()[1];
        }
    }
}

// Aligned QKV projections with head-major K/V output.
kernel void qkv_head64(device const half* x [[buffer(0)]], device const half* qw [[buffer(1)]],
 device const half* kw [[buffer(2)]],device const half* vw [[buffer(3)]],device half* q [[buffer(4)]],device half* k [[buffer(5)]],device half* v [[buffer(6)]],
 constant Conv& s [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    device const half* w=g.z==0?qw:(g.z==1?kw:vw);device half* y=g.z==0?q:(g.z==1?k:v);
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
            if(g.z==0){
                y[r*s.co+n]=c[i][j].thread_elements()[0];
                y[r*s.co+n+1]=c[i][j].thread_elements()[1];
            }else{
                // s.up is branch count. K is head/channel/token, V head/token/channel.
                uint tokens=s.h*s.w/s.up,br=r/tokens,rr=r%tokens;
                uint off=(br*(s.co/64)+n/64)*tokens*64;
                uint d=n%64;
                if(g.z==1){
                    y[off+d*tokens+rr]=c[i][j].thread_elements()[0];
                    y[off+(d+1)*tokens+rr]=c[i][j].thread_elements()[1];
                }else{
                    y[off+rr*64+d]=c[i][j].thread_elements()[0];
                    y[off+rr*64+d+1]=c[i][j].thread_elements()[1];
                }
            }
        }
    }
}



kernel void qkv_head_triple32(device const half* x [[buffer(0)]], device const half* qw [[buffer(1)]],
 device const half* kw [[buffer(2)]],device const half* vw [[buffer(3)]],device half* q [[buffer(4)]],device half* k [[buffer(5)]],device half* v [[buffer(6)]],
 constant Conv& s [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=32,N=32,K=32,LD=40;
    threadgroup half a[M*LD], bt[3*N*LD];
    simdgroup_matrix<float,8,8> c[3][2][2];
    for(uint z=0;z<3;z++) for(uint i=0;i<2;i++) for(uint j=0;j<2;j++) c[z][i][j]=simdgroup_matrix<float,8,8>(0);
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
        for(uint i=tid;i<3*N*K/8;i+=128){
            uint proj=i/(N*K/8),n=n0+(i/(K/8))%N,z=start+(i%(K/8))*8;
            device const half* w=proj==0?qw:(proj==1?kw:vw);
            *reinterpret_cast<threadgroup uint4*>(bt+(i/(K/8))*LD+(i%(K/8))*8)=
                *reinterpret_cast<device const uint4*>(w+n*depth+z);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[2],bb[2];
            #pragma clang loop unroll(full)
            for(uint i=0;i<2;i++){
                aa[i].thread_elements()[0]=a[(rm+i*16)*LD+p+fn];
                aa[i].thread_elements()[1]=a[(rm+i*16)*LD+p+fn+1];
            }
            #pragma clang loop unroll(full)
            for(uint z=0;z<3;z++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<2;j++){
                bb[j].thread_elements()[0]=bt[z*N*LD+(cn+j*16)*LD+p+fm];
                bb[j].thread_elements()[1]=bt[z*N*LD+(cn+j*16+1)*LD+p+fm];
            }
            #pragma clang loop unroll(full)
            for(uint i=0;i<2;i++){
                #pragma clang loop unroll(full)
                for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(c[z][i][j],aa[i],bb[j],c[z][i][j]);
            }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(uint z=0;z<3;z++){
    device half* y=z==0?q:(z==1?k:v);
    #pragma clang loop unroll(full)
    for(uint i=0;i<2;i++){
        #pragma clang loop unroll(full)
        for(uint j=0;j<2;j++){
            uint r=r0+rm+i*16,n=n0+cn+j*16;
            if(z==0){
                y[r*s.co+n]=c[z][i][j].thread_elements()[0];
                y[r*s.co+n+1]=c[z][i][j].thread_elements()[1];
            }else{
                // s.up is branch count. K is head/channel/token, V head/token/channel.
                uint tokens=s.h*s.w/s.up,br=r/tokens,rr=r%tokens;
                uint off=(br*(s.co/64)+n/64)*tokens*64;
                uint d=n%64;
                if(z==1){
                    y[off+d*tokens+rr]=c[z][i][j].thread_elements()[0];
                    y[off+(d+1)*tokens+rr]=c[z][i][j].thread_elements()[1];
                }else{
                    y[off+rr*64+d]=c[z][i][j].thread_elements()[0];
                    y[off+rr*64+d+1]=c[z][i][j].thread_elements()[1];
                }
            }
        }
    }
    }
}
