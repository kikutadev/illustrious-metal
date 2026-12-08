kernel void conv_tile(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint M=32,N=32,K=32;
    threadgroup half a[M*K], bt[N*K];
    threadgroup float out[M*N];
    simdgroup_matrix<float,8,8> c[2][2];
    for(uint i=0;i<2;i++) for(uint j=0;j<2;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint r0=s.base+g.y*M, n0=g.x*N, rm=(sg/2)*16, cn=(sg%2)*16;
    uint depth=s.k*s.k*s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K;i+=128){
            uint r=r0+i/K, z=start+i%K;
            half v=0;
            if(r<s.oh*s.ow && z<depth){
                uint p=z/s.ci, ch=z%s.ci;
                int yy=int(r/s.ow*s.stride+p/s.k)-int(s.pad);
                int xx=int(r%s.ow*s.stride+p%s.k)-int(s.pad);
                if(yy>=0 && xx>=0 && yy<int(s.h*s.up) && xx<int(s.w*s.up))
                    v=half(x[(uint(yy)/s.up*s.w+uint(xx)/s.up)*s.ci+ch]);
            }
            a[i]=v;
        }
        for(uint i=tid;i<N*K;i+=128){
            uint n=n0+i/K,z=start+i%K;
            bt[i]=(n<s.co && z<depth)?w[n*depth+z]:half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[2],bb[2];
            for(uint i=0;i<2;i++) simdgroup_load(aa[i],a+(rm+i*8)*K+p,K);
            for(uint j=0;j<2;j++) simdgroup_load(bb[j],bt+(cn+j*8)*K+p,K,ulong2(0),true);
            for(uint i=0;i<2;i++) for(uint j=0;j<2;j++) simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=0;i<2;i++) for(uint j=0;j<2;j++) simdgroup_store(c[i][j],out+(rm+i*8)*N+cn+j*8,N);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<M*N;i+=128){
        uint r=r0+i/N,n=n0+i%N;
        if(r<s.oh*s.ow&&n<s.co) y[r*s.co+n]=out[i]+float(b[n]);
    }
}
kernel void conv_tile64(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint M=64,N=64,K=32;
    threadgroup half a[M*K], bt[N*K];
    threadgroup float out[M*N];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint r0=s.base+g.y*M, n0=g.x*N, rm=(sg/2)*32, cn=(sg%2)*32;
    uint depth=s.k*s.k*s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth){
                uint p=z/s.ci,ch=z%s.ci;
                int yy=int(r/s.ow*s.stride+p/s.k)-int(s.pad);
                int xx=int(r%s.ow*s.stride+p%s.k)-int(s.pad);
                if(yy>=0&&xx>=0&&yy<int(s.h*s.up)&&xx<int(s.w*s.up))
                    v=half4(*reinterpret_cast<device const float4*>(x+(uint(yy)/s.up*s.w+uint(xx)/s.up)*s.ci+ch));
            }
            *reinterpret_cast<threadgroup half4*>(a+4*i)=v;
        }
        for(uint i=tid;i<N*K/4;i+=128){
            uint n=n0+i/(K/4),z=start+(i%(K/4))*4;
            half4 v=0;
            if(n<s.co&&z<depth)v=*reinterpret_cast<device const half4*>(w+n*depth+z);
            *reinterpret_cast<threadgroup half4*>(bt+4*i)=v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint p=0;p<K;p+=8){
            simdgroup_matrix<half,8,8> aa[4],bb[4];
            for(uint i=0;i<4;i++) simdgroup_load(aa[i],a+(rm+i*8)*K+p,K);
            for(uint j=0;j<4;j++) simdgroup_load(bb[j],bt+(cn+j*8)*K+p,K,ulong2(0),true);
            for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) simdgroup_multiply_accumulate(c[i][j],aa[i],bb[j],c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) simdgroup_store(c[i][j],out+(rm+i*8)*N+cn+j*8,N);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<M*N;i+=128){
        uint r=r0+i/N,n=n0+i%N;
        if(r<s.oh*s.ow&&n<s.co) y[r*s.co+n]=out[i]+float(b[n]);
    }
}
kernel void conv_direct(device const float* x [[buffer(0)]],device const half* w [[buffer(1)]],device const half* b [[buffer(2)]],device float* y [[buffer(3)]],constant Conv& s [[buffer(4)]],uint i [[thread_position_in_grid]]){
    uint r=s.base+i/s.co,n=i%s.co;
    if(r>=s.oh*s.ow)return;
    float acc=float(b[n]);
    for(uint ky=0;ky<s.k;ky++)for(uint kx=0;kx<s.k;kx++){
        int yy=int(r/s.ow*s.stride+ky)-int(s.pad),xx=int(r%s.ow*s.stride+kx)-int(s.pad);
        if(yy<0||xx<0||yy>=int(s.h*s.up)||xx>=int(s.w*s.up))continue;
        uint off=(uint(yy)/s.up*s.w+uint(xx)/s.up)*s.ci;
        uint wt=(n*s.k*s.k+ky*s.k+kx)*s.ci;
        for(uint c=0;c<s.ci;c++)acc=fma(x[off+c],float(w[wt+c]),acc);
    }
    y[r*s.co+n]=acc;
}

kernel void conv_fragment64(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    x+=g.z*s.h*s.w*s.ci; y+=g.z*s.oh*s.ow*s.co;
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.k*s.k*s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth){
                uint p=z/s.ci,ch=z%s.ci;
                int yy=int(r/s.ow*s.stride+p/s.k)-int(s.pad);
                int xx=int(r%s.ow*s.stride+p%s.k)-int(s.pad);
                if(yy>=0&&xx>=0&&yy<int(s.h*s.up)&&xx<int(s.w*s.up))
                    v=half4(*reinterpret_cast<device const float4*>(x+(uint(yy)/s.up*s.w+uint(xx)/s.up)*s.ci+ch));
            }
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
            if(r<s.oh*s.ow&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            if(r<s.oh*s.ow&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

kernel void conv_fragment_wide(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=64,LD=72;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.k*s.k*s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth){
                uint p=z/s.ci,ch=z%s.ci;
                int yy=int(r/s.ow*s.stride+p/s.k)-int(s.pad);
                int xx=int(r%s.ow*s.stride+p%s.k)-int(s.pad);
                if(yy>=0&&xx>=0&&yy<int(s.h*s.up)&&xx<int(s.w*s.up))
                    v=half4(*reinterpret_cast<device const float4*>(x+(uint(yy)/s.up*s.w+uint(xx)/s.up)*s.ci+ch));
            }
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
            if(r<s.oh*s.ow&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            if(r<s.oh*s.ow&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}
kernel void pack_conv(device const float* x [[buffer(0)]],device half* a [[buffer(1)]],constant PackedConv& s [[buffer(2)]],uint i [[thread_position_in_grid]]){
    uint depth=s.k*s.k*s.ci,z=(i*4)%depth,r=(i*4)/depth;
    if(r>=s.rows)return;
    uint pos=s.base+r,p=z/s.ci,ch=z%s.ci;
    int yy=int(pos/s.ow*s.stride+p/s.k)-int(s.pad);
    int xx=int(pos%s.ow*s.stride+p%s.k)-int(s.pad);
    half4 v=0;
    if(yy>=0&&xx>=0&&yy<int(s.h*s.up)&&xx<int(s.w*s.up))
        v=half4(*reinterpret_cast<device const float4*>(x+(uint(yy)/s.up*s.w+uint(xx)/s.up)*s.ci+ch));
    *reinterpret_cast<device half4*>(a+i*4)=v;
}
kernel void packed_fragment64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant PackedConv& s [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.ci*s.k*s.k;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r-s.base<s.rows && z<depth)
                v=*reinterpret_cast<device const half4*>(x+(r-s.base)*depth+z);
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
            if(r-s.base<s.rows&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            if(r-s.base<s.rows&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}
kernel void conv_half_fragment64(device const half* x [[buffer(0)]], device const half* w [[buffer(1)]],
 device const half* b [[buffer(2)]], device float* y [[buffer(3)]],
 constant Conv& s [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
 uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    x+=g.z*s.h*s.w*s.ci; y+=g.z*s.oh*s.ow*s.co;
    constexpr uint M=64,N=64,K=32,LD=40;
    threadgroup half a[M*LD], bt[N*LD];
    simdgroup_matrix<float,8,8> c[4][4];
    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint fm=(lane/4&4)+(lane/2%4), fn=(lane/4&2)*2+(lane%2)*2;
    uint r0=s.base+g.y*M,n0=g.x*N,rm=(sg/2)*8+fm,cn=(sg%2)*8+fn;
    uint depth=s.k*s.k*s.ci;
    for(uint start=0;start<depth;start+=K){
        for(uint i=tid;i<M*K/4;i+=128){
            uint r=r0+i/(K/4), z=start+(i%(K/4))*4;
            half4 v=0;
            if(r<s.oh*s.ow && z<depth){
                uint p=z/s.ci,ch=z%s.ci;
                int yy=int(r/s.ow*s.stride+p/s.k)-int(s.pad);
                int xx=int(r%s.ow*s.stride+p%s.k)-int(s.pad);
                if(yy>=0&&xx>=0&&yy<int(s.h*s.up)&&xx<int(s.w*s.up))
                    v=*reinterpret_cast<device const half4*>(x+(uint(yy)/s.up*s.w+uint(xx)/s.up)*s.ci+ch);
            }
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
            if(r<s.oh*s.ow&&n<s.co)y[r*s.co+n]=c[i][j].thread_elements()[0]+float(b[n]);
            if(r<s.oh*s.ow&&n+1<s.co)y[r*s.co+n+1]=c[i][j].thread_elements()[1]+float(b[n+1]);
        }
    }
}

// Checkpoint OIHW -> contiguous OHWI for the implicit convolution kernels.
kernel void pack_oi_hw(device const half* source [[buffer(0)]],device half* packed [[buffer(1)]],constant uint* s [[buffer(2)]],uint i [[thread_position_in_grid]]){
 uint ci=s[0],co=s[1],kk=s[2];if(i>=ci*co*kk)return;
 uint c=i%ci,pos=(i/ci)%kk,o=i/(ci*kk);
 packed[i]=source[(o*ci+c)*kk+pos];
}
