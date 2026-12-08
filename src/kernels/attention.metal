kernel void scores(device const float* q [[buffer(0)]],device const float* k [[buffer(1)]],device float* s [[buffer(2)]],constant Att& a [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    constexpr uint T=32;
    threadgroup half aa[T*T],bb[T*T];threadgroup float tmp[T*T];
    simdgroup_matrix<float,8,8> c[2][2];
    for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint rm=sg/2*16,cn=sg%2*16;
    for(uint p=0;p<a.d;p+=T){
        for(uint i=tid;i<T*T;i+=128){
            uint r=g.y*T+i/T,z=p+i%T,n=g.x*T+i/T;
            aa[i]=r<a.rows&&z<a.d?half(q[(a.base+r)*a.d+z]):half(0);
            bb[i]=n<a.n&&z<a.d?half(k[n*a.d+z]):half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint z=0;z<T;z+=8){
            simdgroup_matrix<half,8,8> x[2],y[2];
            for(uint i=0;i<2;i++)simdgroup_load(x[i],aa+(rm+i*8)*T+z,T);
            for(uint j=0;j<2;j++)simdgroup_load(y[j],bb+(cn+j*8)*T+z,T,ulong2(0),true);
            for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(c[i][j],x[i],y[j],c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)simdgroup_store(c[i][j],tmp+(rm+i*8)*T+cn+j*8,T);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<T*T;i+=128){uint r=g.y*T+i/T,n=g.x*T+i%T;if(r<a.rows&&n<a.n)s[r*a.n+n]=tmp[i]*rsqrt(float(a.d));}
}
kernel void softmax_rows(device float* s [[buffer(0)]],constant Att& a [[buffer(1)]],uint r [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    threadgroup float t[8],mx,den;float m=-INFINITY;
    for(uint i=tid;i<a.n;i+=256)m=max(m,s[r*a.n+i]);
    m=simd_max(m);if(lane==0)t[sg]=m;threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){mx=t[0];for(uint i=1;i<8;i++)mx=max(mx,t[i]);}
    threadgroup_barrier(mem_flags::mem_threadgroup);float z=0;
    for(uint i=tid;i<a.n;i+=256){float v=exp(s[r*a.n+i]-mx);s[r*a.n+i]=v;z+=v;}
    z=simd_sum(z);if(lane==0)t[sg]=z;threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){den=0;for(uint i=0;i<8;i++)den+=t[i];}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<a.n;i+=256)s[r*a.n+i]/=den;
}
kernel void weighted(device const float* s [[buffer(0)]],device const float* v [[buffer(1)]],device float* y [[buffer(2)]],constant Att& a [[buffer(3)]],uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    constexpr uint T=32;
    threadgroup half aa[T*T],bb[T*T];threadgroup float tmp[T*T];
    simdgroup_matrix<float,8,8> c[2][2];
    for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint rm=sg/2*16,cn=sg%2*16;
    for(uint p=0;p<a.n;p+=T){
        for(uint i=tid;i<T*T;i+=128){
            uint r=g.y*T+i/T,z=p+i%T,n=g.x*T+i%T,k=p+i/T;
            aa[i]=r<a.rows&&z<a.n?half(s[r*a.n+z]):half(0);
            bb[i]=k<a.n&&n<a.d?half(v[k*a.d+n]):half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint z=0;z<T;z+=8){
            simdgroup_matrix<half,8,8> x[2],b[2];
            for(uint i=0;i<2;i++)simdgroup_load(x[i],aa+(rm+i*8)*T+z,T);
            for(uint j=0;j<2;j++)simdgroup_load(b[j],bb+z*T+cn+j*8,T);
            for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(c[i][j],x[i],b[j],c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)simdgroup_store(c[i][j],tmp+(rm+i*8)*T+cn+j*8,T);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<T*T;i+=128){uint r=g.y*T+i/T,n=g.x*T+i%T;if(r<a.rows&&n<a.d)y[(a.base+r)*a.d+n]=tmp[i];}
}
kernel void multi_scores(device const float* q [[buffer(0)]],device const float* k [[buffer(1)]],device float* s [[buffer(2)]],constant MultiAtt& a [[buffer(3)]],uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    constexpr uint T=32;
    threadgroup half aa[T*T],bb[T*T];threadgroup float tmp[T*T];
    simdgroup_matrix<float,8,8> c[2][2];
    for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint rm=sg/2*16,cn=sg%2*16;
    for(uint p=0;p<a.d;p+=T){
        for(uint i=tid;i<T*T;i+=128){
            uint r=g.y*T+i/T,z=p+i%T,n=g.x*T+i/T;
            aa[i]=r<a.rows&&z<a.d?half(q[(a.base+r)*a.channels+g.z*a.d+z]):half(0);
            bb[i]=n<a.keys&&z<a.d?half(k[n*a.channels+g.z*a.d+z]):half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint z=0;z<T;z+=8){
            simdgroup_matrix<half,8,8> x[2],y[2];
            for(uint i=0;i<2;i++)simdgroup_load(x[i],aa+(rm+i*8)*T+z,T);
            for(uint j=0;j<2;j++)simdgroup_load(y[j],bb+(cn+j*8)*T+z,T,ulong2(0),true);
            for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(c[i][j],x[i],y[j],c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)simdgroup_store(c[i][j],tmp+(rm+i*8)*T+cn+j*8,T);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<T*T;i+=128){uint r=g.y*T+i/T,n=g.x*T+i%T;if(r<a.rows&&n<a.keys)s[(g.z*a.rows+r)*a.keys+n]=tmp[i]*rsqrt(float(a.d));}
}
kernel void multi_softmax(device float* s [[buffer(0)]],constant MultiAtt& a [[buffer(1)]],uint2 gr [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    uint r=gr.y*a.rows+gr.x;threadgroup float t[8],mx,den;float m=-INFINITY;
    for(uint i=tid;i<a.keys;i+=256)m=max(m,s[r*a.keys+i]);
    m=simd_max(m);if(lane==0)t[sg]=m;threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){mx=t[0];for(uint i=1;i<8;i++)mx=max(mx,t[i]);}
    threadgroup_barrier(mem_flags::mem_threadgroup);float z=0;
    for(uint i=tid;i<a.keys;i+=256){float v=exp(s[r*a.keys+i]-mx);s[r*a.keys+i]=v;z+=v;}
    z=simd_sum(z);if(lane==0)t[sg]=z;threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tid==0){den=0;for(uint i=0;i<8;i++)den+=t[i];}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<a.keys;i+=256)s[r*a.keys+i]/=den;
}
kernel void multi_weighted(device const float* s [[buffer(0)]],device const float* v [[buffer(1)]],device float* y [[buffer(2)]],constant MultiAtt& a [[buffer(3)]],uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]]){
    constexpr uint T=32;
    threadgroup half aa[T*T],bb[T*T];threadgroup float tmp[T*T];
    simdgroup_matrix<float,8,8> c[2][2];
    for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)c[i][j]=simdgroup_matrix<float,8,8>(0);
    uint rm=sg/2*16,cn=sg%2*16;
    for(uint p=0;p<a.keys;p+=T){
        for(uint i=tid;i<T*T;i+=128){
            uint r=g.y*T+i/T,z=p+i%T,n=g.x*T+i%T,k=p+i/T;
            aa[i]=r<a.rows&&z<a.keys?half(s[(g.z*a.rows+r)*a.keys+z]):half(0);
            bb[i]=k<a.keys&&n<a.d?half(v[k*a.channels+g.z*a.d+n]):half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint z=0;z<T;z+=8){
            simdgroup_matrix<half,8,8> x[2],b[2];
            for(uint i=0;i<2;i++)simdgroup_load(x[i],aa+(rm+i*8)*T+z,T);
            for(uint j=0;j<2;j++)simdgroup_load(b[j],bb+z*T+cn+j*8,T);
            for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)simdgroup_multiply_accumulate(c[i][j],x[i],b[j],c[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=0;i<2;i++)for(uint j=0;j<2;j++)simdgroup_store(c[i][j],tmp+(rm+i*8)*T+cn+j*8,T);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<T*T;i+=128){uint r=g.y*T+i/T,n=g.x*T+i%T;if(r<a.rows&&n<a.d)y[(a.base+r)*a.channels+g.z*a.d+n]=tmp[i];}
}
kernel void flash64(device const float* q [[buffer(0)]],device const float* k [[buffer(1)]],
 device const float* v [[buffer(2)]],device float* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    constexpr uint D=64,K=32;
    threadgroup half kt[K*D],vt[K*D];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];
    for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=qr<s.queries?half(q[a]):half(0);
        qf[d].thread_elements()[1]=qr<s.queries?half(q[a+1]):half(0);
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        for(uint i=tid;i<K*D/4;i+=128){
            uint r=base+i/(D/4),d=(i%(D/4))*4;
            half4 a=0,b=0;
            if(r<s.keys){
                uint off=r*s.channels+head+d;
                a=half4(*reinterpret_cast<device const float4*>(k+off));
                b=half4(*reinterpret_cast<device const float4*>(v+off));
            }
            *reinterpret_cast<threadgroup half4*>(kt+i*4)=a;
            *reinterpret_cast<threadgroup half4*>(vt+i*4)=b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[4];
        for(uint j=0;j<4;j++)score[j]=simdgroup_matrix<float,8,8>(0);
        for(uint d=0;d<8;d++){
            for(uint j=0;j<4;j++){
                simdgroup_matrix<half,8,8> kk;
                simdgroup_load(kk,kt+j*8*D+d*8,D,ulong2(0),true);
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;
        for(uint j=0;j<4;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=key<s.keys&&(!s.causal||key<=qr)?score[j].thread_elements()[i]*0.125f:-INFINITY;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=exp(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;
        for(uint j=0;j<4;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=exp(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }
            for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;simdgroup_load(vv,vt+j*8*D+d*8,D);
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(qr<s.queries)for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

kernel void flash_fragment64(device const float* q [[buffer(0)]],device const float* k [[buffer(1)]],
 device const float* v [[buffer(2)]],device float* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=g.z*s.keys*s.channels; v+=g.z*s.keys*s.channels; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=32,LD=72;
    threadgroup half kt[K*LD],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=qr<s.queries?half(q[a]):half(0);
        qf[d].thread_elements()[1]=qr<s.queries?half(q[a+1]):half(0);
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        for(uint i=tid;i<K*D/4;i+=128){
            uint r=base+i/(D/4),d=(i%(D/4))*4;
            half4 a=0,b=0;
            if(r<s.keys){
                uint off=r*s.channels+head+d;
                a=half4(*reinterpret_cast<device const float4*>(k+off));
                b=half4(*reinterpret_cast<device const float4*>(v+off));
            }
            *reinterpret_cast<threadgroup half4*>(kt+(i/(D/4))*LD+(i%(D/4))*4)=a;
            *reinterpret_cast<threadgroup half4*>(vt+(i/(D/4))*LD+(i%(D/4))*4)=b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[4];
        for(uint j=0;j<4;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
                simdgroup_matrix<half,8,8> kk;
                kk.thread_elements()[0]=kt[(j*8+col)*LD+d*8+row];
                kk.thread_elements()[1]=kt[(j*8+col+1)*LD+d*8+row];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=key<s.keys&&(!s.causal||key<=qr)?score[j].thread_elements()[i]*0.125f:-INFINITY;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=exp(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=exp(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(qr<s.queries)for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

kernel void flash_half64(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device float* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=g.z*s.keys*s.channels; v+=g.z*s.keys*s.channels; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=32,LD=72;
    threadgroup half kt[K*LD],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=qr<s.queries?half(q[a]):half(0);
        qf[d].thread_elements()[1]=qr<s.queries?half(q[a+1]):half(0);
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        for(uint i=tid;i<K*D/4;i+=128){
            uint r=base+i/(D/4),d=(i%(D/4))*4;
            half4 a=0,b=0;
            if(r<s.keys){
                uint off=r*s.channels+head+d;
                a=*reinterpret_cast<device const half4*>(k+off);
                b=*reinterpret_cast<device const half4*>(v+off);
            }
            *reinterpret_cast<threadgroup half4*>(kt+(i/(D/4))*LD+(i%(D/4))*4)=a;
            *reinterpret_cast<threadgroup half4*>(vt+(i/(D/4))*LD+(i%(D/4))*4)=b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[4];
        for(uint j=0;j<4;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
                simdgroup_matrix<half,8,8> kk;
                kk.thread_elements()[0]=kt[(j*8+col)*LD+d*8+row];
                kk.thread_elements()[1]=kt[(j*8+col+1)*LD+d*8+row];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=key<s.keys&&(!s.causal||key<=qr)?score[j].thread_elements()[i]*0.125f:-INFINITY;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=exp(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=exp(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(qr<s.queries)for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

kernel void flash_half64_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=g.z*s.keys*s.channels; v+=g.z*s.keys*s.channels; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=32,LD=72;
    threadgroup half kt[K*LD],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=qr<s.queries?half(q[a]):half(0);
        qf[d].thread_elements()[1]=qr<s.queries?half(q[a+1]):half(0);
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        for(uint i=tid;i<K*D/4;i+=128){
            uint r=base+i/(D/4),d=(i%(D/4))*4;
            half4 a=0,b=0;
            if(r<s.keys){
                uint off=r*s.channels+head+d;
                a=*reinterpret_cast<device const half4*>(k+off);
                b=*reinterpret_cast<device const half4*>(v+off);
            }
            *reinterpret_cast<threadgroup half4*>(kt+(i/(D/4))*LD+(i%(D/4))*4)=a;
            *reinterpret_cast<threadgroup half4*>(vt+(i/(D/4))*LD+(i%(D/4))*4)=b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[4];
        for(uint j=0;j<4;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
                simdgroup_matrix<half,8,8> kk;
                kk.thread_elements()[0]=kt[(j*8+col)*LD+d*8+row];
                kk.thread_elements()[1]=kt[(j*8+col+1)*LD+d*8+row];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=key<s.keys&&(!s.causal||key<=qr)?score[j].thread_elements()[i]*0.125f:-INFINITY;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=exp(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=exp(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(qr<s.queries)for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

kernel void flash_half64_exp2(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device float* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=g.z*s.keys*s.channels; v+=g.z*s.keys*s.channels; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=32,LD=72;
    threadgroup half kt[K*LD],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=qr<s.queries?half(q[a]):half(0);
        qf[d].thread_elements()[1]=qr<s.queries?half(q[a+1]):half(0);
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        for(uint i=tid;i<K*D/4;i+=128){
            uint r=base+i/(D/4),d=(i%(D/4))*4;
            half4 a=0,b=0;
            if(r<s.keys){
                uint off=r*s.channels+head+d;
                a=*reinterpret_cast<device const half4*>(k+off);
                b=*reinterpret_cast<device const half4*>(v+off);
            }
            *reinterpret_cast<threadgroup half4*>(kt+(i/(D/4))*LD+(i%(D/4))*4)=a;
            *reinterpret_cast<threadgroup half4*>(vt+(i/(D/4))*LD+(i%(D/4))*4)=b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[4];
        for(uint j=0;j<4;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
                simdgroup_matrix<half,8,8> kk;
                kk.thread_elements()[0]=kt[(j*8+col)*LD+d*8+row];
                kk.thread_elements()[1]=kt[(j*8+col+1)*LD+d*8+row];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=key<s.keys&&(!s.causal||key<=qr)?score[j].thread_elements()[i]*0.18033688011112042f:-INFINITY;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=fast::exp2(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=fast::exp2(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(qr<s.queries)for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

kernel void flash_half64_out_exp2(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=g.z*s.keys*s.channels; v+=g.z*s.keys*s.channels; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=32,LD=72;
    threadgroup half kt[K*LD],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=qr<s.queries?half(q[a]):half(0);
        qf[d].thread_elements()[1]=qr<s.queries?half(q[a+1]):half(0);
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        for(uint i=tid;i<K*D/4;i+=128){
            uint r=base+i/(D/4),d=(i%(D/4))*4;
            half4 a=0,b=0;
            if(r<s.keys){
                uint off=r*s.channels+head+d;
                a=*reinterpret_cast<device const half4*>(k+off);
                b=*reinterpret_cast<device const half4*>(v+off);
            }
            *reinterpret_cast<threadgroup half4*>(kt+(i/(D/4))*LD+(i%(D/4))*4)=a;
            *reinterpret_cast<threadgroup half4*>(vt+(i/(D/4))*LD+(i%(D/4))*4)=b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[4];
        for(uint j=0;j<4;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
                simdgroup_matrix<half,8,8> kk;
                kk.thread_elements()[0]=kt[(j*8+col)*LD+d*8+row];
                kk.thread_elements()[1]=kt[(j*8+col+1)*LD+d*8+row];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=key<s.keys&&(!s.causal||key<=qr)?score[j].thread_elements()[i]*0.18033688011112042f:-INFINITY;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=fast::exp2(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=fast::exp2(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(qr<s.queries)for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

kernel void flash_cross80_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=g.z*s.keys*s.channels; v+=g.z*s.keys*s.channels; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=80,LD=72;
    threadgroup half kt[K*LD],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=qr<s.queries?half(q[a]):half(0);
        qf[d].thread_elements()[1]=qr<s.queries?half(q[a+1]):half(0);
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    {
        constexpr uint base=0;
        for(uint i=tid;i<K*D/4;i+=128){
            uint r=base+i/(D/4),d=(i%(D/4))*4;
            half4 a=0,b=0;
            if(r<s.keys){
                uint off=r*s.channels+head+d;
                a=*reinterpret_cast<device const half4*>(k+off);
                b=*reinterpret_cast<device const half4*>(v+off);
            }
            *reinterpret_cast<threadgroup half4*>(kt+(i/(D/4))*LD+(i%(D/4))*4)=a;
            *reinterpret_cast<threadgroup half4*>(vt+(i/(D/4))*LD+(i%(D/4))*4)=b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[10];
        for(uint j=0;j<10;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<10;j++){
                simdgroup_matrix<half,8,8> kk;
                kk.thread_elements()[0]=kt[(j*8+col)*LD+d*8+row];
                kk.thread_elements()[1]=kt[(j*8+col+1)*LD+d*8+row];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<10;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=key<s.keys&&(!s.causal||key<=qr)?score[j].thread_elements()[i]*0.125f:-INFINITY;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=0.f,sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<10;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=exp(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(qr<s.queries)for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

kernel void flash_self_aligned_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=g.z*s.keys*s.channels; v+=g.z*s.keys*s.channels; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=32,LD=72;
    threadgroup half kt[K*LD],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=q[a];
        qf[d].thread_elements()[1]=q[a+1];
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        // Aligned noncausal self-attention: 16-byte loads, no tail predicates.
        for(uint i=tid;i<K*D/8;i+=128){
            uint r=base+i/(D/8),d=(i%(D/8))*8,off=r*s.channels+head+d;
            *reinterpret_cast<threadgroup uint4*>(kt+(i/(D/8))*LD+d)=*reinterpret_cast<device const uint4*>(k+off);
            *reinterpret_cast<threadgroup uint4*>(vt+(i/(D/8))*LD+d)=*reinterpret_cast<device const uint4*>(v+off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[4];
        for(uint j=0;j<4;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
                simdgroup_matrix<half,8,8> kk;
                kk.thread_elements()[0]=kt[(j*8+col)*LD+d*8+row];
                kk.thread_elements()[1]=kt[(j*8+col+1)*LD+d*8+row];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=score[j].thread_elements()[i]*0.125f;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=exp(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=exp(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

kernel void flash_transpose32_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=g.z*s.keys*s.channels; v+=g.z*s.keys*s.channels; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=32,LD=72,KL=K+8;
    threadgroup half kt[D*KL],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=q[a];
        qf[d].thread_elements()[1]=q[a+1];
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        // Aligned noncausal self-attention: 16-byte loads, no tail predicates.
        for(uint i=tid;i<K*D/8;i+=128){
            uint r=base+i/(D/8),d=(i%(D/8))*8,off=r*s.channels+head+d;
            uint4 packed=*reinterpret_cast<device const uint4*>(k+off);
            half4 ka=as_type<half4>(packed.xy),kb=as_type<half4>(packed.zw);
            uint kr=i/(D/8);
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){kt[(d+j)*KL+kr]=ka[j];kt[(d+4+j)*KL+kr]=kb[j];}
            *reinterpret_cast<threadgroup uint4*>(vt+(i/(D/8))*LD+d)=*reinterpret_cast<device const uint4*>(v+off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[K/8];
        for(uint j=0;j<K/8;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
                simdgroup_matrix<half,8,8> kk;
                kk.thread_elements()[0]=kt[(d*8+row)*KL+j*8+col];
                kk.thread_elements()[1]=kt[(d*8+row)*KL+j*8+col+1];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=score[j].thread_elements()[i]*0.125f;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=exp(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=exp(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

kernel void flash_transpose64_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=g.z*s.keys*s.channels; v+=g.z*s.keys*s.channels; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=64,LD=72,KL=K+8;
    threadgroup half kt[D*KL],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=q[a];
        qf[d].thread_elements()[1]=q[a+1];
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        // Aligned noncausal self-attention: 16-byte loads, no tail predicates.
        for(uint i=tid;i<K*D/8;i+=128){
            uint r=base+i/(D/8),d=(i%(D/8))*8,off=r*s.channels+head+d;
            uint4 packed=*reinterpret_cast<device const uint4*>(k+off);
            half4 ka=as_type<half4>(packed.xy),kb=as_type<half4>(packed.zw);
            uint kr=i/(D/8);
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;j++){kt[(d+j)*KL+kr]=ka[j];kt[(d+4+j)*KL+kr]=kb[j];}
            *reinterpret_cast<threadgroup uint4*>(vt+(i/(D/8))*LD+d)=*reinterpret_cast<device const uint4*>(v+off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[K/8];
        for(uint j=0;j<K/8;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
                simdgroup_matrix<half,8,8> kk;
                kk.thread_elements()[0]=kt[(d*8+row)*KL+j*8+col];
                kk.thread_elements()[1]=kt[(d*8+row)*KL+j*8+col+1];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=score[j].thread_elements()[i]*0.125f;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=exp(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=exp(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

// One global layout conversion per attention, rather than per query tile.
kernel void pack_attn_kv(device const half* k [[buffer(0)]],device const half* v [[buffer(1)]],
 device half* kt [[buffer(2)]],device half* vt [[buffer(3)]],constant uint* s [[buffer(4)]],uint i [[thread_position_in_grid]]){
 uint nk=s[0],c=s[1],n=nk*c;if(i>=n*s[2])return;
 uint batch=i/n,local=i%n,r=local/c,d=local%c,head=d/64,lane=d%64;
 uint off=(batch*(c/64)+head)*nk*64;
 kt[off+lane*nk+r]=k[i];vt[off+r*64+lane]=v[i];
}

kernel void flash_head32_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=(g.z*(s.channels/64)+g.y)*s.keys*64; v+=(g.z*(s.channels/64)+g.y)*s.keys*64; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=32,LD=72,KL=K+8;
    threadgroup half kt[D*KL],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=q[a];
        qf[d].thread_elements()[1]=q[a+1];
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        // Aligned noncausal self-attention: 16-byte loads, no tail predicates.
        for(uint i=tid;i<K*D/8;i+=128){
            uint d=i/(K/8),r=(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(kt+d*KL+r)=*reinterpret_cast<device const uint4*>(k+d*s.keys+base+r);
            uint vr=i/(D/8),vd=(i%(D/8))*8;
            *reinterpret_cast<threadgroup uint4*>(vt+vr*LD+vd)=*reinterpret_cast<device const uint4*>(v+(base+vr)*D+vd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[K/8];
        for(uint j=0;j<K/8;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
                simdgroup_matrix<half,8,8> kk;
                kk.thread_elements()[0]=kt[(d*8+row)*KL+j*8+col];
                kk.thread_elements()[1]=kt[(d*8+row)*KL+j*8+col+1];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=score[j].thread_elements()[i]*0.125f;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=exp(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=exp(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

kernel void flash_head64_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=(g.z*(s.channels/64)+g.y)*s.keys*64; v+=(g.z*(s.channels/64)+g.y)*s.keys*64; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=64,LD=72,KL=K+8;
    threadgroup half kt[D*KL],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=q[a];
        qf[d].thread_elements()[1]=q[a+1];
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        // Aligned noncausal self-attention: 16-byte loads, no tail predicates.
        for(uint i=tid;i<K*D/8;i+=128){
            uint d=i/(K/8),r=(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(kt+d*KL+r)=*reinterpret_cast<device const uint4*>(k+d*s.keys+base+r);
            uint vr=i/(D/8),vd=(i%(D/8))*8;
            *reinterpret_cast<threadgroup uint4*>(vt+vr*LD+vd)=*reinterpret_cast<device const uint4*>(v+(base+vr)*D+vd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[K/8];
        for(uint j=0;j<K/8;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
                simdgroup_matrix<half,8,8> kk;
                kk.thread_elements()[0]=kt[(d*8+row)*KL+j*8+col];
                kk.thread_elements()[1]=kt[(d*8+row)*KL+j*8+col+1];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=score[j].thread_elements()[i]*0.125f;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=exp(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=exp(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}



kernel void flash_head_q32k32_float_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=(g.z*(s.channels/64)+g.y)*s.keys*64; v+=(g.z*(s.channels/64)+g.y)*s.keys*64; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=32,LD=72,KL=K+8;
    threadgroup half kt[D*KL],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<float,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=q[a];
        qf[d].thread_elements()[1]=q[a+1];
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        // Aligned noncausal self-attention: 16-byte loads, no tail predicates.
        for(uint i=tid;i<K*D/8;i+=128){
            uint d=i/(K/8),r=(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(kt+d*KL+r)=*reinterpret_cast<device const uint4*>(k+d*s.keys+base+r);
            uint vr=i/(D/8),vd=(i%(D/8))*8;
            *reinterpret_cast<threadgroup uint4*>(vt+vr*LD+vd)=*reinterpret_cast<device const uint4*>(v+(base+vr)*D+vd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[K/8];
        for(uint j=0;j<K/8;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
                simdgroup_matrix<float,8,8> kk;
                kk.thread_elements()[0]=kt[(d*8+row)*KL+j*8+col];
                kk.thread_elements()[1]=kt[(d*8+row)*KL+j*8+col+1];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=score[j].thread_elements()[i]*0.18033688011112042f;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=fast::exp2(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            simdgroup_matrix<float,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=fast::exp2(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=z;
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<float,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

kernel void flash_head_q32k64_float_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=(g.z*(s.channels/64)+g.y)*s.keys*64; v+=(g.z*(s.channels/64)+g.y)*s.keys*64; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=64,LD=72,KL=K+8;
    threadgroup half kt[D*KL],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<float,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=q[a];
        qf[d].thread_elements()[1]=q[a+1];
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        // Aligned noncausal self-attention: 16-byte loads, no tail predicates.
        for(uint i=tid;i<K*D/8;i+=128){
            uint d=i/(K/8),r=(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(kt+d*KL+r)=*reinterpret_cast<device const uint4*>(k+d*s.keys+base+r);
            uint vr=i/(D/8),vd=(i%(D/8))*8;
            *reinterpret_cast<threadgroup uint4*>(vt+vr*LD+vd)=*reinterpret_cast<device const uint4*>(v+(base+vr)*D+vd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[K/8];
        for(uint j=0;j<K/8;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
                simdgroup_matrix<float,8,8> kk;
                kk.thread_elements()[0]=kt[(d*8+row)*KL+j*8+col];
                kk.thread_elements()[1]=kt[(d*8+row)*KL+j*8+col+1];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=score[j].thread_elements()[i]*0.18033688011112042f;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=fast::exp2(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            simdgroup_matrix<float,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=fast::exp2(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=z;
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<float,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

kernel void flash_head_q64k64_float_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=(g.z*(s.channels/64)+g.y)*s.keys*64; v+=(g.z*(s.channels/64)+g.y)*s.keys*64; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=64,LD=72,KL=K+8;
    threadgroup half kt[D*KL],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*64+sg*8+row,head=g.y*D;
    simdgroup_matrix<float,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=q[a];
        qf[d].thread_elements()[1]=q[a+1];
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        // Aligned noncausal self-attention: 16-byte loads, no tail predicates.
        for(uint i=tid;i<K*D/8;i+=256){
            uint d=i/(K/8),r=(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(kt+d*KL+r)=*reinterpret_cast<device const uint4*>(k+d*s.keys+base+r);
            uint vr=i/(D/8),vd=(i%(D/8))*8;
            *reinterpret_cast<threadgroup uint4*>(vt+vr*LD+vd)=*reinterpret_cast<device const uint4*>(v+(base+vr)*D+vd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[K/8];
        for(uint j=0;j<K/8;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
                simdgroup_matrix<float,8,8> kk;
                kk.thread_elements()[0]=kt[(d*8+row)*KL+j*8+col];
                kk.thread_elements()[1]=kt[(d*8+row)*KL+j*8+col+1];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=score[j].thread_elements()[i]*0.18033688011112042f;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=fast::exp2(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            simdgroup_matrix<float,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=fast::exp2(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=z;
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<float,8,8> vv;vv.thread_elements()[0]=vt[(j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}

// A bounded materialized attention path: 64x64 GEMM tiles, score workspace
// only for the current query chunk. The score/softmax/value stages deliberately
// trade extra bandwidth and storage for less register pressure in each GEMM.
[[kernel,max_total_threads_per_threadgroup(128)]] void dense_score64(
 device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device float* s [[buffer(2)]],constant uint* p [[buffer(3)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 constexpr uint D=64,T=64,LD=72;
 uint nk=p[0],nq=p[1],c=p[2],base=p[3],rows=p[4],heads=c/64;
 uint batch=g.z/heads,head=g.z%heads;
 q+=batch*nq*c;k+=batch*nk*c;s+=g.z*rows*nk;
 threadgroup half aa[T*LD],bb[T*LD];
 uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
 uint rm=sg/2*8+fm,cn=sg%2*8+fn;
 for(uint i=tid;i<T*D/8;i+=128){
    uint r=i/(D/8),z=(i%(D/8))*8;
    *reinterpret_cast<threadgroup uint4*>(aa+r*LD+z)=*reinterpret_cast<device const uint4*>(q+(base+g.y*T+r)*c+head*D+z);
    *reinterpret_cast<threadgroup uint4*>(bb+r*LD+z)=*reinterpret_cast<device const uint4*>(k+(g.x*T+r)*c+head*D+z);
 }
 threadgroup_barrier(mem_flags::mem_threadgroup);
 simdgroup_matrix<float,8,8> acc[4][4];
 #pragma clang loop unroll(full)
 for(uint i=0;i<4;i++)for(uint j=0;j<4;j++)acc[i][j]=simdgroup_matrix<float,8,8>(0);
 #pragma clang loop unroll(full)
 for(uint z=0;z<D;z+=8){
    simdgroup_matrix<half,8,8> a[4],b[4];
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++){
        a[i].thread_elements()[0]=aa[(rm+i*16)*LD+z+fn];a[i].thread_elements()[1]=aa[(rm+i*16)*LD+z+fn+1];
    }
    #pragma clang loop unroll(full)
    for(uint j=0;j<4;j++){
        b[j].thread_elements()[0]=bb[(cn+j*16)*LD+z+fm];b[j].thread_elements()[1]=bb[(cn+j*16+1)*LD+z+fm];
    }
    #pragma clang loop unroll(full)
    for(uint i=0;i<4;i++)for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(acc[i][j],a[i],b[j],acc[i][j]);
 }
 #pragma clang loop unroll(full)
 for(uint i=0;i<4;i++)for(uint j=0;j<4;j++){
    uint offset=(g.y*T+rm+i*16)*nk+g.x*T+cn+j*16;
    s[offset]=acc[i][j].thread_elements()[0]*0.18033688011112042f;
    s[offset+1]=acc[i][j].thread_elements()[1]*0.18033688011112042f;
 }
}
[[kernel,max_total_threads_per_threadgroup(256)]] void dense_softmax_half(
 device const float* s [[buffer(0)]],device half* prob [[buffer(1)]],constant uint* p [[buffer(2)]],
 uint2 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 uint nk=p[0],rows=p[4],off=(g.y*rows+g.x)*nk;
 threadgroup float tmp[8],maxval,total;
 float m=-INFINITY;
 for(uint i=tid;i<nk;i+=256)m=max(m,s[off+i]);
 m=simd_max(m);if(lane==0)tmp[sg]=m;threadgroup_barrier(mem_flags::mem_threadgroup);
 if(tid==0){maxval=tmp[0];for(uint i=1;i<8;i++)maxval=max(maxval,tmp[i]);}
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float sum=0;for(uint i=tid;i<nk;i+=256)sum+=fast::exp2(s[off+i]-maxval);
 sum=simd_sum(sum);if(lane==0)tmp[sg]=sum;threadgroup_barrier(mem_flags::mem_threadgroup);
 if(tid==0){total=0;for(uint i=0;i<8;i++)total+=tmp[i];}
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float inv=1.f/total;for(uint i=tid;i<nk;i+=256)prob[off+i]=half(fast::exp2(s[off+i]-maxval)*inv);
}
[[kernel,max_total_threads_per_threadgroup(128)]] void dense_value64(
 device const half* prob [[buffer(0)]],device const half* v [[buffer(1)]],
 device half* y [[buffer(2)]],constant uint* p [[buffer(3)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
 uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
 constexpr uint T=64,K=32,AL=40,VL=72;
 uint nk=p[0],nq=p[1],c=p[2],base=p[3],rows=p[4],heads=c/64;
 uint batch=g.z/heads,head=g.z%heads;
 prob+=g.z*rows*nk;v+=batch*nk*c;y+=batch*nq*c;
 threadgroup half aa[T*AL],bb[K*VL];
 uint fm=(lane/4&4)+(lane/2%4),fn=(lane/4&2)*2+(lane%2)*2;
 uint rm=sg/2*8+fm,cn=sg%2*8+fn;
 simdgroup_matrix<float,8,8> acc[4][4];
 #pragma clang loop unroll(full)
 for(uint i=0;i<4;i++)for(uint j=0;j<4;j++)acc[i][j]=simdgroup_matrix<float,8,8>(0);
 for(uint start=0;start<nk;start+=K){
    for(uint i=tid;i<T*K/8;i+=128){
        uint r=i/(K/8),z=(i%(K/8))*8;
        *reinterpret_cast<threadgroup uint4*>(aa+r*AL+z)=*reinterpret_cast<device const uint4*>(prob+(g.y*T+r)*nk+start+z);
    }
    for(uint i=tid;i<K*T/8;i+=128){
        uint r=i/(T/8),z=(i%(T/8))*8;
        *reinterpret_cast<threadgroup uint4*>(bb+r*VL+z)=*reinterpret_cast<device const uint4*>(v+(start+r)*c+head*T+z);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for(uint z=0;z<K;z+=8){
        simdgroup_matrix<half,8,8> a[4],b[4];
        #pragma clang loop unroll(full)
        for(uint i=0;i<4;i++){
            a[i].thread_elements()[0]=aa[(rm+i*16)*AL+z+fn];a[i].thread_elements()[1]=aa[(rm+i*16)*AL+z+fn+1];
        }
        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            b[j].thread_elements()[0]=bb[(z+fm)*VL+cn+j*16];b[j].thread_elements()[1]=bb[(z+fm)*VL+cn+j*16+1];
        }
        #pragma clang loop unroll(full)
        for(uint i=0;i<4;i++)for(uint j=0;j<4;j++)simdgroup_multiply_accumulate(acc[i][j],a[i],b[j],acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
 }
 #pragma clang loop unroll(full)
 for(uint i=0;i<4;i++)for(uint j=0;j<4;j++){
    uint offset=(base+g.y*T+rm+i*16)*c+head*T+cn+j*16;
    y[offset]=half(acc[i][j].thread_elements()[0]);y[offset+1]=half(acc[i][j].thread_elements()[1]);
 }
}

// Aligned head-major attention. Included after common Metal declarations.

[[kernel,max_total_threads_per_threadgroup(128)]] void flash_vec32_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=(g.z*(s.channels/64)+g.y)*s.keys*64; v+=(g.z*(s.channels/64)+g.y)*s.keys*64; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=32,LD=72,KL=K+8;
    threadgroup half kt[D*KL],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<float,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        reinterpret_cast<thread float2&>(qf[d].thread_elements())=float2(*reinterpret_cast<device const half2*>(q+a));
        reinterpret_cast<thread float2&>(acc[d].thread_elements())[0]=0;reinterpret_cast<thread float2&>(acc[d].thread_elements())[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        // Aligned noncausal self-attention: 16-byte loads, no tail predicates.
        for(uint i=tid;i<K*D/8;i+=128){
            uint d=i/(K/8),r=(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(kt+d*KL+r)=*reinterpret_cast<device const uint4*>(k+d*s.keys+base+r);
            uint vr=i/(D/8),vd=(i%(D/8))*8;
            *reinterpret_cast<threadgroup uint4*>(vt+vr*LD+vd)=*reinterpret_cast<device const uint4*>(v+(base+vr)*D+vd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[K/8];
        for(uint j=0;j<K/8;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
                simdgroup_matrix<float,8,8> kk;
                reinterpret_cast<thread float2&>(kk.thread_elements())=float2(*reinterpret_cast<threadgroup half2*>(kt+(d*8+row)*KL+j*8+col));
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float2 localmax=float2(mx);
        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            reinterpret_cast<thread float2&>(score[j].thread_elements())*=0.18033688011112042f;
            localmax=max(localmax,reinterpret_cast<thread float2&>(score[j].thread_elements()));
        }
        float m=max(localmax.x,localmax.y);
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));
        float scale=fast::exp2(mx-m);
        float2 sums=0;
        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++)reinterpret_cast<thread float2&>(acc[d].thread_elements())*=scale;
        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            reinterpret_cast<thread float2&>(score[j].thread_elements())=fast::exp2(reinterpret_cast<thread float2&>(score[j].thread_elements())-m);
            sums+=reinterpret_cast<thread float2&>(score[j].thread_elements());
        }
        float sum=sums.x+sums.y;
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<K/8;j++){
                simdgroup_matrix<float,8,8> vv;
                reinterpret_cast<thread float2&>(vv.thread_elements())=float2(*reinterpret_cast<threadgroup half2*>(vt+(j*8+row)*LD+d*8+col));
                simdgroup_multiply_accumulate(acc[d],score[j],vv,acc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv=1.f/den;
    #pragma clang loop unroll(full)
    for(uint d=0;d<8;d++)*reinterpret_cast<device half2*>(y+qr*s.channels+head+d*8+col)=half2(reinterpret_cast<thread float2&>(acc[d].thread_elements())*inv);
}

[[kernel,max_total_threads_per_threadgroup(128)]] void flash_vec64_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=(g.z*(s.channels/64)+g.y)*s.keys*64; v+=(g.z*(s.channels/64)+g.y)*s.keys*64; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=64,LD=72,KL=K+8;
    threadgroup half kt[D*KL],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<float,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        reinterpret_cast<thread float2&>(qf[d].thread_elements())=float2(*reinterpret_cast<device const half2*>(q+a));
        reinterpret_cast<thread float2&>(acc[d].thread_elements())[0]=0;reinterpret_cast<thread float2&>(acc[d].thread_elements())[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        // Aligned noncausal self-attention: 16-byte loads, no tail predicates.
        for(uint i=tid;i<K*D/8;i+=128){
            uint d=i/(K/8),r=(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(kt+d*KL+r)=*reinterpret_cast<device const uint4*>(k+d*s.keys+base+r);
            uint vr=i/(D/8),vd=(i%(D/8))*8;
            *reinterpret_cast<threadgroup uint4*>(vt+vr*LD+vd)=*reinterpret_cast<device const uint4*>(v+(base+vr)*D+vd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[K/8];
        for(uint j=0;j<K/8;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
                simdgroup_matrix<float,8,8> kk;
                reinterpret_cast<thread float2&>(kk.thread_elements())=float2(*reinterpret_cast<threadgroup half2*>(kt+(d*8+row)*KL+j*8+col));
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float2 localmax=float2(mx);
        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            reinterpret_cast<thread float2&>(score[j].thread_elements())*=0.18033688011112042f;
            localmax=max(localmax,reinterpret_cast<thread float2&>(score[j].thread_elements()));
        }
        float m=max(localmax.x,localmax.y);
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));
        float scale=fast::exp2(mx-m);
        float2 sums=0;
        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++)reinterpret_cast<thread float2&>(acc[d].thread_elements())*=scale;
        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            reinterpret_cast<thread float2&>(score[j].thread_elements())=fast::exp2(reinterpret_cast<thread float2&>(score[j].thread_elements())-m);
            sums+=reinterpret_cast<thread float2&>(score[j].thread_elements());
        }
        float sum=sums.x+sums.y;
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
            #pragma clang loop unroll(full)
            for(uint j=0;j<K/8;j++){
                simdgroup_matrix<float,8,8> vv;
                reinterpret_cast<thread float2&>(vv.thread_elements())=float2(*reinterpret_cast<threadgroup half2*>(vt+(j*8+row)*LD+d*8+col));
                simdgroup_multiply_accumulate(acc[d],score[j],vv,acc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv=1.f/den;
    #pragma clang loop unroll(full)
    for(uint d=0;d<8;d++)*reinterpret_cast<device half2*>(y+qr*s.channels+head+d*8+col)=half2(reinterpret_cast<thread float2&>(acc[d].thread_elements())*inv);
}






[[kernel,max_total_threads_per_threadgroup(128)]] void flash_vec32_jmajor_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=(g.z*(s.channels/64)+g.y)*s.keys*64; v+=(g.z*(s.channels/64)+g.y)*s.keys*64; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=32,LD=72,KL=K+8;
    threadgroup half kt[D*KL],vt[K*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<float,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        reinterpret_cast<thread float2&>(qf[d].thread_elements())=float2(*reinterpret_cast<device const half2*>(q+a));
        reinterpret_cast<thread float2&>(acc[d].thread_elements())[0]=0;reinterpret_cast<thread float2&>(acc[d].thread_elements())[1]=0;
    }
    float mx=-INFINITY,den=0;
    for(uint base=0;base<s.keys;base+=K){
        // Aligned noncausal self-attention: 16-byte loads, no tail predicates.
        for(uint i=tid;i<K*D/8;i+=128){
            uint d=i/(K/8),r=(i%(K/8))*8;
            *reinterpret_cast<threadgroup uint4*>(kt+d*KL+r)=*reinterpret_cast<device const uint4*>(k+d*s.keys+base+r);
            uint vr=i/(D/8),vd=(i%(D/8))*8;
            *reinterpret_cast<threadgroup uint4*>(vt+vr*LD+vd)=*reinterpret_cast<device const uint4*>(v+(base+vr)*D+vd);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float,8,8> score[K/8];
        for(uint j=0;j<K/8;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
                simdgroup_matrix<float,8,8> kk;
                reinterpret_cast<thread float2&>(kk.thread_elements())=float2(*reinterpret_cast<threadgroup half2*>(kt+(d*8+row)*KL+j*8+col));
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float2 localmax=float2(mx);
        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            reinterpret_cast<thread float2&>(score[j].thread_elements())*=0.18033688011112042f;
            localmax=max(localmax,reinterpret_cast<thread float2&>(score[j].thread_elements()));
        }
        float m=max(localmax.x,localmax.y);
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));
        float scale=fast::exp2(mx-m);
        float2 sums=0;
        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++)reinterpret_cast<thread float2&>(acc[d].thread_elements())*=scale;
        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            reinterpret_cast<thread float2&>(score[j].thread_elements())=fast::exp2(reinterpret_cast<thread float2&>(score[j].thread_elements())-m);
            sums+=reinterpret_cast<thread float2&>(score[j].thread_elements());
        }
        float sum=sums.x+sums.y;
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
        #pragma clang loop unroll(full)
        for(uint j=0;j<K/8;j++){
            #pragma clang loop unroll(full)
            for(uint d=0;d<8;d++){
                simdgroup_matrix<float,8,8> vv;
                reinterpret_cast<thread float2&>(vv.thread_elements())=float2(*reinterpret_cast<threadgroup half2*>(vt+(j*8+row)*LD+d*8+col));
                simdgroup_multiply_accumulate(acc[d],score[j],vv,acc[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv=1.f/den;
    #pragma clang loop unroll(full)
    for(uint d=0;d<8;d++)*reinterpret_cast<device half2*>(y+qr*s.channels+head+d*8+col)=half2(reinterpret_cast<thread float2&>(acc[d].thread_elements())*inv);
}



kernel void flash_cross96_exact_out(device const half* q [[buffer(0)]],device const half* k [[buffer(1)]],
 device const half* v [[buffer(2)]],device half* y [[buffer(3)]],constant Flash64& s [[buffer(4)]],
 uint3 g [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],uint sg [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    q+=g.z*s.queries*s.channels; k+=g.z*s.keys*s.channels; v+=g.z*s.keys*s.channels; y+=g.z*s.queries*s.channels;
    constexpr uint D=64,K=32,LD=72;
    threadgroup half kt[96*LD],vt[96*LD];
    uint row=(lane/4&4)+(lane/2%4),col=(lane/4&2)*2+(lane%2)*2;
    uint qr=s.base+g.x*32+sg*8+row,head=g.y*D;
    simdgroup_matrix<half,8,8> qf[8];
    simdgroup_matrix<float,8,8> acc[8];

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
        uint a=qr*s.channels+head+d*8+col;
        qf[d].thread_elements()[0]=qr<s.queries?half(q[a]):half(0);
        qf[d].thread_elements()[1]=qr<s.queries?half(q[a+1]):half(0);
        acc[d].thread_elements()[0]=0;acc[d].thread_elements()[1]=0;
    }
    float mx=-INFINITY,den=0;
    // All short-context K/V are immutable for the life of the group.
    // Keep the original 32-key softmax update order and probability rounding.
    for(uint i=tid;i<96*D/8;i+=128){
        uint r=i/(D/8),d=(i%(D/8))*8;
        uint4 a=0,b=0;
        if(r<s.keys){
            uint off=r*s.channels+head+d;
            a=*reinterpret_cast<device const uint4*>(k+off);
            b=*reinterpret_cast<device const uint4*>(v+off);
        }
        *reinterpret_cast<threadgroup uint4*>(kt+r*LD+d)=a;
        *reinterpret_cast<threadgroup uint4*>(vt+r*LD+d)=b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint base=0;base<s.keys;base+=K){
        simdgroup_matrix<float,8,8> score[4];
        for(uint j=0;j<4;j++)score[j]=simdgroup_matrix<float,8,8>(0);

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
                simdgroup_matrix<half,8,8> kk;
                kk.thread_elements()[0]=kt[(base+j*8+col)*LD+d*8+row];
                kk.thread_elements()[1]=kt[(base+j*8+col+1)*LD+d*8+row];
                simdgroup_multiply_accumulate(score[j],qf[d],kk,score[j]);
            }
        }
        float m=-INFINITY;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++)for(uint i=0;i<2;i++){
            uint key=base+j*8+col+i;
            float z=key<s.keys&&(!s.causal||key<=qr)?score[j].thread_elements()[i]*0.125f:-INFINITY;
            score[j].thread_elements()[i]=z;m=max(m,z);
        }
        m=max(m,simd_shuffle_xor(m,1));m=max(m,simd_shuffle_xor(m,8));m=max(m,mx);
        float scale=exp(mx-m),sum=0;
        for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)acc[d].thread_elements()[i]*=scale;

        #pragma clang loop unroll(full)
        for(uint j=0;j<4;j++){
            simdgroup_matrix<half,8,8> prob;
            for(uint i=0;i<2;i++){
                float z=exp(score[j].thread_elements()[i]-m);sum+=z;prob.thread_elements()[i]=half(z);
            }

        #pragma clang loop unroll(full)
        for(uint d=0;d<8;d++){
                simdgroup_matrix<half,8,8> vv;vv.thread_elements()[0]=vt[(base+j*8+row)*LD+d*8+col];vv.thread_elements()[1]=vt[(base+j*8+row)*LD+d*8+col+1];
                simdgroup_multiply_accumulate(acc[d],prob,vv,acc[d]);
            }
        }
        sum+=simd_shuffle_xor(sum,1);sum+=simd_shuffle_xor(sum,8);
        den=den*scale+sum;mx=m;
    }
    if(qr<s.queries)for(uint d=0;d<8;d++)for(uint i=0;i<2;i++)
        y[qr*s.channels+head+d*8+col+i]=acc[d].thread_elements()[i]/den;
}
