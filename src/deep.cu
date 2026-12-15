#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <omp.h>
using Word=unsigned long long;
using Real=double;
constexpr int square=108*108;
#define DEV __device__ __forceinline__
#define LOOP(index,count) for(int index=blockIdx.x*blockDim.x+threadIdx.x;index<(count);index+=gridDim.x*blockDim.x)
#define LAUNCH(kernel,count,...) kernel<<<min(65535,1+int((count)/256)),256>>>(__VA_ARGS__)
struct Det {
    Word bits[4];
    DEV bool has(int pos) const {return (bits[pos>>6]>>(pos&63))&1;}
    DEV void flip(int pos){bits[pos>>6]^=1ULL<<(pos&63);}
    DEV int phase(int pos) const {return __popcll(bits[pos>>6]&((1ULL<<(pos&63))-1))+((pos&64)?__popcll(bits[(pos>>6)-1]):0);}
    DEV int move(int src,int dst){int parity=phase(src);flip(src);parity+=phase(dst);flip(dst);return parity;}
    DEV Word hash() const {
        Word val=0x612bc83d1a26db77ULL;
        for(int idx=0;idx<4;idx++)val=(val^bits[idx])*0x9e3779b97f4a7c15ULL, val^=val>>29;
        return val|1ULL;
    }
};
using Byte=unsigned char;
struct Occ {Byte pos[30];};
DEV Occ occupied(Det det){
    Occ occ;int num=0;
    for(int part=0;part<4;part++)for(Word mask=det.bits[part];mask;mask&=mask-1)occ.pos[num++]=part*64+__ffsll(mask)-1;
    return occ;
}
DEV int pairid(int src,int dst){return (src&127)*108+(dst&127);}
DEV int addr(int src,int dst,int other,int last){return pairid(src,dst)*square+pairid(other,last);}
DEV bool same(int first,int second){return (first>>7)==(second>>7);}
struct Ham {
    Real *one,*two;
    DEV Real diag(const Occ &occ,Real weight=0){
        Real sum=0;
        for(int row=0;row<30;row++){
            int src=occ.pos[row];int idx=pairid(src,src);
            if(weight)atomicAdd(one+idx,weight);else sum+=one[idx];
            for(int col=0;col<row;col++){
                int other=occ.pos[col];int direct=addr(src,src,other,other),exchange=addr(src,other,other,src);
                if(weight){atomicAdd(two+direct,weight);if(same(src,other))atomicAdd(two+exchange,-weight);}
                else {sum+=two[direct];if(same(src,other))sum-=two[exchange];}
            }
        }
        return sum;
    }
    DEV Real single(const Occ &occ,int src,int dst,Real weight=0){
        int idx=pairid(src,dst);Real sum=0;
        if(weight)atomicAdd(one+idx,weight);else sum=one[idx];
        for(int row=0;row<30;row++){
            int other=occ.pos[row];if(other==src)continue;
            int direct=addr(src,dst,other,other),exchange=addr(src,other,other,dst);
            if(weight){atomicAdd(two+direct,weight);if(same(src,other))atomicAdd(two+exchange,-weight);}
            else {sum+=two[direct];if(same(src,other))sum-=two[exchange];}
        }
        return sum;
    }
};
__global__ void init(int count,Det *det,Occ *occ,Ham ham,Real *diag,Real *coef){
    LOOP(row,count){Occ list=occupied(det[row]);if(coef){Real val=coef[row];if(val)ham.diag(list,val*val);}else {occ[row]=list;diag[row]=ham.diag(list);}}
}
extern "C" void setup(int count,Det *det,Occ *occ,Real *one,Real *two,Real *diag,Real *coef){LAUNCH(init,count,count,det,occ,(Ham{one,two}),diag,coef);}
__constant__ int2 holes[465];
extern "C" void prepare(){
    int2 list[465];int num=0;
    for(int row=0;row<30;row++)list[num++]={row,-1};
    for(int spin=0;spin<30;spin+=15)for(int row=spin;row<spin+15;row++)for(int col=row+1;col<spin+15;col++)list[num++]={row,col};
    for(int row=0;row<15;row++)for(int col=15;col<30;col++)list[num++]={row,col};
    cudaMemcpyToSymbol(holes,list,sizeof(list));
}
DEV Det deleted(Det det,const Occ &occ,int key){int2 pos=holes[key];det.flip(occ.pos[pos.x]);if(pos.y>=0)det.flip(occ.pos[pos.y]);return det;}
__global__ void keys(int total,int per,int base,Det *det,Occ *occ,Word *out){
    LOOP(idx,total){int row=idx/per;out[idx]=deleted(det[row],occ[row],base+idx%per).hash();}
}
extern "C" void makekeys(int total,int per,int base,Det *det,Occ *occ,Word *out){LAUNCH(keys,total,total,per,base,det,occ,out);}
DEV int extract(Det left,Det right,int &second);
__global__ void connect(int total,int per,int base,Det *det,Occ *occ,Word *sorted,long *order,int2 *edges,int *used,int limit,int core,Ham ham,Real *coef,Real *residual){
    LOOP(idx,total){
        if(idx+1==total||sorted[idx]!=sorted[idx+1])continue;
        int first=order[idx],row=first/per;Det left=det[row];int2 pos=holes[base+first%per];
        int src=occ[row].pos[pos.x],other=pos.y<0?src:occ[row].pos[pos.y];
        Det common=deleted(left,occ[row],base+first%per);
        for(int next=idx+1;next<total&&sorted[next]==sorted[idx];next++){
            int second=order[next],col=second/per;
            if(core && (row<core)==(col<core))continue;
            Det right=det[col];if(right.has(src)||right.has(other))continue;
            Det test=deleted(right,occ[col],base+second%per);Word diff=0;
            for(int part=0;part<4;part++)diff|=common.bits[part]^test.bits[part];
            if(diff)continue;
            if(!core){int offset=atomicAdd(used,1);if(offset>=0&&offset<limit)edges[offset]={row,col};continue;}
            int last=-1,dst=extract(right,left,last);
            Det moved=left;
            int parity=moved.move(src,dst);
            Real value;
            if(last<0)value=ham.single(occ[row],src,dst);
            else {
                parity+=moved.move(other,last);
                value=ham.two[addr(src,dst,other,last)]-(same(src,other)?ham.two[addr(src,last,other,dst)]:0);
            }
            atomicAdd(residual+max(row,col)-core,coef[min(row,col)]*((parity&1)?-value:value));
        }
    }
}
extern "C" void graph(int total,int per,int base,Det *det,Occ *occ,Word *sorted,long *order,int2 *edges,int *used,int limit,int core,Real *one,Real *two,Real *coef,Real *residual){LAUNCH(connect,total,total,per,base,det,occ,sorted,order,edges,used,limit,core,(Ham{one,two}),coef,residual);}
__global__ void degrees(int count,int2 *edges,int *degree){LOOP(idx,count){int2 edge=edges[idx];atomicAdd(degree+edge.x,1);atomicAdd(degree+edge.y,1);}}
extern "C" void degree(int count,int2 *edges,int *deg){LAUNCH(degrees,count,count,edges,deg);}
DEV int extract(Det left,Det right,int &second){
    int first=-1;
    for(int part=0;part<4;part++){
        Word diff=left.bits[part]&~right.bits[part];if(!diff)continue;
        int pos=part*64+__ffsll(diff)-1;
        if(first>=0){second=pos;break;}first=pos;diff&=diff-1;if(diff){second=part*64+__ffsll(diff)-1;break;}
    }return first;
}
__global__ void evaluate(int count,int2 *edges,Det *det,Occ *occ,Ham ham,unsigned *cursor,int *cols,Real *values,Real *coef){
    LOOP(idx,count){
        int2 edge=edges[idx];int row=edge.x,col=edge.y;Det left=det[row],right=det[col];
        int other=-1,last=-1,src=extract(left,right,other),dst=extract(right,left,last);
        int parity=left.move(src,dst);if(other>=0)parity+=left.move(other,last);
        Real sign=(parity&1)?-1:1,weight=coef?2*sign*coef[row]*coef[col]:0,val=0;
        if(coef&&!weight)continue;
        if(other<0)val=sign*ham.single(occ[row],src,dst,weight);
        else {
            int direct=addr(src,dst,other,last),exchange=addr(src,last,other,dst);
            if(coef){atomicAdd(ham.two+direct,weight);if(same(src,other))atomicAdd(ham.two+exchange,-weight);}
            else val=sign*(ham.two[direct]-(same(src,other)?ham.two[exchange]:0));
        }
        if(!coef){unsigned first=atomicAdd(cursor+row,1),second=atomicAdd(cursor+col,1);cols[first]=col;cols[second]=row;values[first]=values[second]=val;}
    }
}
extern "C" void fill(int count,int2 *edges,Det *det,Occ *occ,Real *one,Real *two,unsigned *cursor,int *cols,Real *values,Real *coef){LAUNCH(evaluate,count,count,edges,det,occ,(Ham{one,two}),cursor,cols,values,coef);}
__global__ void multiply(int count,unsigned *offset,int *cols,Real *values,Real *diag,Real *vec,Real *out){
    int lane=threadIdx.x%32;
    for(int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;row<count;row+=gridDim.x*blockDim.x/32){
        Real sum=0;for(unsigned idx=offset[row]+lane;idx<offset[row+1];idx+=32)sum+=values[idx]*vec[cols[idx]];
        for(int step=16;step;step/=2)sum+=__shfl_down_sync(0xffffffff,sum,step);
        if(!lane)out[row]=sum+diag[row]*vec[row];
    }
}
extern "C" void spmv(int count,unsigned *offset,int *cols,Real *values,Real *diag,Real *vec,Real *out){LAUNCH(multiply,count*32,count,offset,cols,values,diag,vec,out);}
struct Table {
    int shard,shardmask;int mask;Word *tags;Det *dets;Real *amps;int *failed;
    DEV void put(Det det,Real amp){
        Word key=det.hash();if(((key>>40)&shardmask)!=shard)return;int slot=(key>>1)&mask;
        for(int probe=0;probe<100;probe++,slot=(slot+1)&mask){
            Word old=atomicCAS(tags+slot,0ULL,key);
            if(!old)dets[slot]=det;
            if(!old||old==key){if(amp)atomicAdd(amps+slot,amp);return;}
        }atomicExch(failed,1);
    }
};
__global__ void mark(int count,Det *det,Table table){LOOP(row,count)table.put(det[row],0);}
__global__ void spawn(int count,Det *det,Occ *occ,Real *coef,Ham ham,int *order,Real cutoff,Table table){
    LOOP(idx,count*435){
        int row=idx/435;Real amp=coef[row];if(fabs(amp)*0.5<cutoff)continue;
        int2 pos=holes[30+idx%435];int src=occ[row].pos[pos.x],other=occ[row].pos[pos.y];bool exchange=same(src,other);
        int *list=order+(pairid(src,other)+exchange*square)*square;
        Det parent=det[row];
        for(int rank=0;rank<square;rank++){
            int code=list[rank],dst=code/108+(src&128),last=code%108+(other&128);
            Real value=amp*(ham.two[addr(src,dst,other,last)]-(exchange?ham.two[addr(src,last,other,dst)]:0));
            if(fabs(value)<cutoff)break;
            if(parent.has(dst)||parent.has(last)||(exchange&&dst>=last))continue;
            Det child=parent;int parity=child.move(src,dst);parity+=child.move(other,last);
            table.put(child,(parity&1)?-value:value);
        }
    }
}
__global__ void singles(int count,Det *det,Occ *occ,Real *coef,Ham ham,Real cutoff,Table table){
    LOOP(idx,count*3240){
        int row=idx/3240;Real amp=coef[row];if(fabs(amp)*0.5<cutoff)continue;
        int src=occ[row].pos[idx/108%30],dst=idx%108+(src&128);Det child=det[row];if(child.has(dst))continue;
        Real value=amp*ham.single(occ[row],src,dst);if(fabs(value)<cutoff)continue;
        int parity=child.move(src,dst);table.put(child,(parity&1)?-value:value);
    }
}
__global__ void exclude(int count,Det *det,Table table){
    LOOP(row,count){Word key=det[row].hash();int slot=(key>>1)&table.mask;
        for(int probe=0;probe<100;probe++,slot=(slot+1)&table.mask)if(table.tags[slot]==key){table.amps[slot]=0;break;}}
}
extern "C" void selectci(int count,int core,Det *det,Occ *occ,Real *coef,Real *one,Real *two,int *order,Real cutoff,int size,Word *tags,Det *dets,Real *amps,int *failed,int shard,int shardmask){
    Table table{shard,shardmask,size-1,tags,dets,amps,failed};Ham ham{one,two};
    LAUNCH(mark,count,count,det,table);
    LAUNCH(spawn,core*435,core,det,occ,coef,ham,order,cutoff,table);
    int top=min(core,650000);LAUNCH(singles,top*3240,top,det,occ,coef,ham,cutoff,table);
    LAUNCH(exclude,count,count,det,table);
}
extern "C" int validate(int count,Det *det){
    int bad=0;
    #pragma omp parallel for reduction(+:bad) num_threads(4)
    for(int row=0;row<count;row++)for(int spin=0;spin<4;spin+=2){
        auto bits=det[row].bits+spin;
        bad+=(bits[1]>>44)!=0||__builtin_popcountll(bits[0])+__builtin_popcountll(bits[1])!=15;
    }return bad;
}
