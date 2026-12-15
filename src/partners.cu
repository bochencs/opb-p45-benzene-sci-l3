#include "engine.cu"
__global__ void spin_edges(int count,int2 *edges,Det *det,double *coef,double *result){
    LOOP(idx,count){
        int2 edge=edges[idx];Det left=det[edge.x],right=det[edge.y];
        if((left.bits[0]^right.bits[0])!=(left.bits[2]^right.bits[2])||(left.bits[1]^right.bits[1])!=(left.bits[3]^right.bits[3]))continue;
        int other=-1,last=-1,src=extract(left,right,other),dst=extract(right,left,last);
        if(other<128||src+128!=last||dst+128!=other)continue;
        int parity=left.move(src,dst);parity+=left.move(other,last);
        atomicAdd(result,((parity&1)?2.:-2.)*coef[edge.x]*coef[edge.y]);
    }
}
__global__ void partners(int count,Det *det,Occ *occ,int *perms,Table table,int mode){
    LOOP(row,count){
        Det parent=det[row];Occ list=occ[row];
        if(mode==0){
            for(int op=0;op<6;op++){
                Det child={};
                for(int idx=0;idx<30;idx++){
                    int pos=list.pos[idx];child.flip(perms[108*op+(pos&127)]+(pos&128));
                }
                table.put(child,1);
            }
        }else{
            for(int first=0;first<15;first++){
                int src=list.pos[first];if(parent.has(src+128))continue;
                for(int second=15;second<30;second++){
                    int dst=list.pos[second]-128;if(parent.has(dst))continue;
                    Det child=parent;child.flip(src);child.flip(dst);child.flip(src+128);child.flip(dst+128);table.put(child,1);
                }
            }
        }
    }
}
__global__ void products(int count,Det *doubles,double *amps,Real threshold,Table table){
    LOOP(idx,count*count){
        int first=idx/count,second=idx%count;
        if(first>=second||fabs(amps[first]*amps[second])<threshold)continue;
        Det child;bool valid=true;
        for(int part=0;part<4;part++){
            Word ref=(part&1)?0:32767,one=doubles[first].bits[part]^ref,two=doubles[second].bits[part]^ref;
            if(one&two)valid=false;
            child.bits[part]=one^two^ref;
        }
        if(valid)table.put(child,fabs(amps[first]*amps[second]));
    }
}
extern "C" void checkspin(int count,int2 *edges,Det *det,double *coef,double *result){LAUNCH(spin_edges,count,count,edges,det,coef,result);}
extern "C" void generate(int count,Det *det,Occ *occ,int *perms,int mode,int size,Word *tags,Det *dets,Real *amps,int *failed,int number,Det *doubles,Real *weights,Real threshold){
    Table table{size-1,tags,dets,amps,failed};
    LAUNCH(mark,count,count,det,table);
    if(mode<2){LAUNCH(partners,count,count,det,occ,perms,table,mode);}
    else {LAUNCH(products,number*number,number,doubles,weights,threshold,table);}
    LAUNCH(exclude,count,count,det,table);
}
