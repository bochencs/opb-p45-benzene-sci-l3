#include "engine.cu"
__global__ void transfers(int count,int *offset,int *cols,double *values,double *gap,double *amp,bool *active,double *relax,double *gain,int *mate){
    LOOP(row,count){
        double best=0;
        int partner=row;
        if(!active[row]){
            double denom=gap[row]*(1-fmin(.15,relax[row]));
            for(int slot=offset[row];slot<offset[row+1];slot++){
                int col=cols[slot];double element=values[slot];
                if(fabs(element)<0.005||!active[col])continue;
                double residual=amp[row]*gap[row]+element*amp[col];
                double change=residual*residual/(denom+element*element/gap[col])-amp[col]*amp[col]*gap[col]*(1-fmin(.15,relax[col]));
                if(change>best){best=change;partner=col;}
            }
        }
        gain[row]=best;mate[row]=partner;
    }
}
extern "C" void transfer(int count,int *offset,int *cols,double *values,double *gap,double *amp,bool *active,double *relax,double *gain,int *mate){
    LAUNCH(transfers,count,count,offset,cols,values,gap,amp,active,relax,gain,mate);
}
__global__ void couples(int count,int *offset,int *cols,double *values,double *gap,double *amp,bool *active,double *relax,double *bonus,int *mate){
    LOOP(row,count){
        double correction=0, best=0;
        int partner=row;
        double cost=amp[row]*amp[row]*gap[row];
        if(cost<4.e-8){
            for(int slot=offset[row];slot<offset[row+1];slot++){
                int col=cols[slot];double element=values[slot];
                if(active[col])correction+=element*element/gap[col];
                if(fabs(element)<0.008||active[row]!=active[col])continue;
                double other=amp[col]*amp[col]*gap[col];
                double benefit=-2*element*amp[row]*amp[col];
                if(!active[row])benefit=(benefit+(cost+other)*element*element/(gap[row]*gap[col]))/(1-element*element/(gap[row]*gap[col]));
                double edge=(benefit-fabs(cost-other))*0.5;
                if(edge>best){best=edge;partner=col;}
            }
        }
        relax[row]=correction/gap[row];bonus[row]=best;mate[row]=partner;
    }
}
extern "C" void evaluate(int count,int *offset,int *cols,double *values,double *gap,double *amp,bool *active,double *relax,double *bonus,int *mate){
    LAUNCH(couples,count,count,offset,cols,values,gap,amp,active,relax,bonus,mate);
}
