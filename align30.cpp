// 16 kHz mono PCM, 10 ms windows. No runtime dependencies on Windows.
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
extern "C" {int _fltused=0;}
#else
#define API extern "C"
#endif
API void energy30(const short* samples,int n,float* power){
    for(int i=0;i<n;i++){
        double sum=0,dc=0;
        for(int j=0;j<160;j++){
            double v=*samples++;sum+=v*v;dc+=v;
        }
        power[i]=float((sum-dc*dc/160)/160);
    }
}
API void activity30(const float* p,int n,float threshold,unsigned char* out){
    for(int i=0;i<n;i++)out[i]=p[i]>threshold;
    // Bridge tiny dips, discard short spikes, then join speech through micro-pauses.
    for(int pass=0;pass<3;pass++){
        int limit=pass==0?4:pass==1?7:18;
        for(int i=0;i<n;){
            int j=i+1;while(j<n && out[j]==out[i])++j;
            if(out[i]==(pass==1) && j-i<limit && (pass==1 || (i>0&&j<n)))
                for(int k=i;k<j;k++)out[k]=pass!=1;
            i=j;
        }
    }
}
