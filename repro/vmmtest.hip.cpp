// vmmtest: moves 2 MiB chunks between two reserved ranges E ("experts") and K ("KV") the way strata-q4-lite's elastic KV does,
// and checks every word with a kernel (and with BACK=1 also by copying it back to the host).
//   vmmtest <mode> <rounds> [sync] [pause_ms]
//   mode 0: the handle moves E -> K and back to E (other address than before)   1: on the way back a new chunk (release + create)
//        2: new chunks both ways   3: unmap + map the same handle at the same address   5: like strata-q4-lite with KEEP=0:
//        part of the KV chunks come from the driver, E gets some of them back, the rest is released   7: like the default (KEEP):
//        chunks move once from E to never used K addresses, nothing comes back
//   env: FLUSH=1 hipMalloc + hipFree 4 MiB after the maps (the workaround), BACK=1 read back by hipMemcpy, COPY=1 copies split per chunk
// hipcc -O2 --offload-arch=gfx1201 vmmtest.hip.cpp -o vmmtest
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unistd.h>
typedef hipMemGenericAllocationHandle_t H; static const size_t G=2u<<20; static int dev=0;
#define CK(x) do{ hipError_t e_=(x); if(e_!=hipSuccess){ printf("FAIL round %d line %d %s: %s\n",R,__LINE__,#x,hipGetErrorString(e_)); fflush(stdout); exit(2);} }while(0)
static int R=0; static int SYNC=0,SLEEP=0; static void rel(H h); 
__global__ void fill(unsigned* p,size_t n,unsigned s){ size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x; if(i<n) p[i]=(unsigned)i*2654435761u+s; }
__global__ void check(const unsigned* p,size_t n,unsigned s,unsigned* bad){ size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x; if(i<n && p[i]!=(unsigned)i*2654435761u+s) atomicAdd(bad,1u); }
// FLUSH=1: hipMalloc + hipFree of 4 MiB makes KFD flush the TLB (ROCm/TheRock#8744, missing flush after hipMemUnmap before Linux 7.3.8)
static void flush_(){ static bool on=getenv("FLUSH")!=nullptr; if(!on) return; void* p; CK(hipMalloc(&p,4u<<20)); CK(hipFree(p)); }
static void pause_(){ if(SYNC) CK(hipDeviceSynchronize()); if(SLEEP) usleep(SLEEP*1000); }
static H mk(){ hipMemAllocationProp p{}; p.type=hipMemAllocationTypePinned; p.location.type=hipMemLocationTypeDevice; p.location.id=dev; H h=nullptr; CK(hipMemCreate(&h,G,&p,0)); return h; }
static void mapc(char* b,int i,H h){ CK(hipMemMap(b+i*G,G,0,h,0)); hipMemAccessDesc d{}; d.location.type=hipMemLocationTypeDevice; d.location.id=dev; d.flags=hipMemAccessFlagsProtReadWrite; CK(hipMemSetAccess(b+i*G,G,&d,1)); }
static double used(){ FILE* f=fopen("/sys/class/drm/card0/device/mem_info_vram_used","r"); double v=0; if(f){ if(fscanf(f,"%lf",&v)!=1) v=0; fclose(f);} return v/1048576; }
static void cp(void* d,const void* s_,size_t n,hipMemcpyKind k,size_t off){ static int C=getenv("COPY")?atoi(getenv("COPY")):0; if(!C){ CK(hipMemcpy(d,s_,n,k)); return; } size_t p=0; while(p<n){ size_t m=G-(off+p)%G; if(m>n-p) m=n-p; CK(hipMemcpy((char*)d+p,(const char*)s_+p,m,k)); p+=m; } }
int main(int c,char** v){
  int mode=atoi(v[1]),rounds=atoi(v[2]); if(c>3) SYNC=atoi(v[3]); if(c>4) SLEEP=atoi(v[4]); const int NE=200,NK=80; const size_t W=G/4; char *E,*K; CK(hipSetDevice(dev));
  CK(hipMemAddressReserve((void**)&E,NE*G,0,nullptr,0)); CK(hipMemAddressReserve((void**)&K,NK*G,0,nullptr,0));
  std::vector<H> e(NE),k(NK); for(int i=0;i<NE;i++){ e[i]=mk(); mapc(E,i,e[i]); }
  unsigned* bad; CK(hipMalloc(&bad,4)); CK(hipMemset(bad,0,4)); unsigned* host; CK(hipHostMalloc(&host,NE*G,0));
  hipStream_t s; CK(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));
  fill<<<dim3((NE*W+255)/256),256,0,s>>>((unsigned*)E,NE*W,7); CK(hipStreamSynchronize(s)); CK(hipMemcpy(host,E,NE*G,hipMemcpyDeviceToHost));
  double u0=used(); size_t fr,to; CK(hipMemGetInfo(&fr,&to)); printf("mode %d start: VRAM used %.0f MiB, hip free %.0f MiB\n",mode,u0,fr/1048576.0); fflush(stdout);
  if(mode==7){ static unsigned* g=(unsigned*)malloc(NE*G); for(R=1;R<=NK/4;R++){ int a=(R-1)*4; CK(hipDeviceSynchronize());
      for(int i=a;i<a+4;i++){ int x=NE-1-i; CK(hipMemUnmap(E+x*G,G)); mapc(K,i,e[x]); } size_t m=a+4,left=NE-m;
      fill<<<dim3((m*W+255)/256),256,0,s>>>((unsigned*)K,m*W,R); check<<<dim3((m*W+255)/256),256,0,s>>>((unsigned*)K,m*W,R,bad); check<<<dim3((left*W+255)/256),256,0,s>>>((unsigned*)E,left*W,7,bad); CK(hipStreamSynchronize(s));
      unsigned b=0; CK(hipMemcpy(&b,bad,4,hipMemcpyDeviceToHost)); size_t w=0; cp(g,K,m*G,hipMemcpyDeviceToHost,0); for(size_t i=0;i<m*W;i++) w+=g[i]!=(unsigned)i*2654435761u+R; cp(g,E,left*G,hipMemcpyDeviceToHost,0); for(size_t i=0;i<left*W;i++) w+=g[i]!=host[i];
      if(b||w){ printf("WRONG DATA mode 7 round %d: kernel %u, readback %zu words\n",R,b,w); exit(3);} } printf("mode 7 ok (%d steps, kernel and readback)\n",NK/4); return 0; }
  for(R=1;R<=rounds;R++){
    int n=20+(R%4)*20; CK(hipDeviceSynchronize());
    for(int i=0;i<n;i++){ int x=NE-1-i; CK(hipMemUnmap(E+x*G,G)); H h=e[x]; if(mode==2){ CK(hipMemRelease(h)); h=mk(); } k[i]=h; }
    int nd=0; if(mode==5){ nd=n/2; if(n+nd>NK) nd=NK-n; for(int i=n-1;i>=0;i--) k[i+nd]=k[i]; for(int i=0;i<nd;i++) k[i]=mk(); }
    if(mode==5){
      int m=n+nd; for(int i=0;i<m;i++) mapc(K,i,k[i]); flush_();
      fill<<<dim3((m*W+255)/256),256,0,s>>>((unsigned*)K,m*W,R); check<<<dim3((m*W+255)/256),256,0,s>>>((unsigned*)K,m*W,R,bad); CK(hipStreamSynchronize(s)); CK(hipDeviceSynchronize());
      for(int i=m-1;i>=0;i--) CK(hipMemUnmap(K+i*G,G)); pause_();
      for(int i=0;i<n;i++){ int x=NE-n+i; e[x]=k[m-1-((i+R)%m)]; }
      std::vector<char> u(m,0); for(int i=0;i<n;i++) u[m-1-((i+R)%m)]=1; for(int i=0;i<n;i++) mapc(E,NE-n+i,e[NE-n+i]);
      for(int i=0;i<m;i++) if(!u[i]) CK(hipMemRelease(k[i])); pause_();
    } else if(mode==3) for(int i=0;i<n;i++) mapc(E,NE-1-i,k[i]);
    else {
      for(int i=0;i<n;i++) mapc(K,i,k[i]);
      flush_();
      fill<<<dim3((n*W+255)/256),256,0,s>>>((unsigned*)K,n*W,R); check<<<dim3((n*W+255)/256),256,0,s>>>((unsigned*)K,n*W,R,bad); CK(hipStreamSynchronize(s)); CK(hipDeviceSynchronize());
      for(int i=n-1;i>=0;i--) CK(hipMemUnmap(K+i*G,G)); pause_();
      if(mode>=1){ for(int i=0;i<n;i++) CK(hipMemRelease(k[i])); pause_(); } for(int i=0;i<n;i++){ H h=mode>=1?mk():k[i]; int x=NE-n+i; e[x]=h; mapc(E,x,h); }
    }
    if(mode==3) for(int i=0;i<n;i++) e[NE-1-i]=k[i];
    flush_(); size_t lo=(NE-n)*G-4096; cp(E+lo,(char*)host+lo,NE*G-lo,hipMemcpyHostToDevice,lo);
    check<<<dim3((NE*W+255)/256),256,0,s>>>((unsigned*)E,NE*W,7,bad); CK(hipStreamSynchronize(s));
    static int BACK=getenv("BACK")?1:0; if(BACK){ static unsigned* gb=(unsigned*)malloc(NE*G); cp(gb,E,NE*G,hipMemcpyDeviceToHost,0); size_t w=0; for(size_t i=0;i<NE*W;i++) w+=gb[i]!=host[i]; unsigned kb=0; CK(hipMemcpy(&kb,bad,4,hipMemcpyDeviceToHost)); if(w){ printf("READBACK wrong round %d (n=%d): %zu words, the kernel saw %u\n",R,n,w,kb); exit(4);} }
    unsigned b=0; CK(hipMemcpy(&b,bad,4,hipMemcpyDeviceToHost)); if(b){ printf("WRONG DATA round %d (n=%d): %u words on the card\n",R,n,b); static unsigned* g=(unsigned*)malloc(NE*G);
      for(int again=0;again<2;again++){ if(again) usleep(300000); cp(g,E,NE*G,hipMemcpyDeviceToHost,0); size_t zero=0,old=0,oth=0; std::vector<int> ch(NE,0); for(size_t i=0;i<NE*W;i++) if(g[i]!=host[i]){ ch[i/W]++; if(!g[i]) zero++; else { bool p=false; for(int r=0;r<=R&&!p;r++) for(int q=0;q<NK&&!p;q++) p= g[i]==(unsigned)(q*W+i%W)*2654435761u+r; if(p) old++; else oth++; } }
        printf("  read back%s: %zu zero, %zu old K/V data, %zu other; chunks:",again?" 300 ms later":"",zero,old,oth); for(int i=0;i<NE;i++) if(ch[i]) printf(" %d(%d%%)",i,(int)(100.0*ch[i]/W)); printf("\n"); }
      exit(3);}
    if(R%(rounds/5)==0){ CK(hipMemGetInfo(&fr,&to)); printf("  round %d: VRAM %+.0f MiB, hip free %.0f MiB\n",R,used()-u0,fr/1048576.0); fflush(stdout);} }
  printf("mode %d ok\n",mode); }
