#include <stdio.h>
#include "protocol.h"
int main(){ char b[4096]; while(fgets(b,sizeof b,stdin)){ size_t n=strlen(b); if(n&&b[n-1]=='\n') n--; ProtoRequest r; const char*e=protoParse(b,n,&r); if(e) printf("ERR,%s\n",e); else printf("OK,%d,%.6f,%.6f\n",r.label,r.p,r.s);} }
