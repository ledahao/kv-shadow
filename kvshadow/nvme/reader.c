#define _GNU_SOURCE
#include <unistd.h>
#include <pthread.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <stdatomic.h>
#include <limits.h>
/* Linux OpenSSL 3 one-shot ABI. No development headers required on runtime images. */
extern unsigned char *SHA256(const unsigned char *data, size_t len, unsigned char *out);

typedef struct {
    uint64_t slot, target;
    unsigned char digest[32];
} row;
typedef struct {
    int fd;
    unsigned char *dst;
    const row *rows;
    size_t n, stride, payload;
    atomic_size_t cursor;
    atomic_int error;
} batch;

static void *worker(void *arg) {
    batch *b = arg;
    const size_t tile=b->stride>(2u<<20)?1:(2u<<20)/b->stride;
    unsigned char *buf=NULL;
    if(posix_memalign((void **)&buf,4096,b->stride*tile)) {
        atomic_store(&b->error,-1);
        return NULL;
    }
    while (!atomic_load(&b->error)) {
        size_t i=atomic_fetch_add(&b->cursor,tile);
        if(i>=b->n)break;
        size_t end=i+tile < b->n ? i+tile : b->n;
        while(i<end) {
            size_t j=i+1;
            while(j<end && b->rows[j].slot==b->rows[j-1].slot+1)++j;
            ssize_t need=(ssize_t)((j-i)*b->stride),got;
            do {
                got=pread(b->fd,buf,(size_t)need,(off_t)(b->rows[i].slot*b->stride));
            } while(got<0 && errno==EINTR);
            if(got!=need) {
                atomic_store(&b->error,-1);
                goto out;
            }
            for(size_t k=i;k<j;++k){
                const row *r=b->rows+k;
                unsigned char hash[32];
                unsigned char *src=buf+(k-i)*b->stride;
                if(!SHA256(src,b->payload,hash)||memcmp(hash,r->digest,32)){
                    atomic_store(&b->error,(int)k+1);
                    goto out;
                }
                memcpy(b->dst+r->target*b->payload,src,b->payload);
            }
            i=j;
        }
    }
out:
    free(buf);
    return NULL;
}

/* The caller validates unique destinations and holds the arena lock until join. */
int read_kv(int fd, unsigned char *dst, size_t bytes, const row *rows, size_t n,
            size_t stride, size_t capacity, size_t payload, size_t threads) {
    if (!n||n>4096||!dst||!rows||!payload||payload>stride||stride%4096||threads<1||threads>4||!capacity||capacity>INT64_MAX/stride)return -1;
    for(size_t i=0;i<n;i++)
        if(rows[i].target>=bytes/payload||rows[i].slot>=capacity)return -1;
    batch b={fd,dst,rows,n,stride,payload,0,0};
    pthread_t ids[3];
    size_t created=0;
    while(created+1<threads && n*stride>(4u<<20)*(created+1) && !pthread_create(ids+created,NULL,worker,&b))created++;
    worker(&b);
    for(size_t i=0;i<created;i++)pthread_join(ids[i],NULL);
    return atomic_load(&b.error);
}
