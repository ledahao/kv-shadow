// Exact v2 JSON chain for non-negative token IDs. Uses system OpenSSL 3 EVP.
#include <array>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
extern "C" {
struct evp_md_ctx_st;
struct evp_md_st;
evp_md_ctx_st* EVP_MD_CTX_new();
void EVP_MD_CTX_free(evp_md_ctx_st*);
const evp_md_st* EVP_sha256();
int EVP_DigestInit_ex(evp_md_ctx_st*,const evp_md_st*,void*);
int EVP_DigestUpdate(evp_md_ctx_st*,const void*,size_t);
int EVP_DigestFinal_ex(evp_md_ctx_st*,unsigned char*,unsigned int*);
}
using Table=std::unordered_map<std::string,double>;
extern "C" Table* build(const char* hashes,const double* expiry,size_t n) noexcept {
    try {
        auto t=std::make_unique<Table>();
        t->reserve(n);
        for(size_t i=0;i<n;i++) t->emplace(std::string(hashes+i*32,32),expiry[i]);
        return t.release();
    } catch(...) { return nullptr; }
}
extern "C" void release(Table* t){ delete t; }
extern "C" int lookup(Table* t,const char* scope,size_t len,const uint32_t* ids,
                      int count,int size,int skip,double now) noexcept {
    try {
        std::unique_ptr<evp_md_ctx_st,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
        if(!ctx || size<=0 || size>256) return -1;
        std::string digest(32,0);
        std::vector<char> buf(len+size*11+64);
        std::memcpy(buf.data(),scope,len);
        auto md=EVP_sha256();
        for(int offset=0;offset<count;offset+=size){
            char* out=buf.data()+len;
            *out++='[';
            for(int j=0;j<size;j++){
                if(j) *out++=',';
                out=std::to_chars(out,out+10,ids[offset+j]).ptr;
            }
            *out++=']';
            if(EVP_DigestInit_ex(ctx.get(),md,nullptr)!=1 ||
               EVP_DigestUpdate(ctx.get(),buf.data(),out-buf.data())!=1 ||
               EVP_DigestFinal_ex(ctx.get(),reinterpret_cast<unsigned char*>(digest.data()),nullptr)!=1)
                return -1;
            if(offset>=skip){
                auto it=t->find(digest);
                if(it==t->end() || it->second<=now) return offset-skip;
            }
            len=32;
            std::memcpy(buf.data(),digest.data(),32);
        }
        return count-skip;
    } catch(...) {return -1;}
}
