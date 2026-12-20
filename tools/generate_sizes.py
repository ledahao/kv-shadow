"""Generate a CPU capacity calculator from an unpatched, trusted dsgb10 checkout."""

import re
from pathlib import Path

s = Path("engine/model/prefill.cu").read_text().splitlines()
code = [
    '#include "model/prefill.h"',
    "#include <iostream>",
    "using namespace model; using namespace model::detail;",
    "int main(){",
    "size_t u=kLayers*(kRingKvBytes+kRingScBytes);",
    "for(int l:{2,8,14,20}){KvSrc k{}; k.cap=131072/ratio_of(l)+64;u+=k.ckv_stride()+k.csc_stride()+k.ik_stride()+k.iksc_stride()+8*k.kCarryStride;}",
    'std::cout<<u<<"\\n";',
    "for(int M:{8192,4096,2048,1024,512,256,128}){size_t total=0;const int Q=q_rows(M),M4=4*Q,kstride=1048576;const size_t seg=(size_t)M*kEngramCols*kEngramRow;",
]
if "p.x =" not in "".join(s[52:58]) or "p.e_part =" not in s[128]:
    raise ValueError("Unexpected engine revision; review buffer definitions")
for line in s[52:129]:
    m = re.search(r"dalloc<(\w+)>\((.*)\);", line)
    if not m or "mf)" in line or "moe_ws" in line:
        continue
    t, e = m.groups()
    code.append(
        "total+=sizeof(" + t + ")*(" + e + ")" + ("*kIdxSlots" if "auto& t" in line else "") + ";"
    )
k = Path("engine/kernels/prefill.cu").read_text()
code.insert(
    3,
    "constexpr int kDimP=5120,kInterP=576,kTileRows=64,kKB2P=18,kColBlocks=40,kGroupRows=64;\n"
    + k[k.index("size_t align256(size_t") : k.index("PrefillTuning g_tune;")],
)
code.append(
    "total+=carve(nullptr,M,kExperts).bytes;int mf=M;while(mf>1 && (size_t)mf*kTopK*832>(12u<<20))--mf;total+=sizeof(float)*5ull*q_rows(mf)*kDim;"
)
code.append(
    'size_t q=size_t(M)*kQ*2, e=kRanks*seg,w=carve(nullptr,M,kExperts).bytes,orig=q*2+e+w+288ull*1024*1024; for(int b:{16,32}){size_t arena=std::max({q+std::max(q,2*std::max(size_t(b)*kstride,size_t(Q)*kPoolBlocks*8)+size_t(b)*kstride/4),w,e}); std::cout<<b<<" "<<(total-orig+arena)<<" ";}std::cout<<M<<" "<<total<<"\\n";}}'
)
Path("calc.cpp").write_text("\n".join(code))
