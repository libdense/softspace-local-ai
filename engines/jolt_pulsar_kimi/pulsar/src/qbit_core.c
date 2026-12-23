/* Exact one- or two-register GHZ simulation. Each local state uses
 * complementary strings. The joint state adds one bilinear phase sign.
 * See proofs/lean/model.lean and proofs/lean/link.lean. */
#include "../include/qbit.h"

#define RADIX UINT64_C(1000000000000000)
#define ONE UINT32_C(0x3f800000)
#define SLOTS 254u
#define PAIR_SLOTS 320u
#define PAIR 32u
#define EDGE 16u
#define SIDE (UINT64_C(1)<<50)
#define COUNT_MASK 511u
typedef struct { uint64_t bank, offset; } site;
typedef struct { uint32_t phase, count, bank_xor, offset_xor; } pass_h;
typedef struct { site size; pass_h header; site flips[SLOTS]; } cavity;
/* the integer and particle layouts occupy the same physical bytes.
 * the high uint32 of the first size digit is below 2^18 in integer
 * mode. a pass h particle starts with two normal-shell coordinates. */
typedef struct { uint32_t x,y,z,w; } particle;
static union { cavity flat; particle cells[256]; } slab;
#define state slab.flat
#define MASK28 UINT32_C(0xfffffff)
#define SOFT_SLOTS 125u
_Static_assert(sizeof(slab)==4096 && sizeof(particle)==16,"256 pass h particles");
static int soft(void) { return state.size.bank>RADIX; }

/* jolt pass h 56-bit payload, mode trit, d12 vessel and 17-bit parity.
 * slots 0 and 5 are the outer and child clocks. 1..4 are sizes.
 * two particles per address give a full digit to each, and their trits
 * select the child manifold. arithmetic stays in integer lanes. */
static void encode(unsigned i, uint64_t value, unsigned trit) {
    uint32_t x=(uint32_t)value & 0x7ffffu, y=(uint32_t)(value>>19)&0x7ffffu;
    uint32_t z=(uint32_t)(value>>38)&0x3ffffu;
    uint32_t parity=(x^y^(z<<1)^0x15a5au)&0x1ffffu;
    slab.cells[i]=(particle){ONE|(x<<4),ONE|(y<<4),ONE|(z<<5),
        ONE|(trit<<21)|((i%12u)<<17)|parity};
}
static uint64_t decode(unsigned i) {
    const particle p=slab.cells[i];
    return ((p.x>>4)&0x7ffffu) | ((uint64_t)((p.y>>4)&0x7ffffu)<<19) |
           ((uint64_t)((p.z>>5)&0x3ffffu)<<38);
}
static unsigned control(void) {
    return soft() ? PAIR | ((unsigned)decode(0)&31u) : state.header.phase;
}
static void change(unsigned delta) {
    if (soft()) encode(0,decode(0)^delta,2);
    else state.header.phase ^= delta;
}
_Static_assert(sizeof(pass_h)==16, "four normal-shell lanes");
_Static_assert(sizeof(cavity)==4096, "one page of model state");
_Static_assert(RADIX % 4u == 0, "quarter turns depend only on the low digit");
_Static_assert(RADIX < SIDE, "50 bits per digit");
_Static_assert(101u * PAIR_SLOTS / 8u + 8u == (SLOTS-1u)*sizeof(site), "packed slots");

static int before(site a, site b) {
    return a.bank < b.bank || (a.bank == b.bank && a.offset < b.offset);
}
static int equal(site a, site b) {
    return a.bank == b.bank && a.offset == b.offset;
}
static int size_ok(site n) {
    return n.offset < RADIX && (n.bank || n.offset) &&
           (n.bank < RADIX || (n.bank == RADIX && !n.offset));
}
static int ready(void) { return soft() || state.header.count >= ONE; }
static int paired(void) { return (control() & PAIR) != 0; }
static unsigned phase_of(unsigned side) { return (control() >> (2u*side)) & 3u; }
static unsigned count(void) { return soft() ? ((unsigned)decode(0)>>5)&127u : state.header.count & COUNT_MASK; }
static unsigned left_count(void) { return soft() ? ((unsigned)decode(0)>>12)&127u : (state.header.count >> 9) & COUNT_MASK; }
static site length(unsigned side) {
    if (soft()) return (site){decode(1u+side*2u),decode(2u+side*2u)};
    return side ? state.flips[0] : state.size;
}
static site key(unsigned side, site s) { s.bank |= SIDE*side; return s; }
static int valid(unsigned side, site s) {
    return side <= 1u && s.offset < RADIX && before(s,length(side));
}
static int prefix(unsigned side, site k) {
    return k.offset < RADIX && !before(length(side),k);
}
int q_phase(void) { return ready() && !paired() ? (int)phase_of(0) : Q_INVALID; }
int q_pair_phase(unsigned side) { return paired() && side<=1u ? (int)phase_of(side) : Q_INVALID; }
int q_rank(void) { return paired() ? 1 + !!(control() & EDGE) : Q_INVALID; }
int q_used(void) { return ready() ? (int)count() : Q_INVALID; }
int q_capacity(void) { return soft() ? (int)SOFT_SLOTS : paired() ? (int)PAIR_SLOTS : (int)SLOTS; }
int q_bytes(void) { return (int)sizeof(state); }
const void *q_ptr(void) { return &slab; }

int q_init(uint64_t hi, uint64_t lo, unsigned phase) {
    if (!size_ok((site){hi,lo}) || phase > 3u) return Q_INVALID;
    state.size = (site){hi,lo};
    state.header = (pass_h){ONE | phase, ONE, ONE, ONE};
    for (unsigned i=0; i<SLOTS; ++i) state.flips[i] = (site){0,0};
    return Q_OK;
}
int q_pair_init(uint64_t ah, uint64_t al, uint64_t bh, uint64_t bl, unsigned pa, unsigned pb) {
    site b={bh,bl};
    if (!size_ok(b) || pb>3u || q_init(ah,al,pa)!=Q_OK) return Q_INVALID;
    state.flips[0]=b;
    state.header.phase |= PAIR | (pb<<2);
    return Q_OK;
}

int q_soft_init(uint64_t ah, uint64_t al, uint64_t bh, uint64_t bl, unsigned pa, unsigned pb) {
    if (!size_ok((site){ah,al}) || !size_ok((site){bh,bl}) || pa>3u || pb>3u)
        return Q_INVALID;
    encode(0,pa|(pb<<2),2);
    encode(1,ah,2); encode(2,al,2); encode(3,bh,2); encode(4,bl,2);
    encode(5,0,2);
    for (unsigned i=6;i<256;i++) encode(i,0,0);
    return Q_OK;
}

/* Single mode preserves the original layout. In packed mode the second size
 * occupies slot zero. The remaining 4048 bytes hold 320 sorted 101-bit
 * keys plus eight padding bytes for the last unaligned read. The first
 * 50 bits are offset, then bank, then side. Access bytes explicitly. */
static uint64_t load64(const unsigned char *p) {
    uint64_t v=0;
    for (unsigned j=0;j<8;j++) v |= (uint64_t)p[j] << (8*j);
    return v;
}
static void store64(unsigned char *p, uint64_t v) {
    for (unsigned j=0;j<8;j++) p[j]=(unsigned char)(v >> (8*j));
}
static unsigned char *packed(unsigned i) {
    return (unsigned char *)&state.flips + sizeof(site) + (101u*i)/8u;
}
static site get(unsigned i) {
    if (soft()) {
        unsigned j=6u+2u*i, side=(slab.cells[j].w>>21)&3u;
        return key(side,(site){decode(j),decode(j+1u)});
    }
    if (!paired()) return state.flips[i];
    const unsigned char *p=packed(i);
    const unsigned shift=(101u*i)&7u;
    const uint64_t lo=load64(p)>>shift, hi=load64(p+8);
    return (site){((lo>>50) | (hi<<(14u-shift))) & (2*SIDE-1),lo & (SIDE-1)};
}
static void put(unsigned i, site s) {
    if (soft()) {
        unsigned j=6u+2u*i, side=(unsigned)(s.bank>>50);
        encode(j,s.bank&(SIDE-1),side);
        encode(j+1u,s.offset,side);
        return;
    }
    if (!paired()) { state.flips[i]=s; return; }
    unsigned char *p=packed(i);
    const unsigned shift=(101u*i)&7u;
    const uint64_t keep_low=(UINT64_C(1)<<shift)-1;
    const uint64_t keep_high=UINT64_MAX<<(37u+shift);
    store64(p,(load64(p)&keep_low) | (s.offset<<shift) | (s.bank<<(50u+shift)));
    store64(p+8,(load64(p+8)&keep_high) | (s.bank>>(14u-shift)));
}

/* A sorted set gives canonical inverse bytes and logarithmic prefix rank. */
static unsigned rank_before(site s) {
    unsigned lo=0, hi=count();
    while (lo<hi) {
        unsigned mid=lo+(hi-lo)/2u;
        if (before(get(mid),s)) lo=mid+1u;
        else hi=mid;
    }
    return lo;
}
static unsigned has(site s, unsigned i) {
    return i<count() && equal(get(i),s);
}
static unsigned prefix_flips(unsigned side, site k) {
    return rank_before(key(side,k)) - (side ? left_count() : 0u);
}
static uint32_t fold(uint64_t x) {
    return (uint32_t)((x ^ (x>>23) ^ (x>>46)) & UINT64_C(0x7fffff));
}
static void turn(unsigned side, unsigned t) {
    unsigned p=phase_of(side);
    change((p ^ ((p+t)&3u)) << (2u*side));
}
static int edit(unsigned side, unsigned gate, site at) {
    if (!valid(side,at) || gate>Q_SDG) return Q_INVALID;
    const site s=key(side,at);
    const unsigned i=rank_before(s), b=has(s,i), n=count();
    if (gate==Q_X || gate==Q_Y) {
        if (b) {
            for (unsigned j=i+1u; j<n; ++j) put(j-1u,get(j));
            put(n-1u,(site){0,0});
        } else {
            if (n==(unsigned)q_capacity()) return Q_FULL;
            for (unsigned j=n; j>i; --j) put(j,get(j-1u));
            put(i,s);
        }
        if (soft()) {
            uint64_t step=side ? 32u : 4096u+32u;
            encode(0,b ? decode(0)-step : decode(0)+step,2);
        } else {
            unsigned step=paired() && !side ? 513u : 1u;
            state.header.count = b ? state.header.count-step : state.header.count+step;
            state.header.bank_xor ^= fold(s.bank);
            state.header.offset_xor ^= fold(s.offset);
        }
    }
    if (gate==Q_Y || gate==Q_Z) turn(side,2u);
    if (gate==Q_S) turn(side,b ? 3u : 1u);
    if (gate==Q_SDG) turn(side,b ? 1u : 3u);
    return Q_OK;
}
int q_gate(unsigned gate, uint64_t bank, uint64_t offset) {
    return paired() ? Q_INVALID : edit(0,gate,(site){bank,offset});
}
int q_pair_gate(unsigned side, unsigned gate, uint64_t hi, uint64_t lo) {
    return paired() ? edit(side,gate,(site){hi,lo}) : Q_INVALID;
}

static int bit_at(unsigned side, site at, unsigned branch) {
    if (!valid(side,at) || branch>1u) return Q_INVALID;
    site s=key(side,at);
    return (int)(has(s,rank_before(s)) ^ branch);
}
int q_bit(uint64_t bank, uint64_t offset, unsigned branch) {
    return paired() ? Q_INVALID : bit_at(0,(site){bank,offset},branch);
}
int q_pair_bit(unsigned side, uint64_t hi, uint64_t lo, unsigned branch) {
    return paired() ? bit_at(side,(site){hi,lo},branch) : Q_INVALID;
}
int q_same(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    int x=q_bit(a,b,0), y=q_bit(c,d,0);
    return x<0 || y<0 ? Q_INVALID : x==y;
}
static int local_cz(unsigned side, site u, site v) {
    int x=bit_at(side,u,0), y=bit_at(side,v,0);
    if (x<0 || y<0 || equal(u,v)) return Q_INVALID;
    if (x==y) turn(side,2u);
    return Q_OK;
}
int q_cz(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    return paired() ? Q_INVALID : local_cz(0,(site){a,b},(site){c,d});
}
int q_pair_cz(unsigned side, uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    return paired() ? local_cz(side,(site){a,b},(site){c,d}) : Q_INVALID;
}

/* Each branch pair (r,s) gains a sign from the product
 * (a xor k*r)(b xor l*s) over GF(2). Drop only the shared sign a*b.
 * a,b are mask parities and k,l are length parities. */
static int couple(unsigned a, unsigned b, unsigned k, unsigned l) {
    turn(0,2u*(k&b));
    turn(1,2u*(l&a));
    change(EDGE*(k&l));
    return Q_OK;
}
int q_link(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    int x=q_pair_bit(0,a,b,0), y=q_pair_bit(1,c,d,0);
    if (x<0 || y<0) return Q_INVALID;
    return couple((unsigned)x,(unsigned)y,1,1);
}
int q_mesh(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    site u={a,b}, v={c,d};
    if (!paired() || !prefix(0,u) || !prefix(1,v)) return Q_INVALID;
    return couple(prefix_flips(0,u),prefix_flips(1,v),b&1u,d&1u);
}

static unsigned project(unsigned side, site k) {
    return (phase_of(side)+2u*prefix_flips(side,k)+4u-(unsigned)(k.offset&3u))&3u;
}
static int real_part(unsigned x) { return x==0 ? 1 : (x==2 ? -1 : 0); }
static int imag_part(unsigned x) { return x==1 ? 1 : (x==3 ? -1 : 0); }
int q_even(uint64_t hi, uint64_t lo) {
    const site k={hi,lo};
    if (!ready() || paired() || !prefix(0,k)) return Q_INVALID;
    return 1+real_part(project(0,k));
}
int q_joint(uint64_t a, uint64_t b, uint64_t c, uint64_t d, unsigned outcome) {
    site u={a,b}, v={c,d};
    if (!paired() || !prefix(0,u) || !prefix(1,v) || outcome>3u) return Q_INVALID;
    unsigned x=project(0,u) ^ (outcome&2u);
    unsigned y=project(1,v) ^ ((outcome&1u)<<1);
    if (control() & EDGE) return 1+imag_part(x)*imag_part(y);
    return (1+real_part(x))*(1+real_part(y));
}

/* Nested transport. Time is signed modulo 2^28. The child periods and
 * the period of their composition with the cross gate divide four.
 * Negative steps therefore use the same residue law as positive ones. */
int q_clock(unsigned which) {
    if (!soft() || which>2u) return INT32_MIN;
    uint64_t both=decode(which==2u ? 0u : 5u);
    int value=(int)((both>>(which ? 28u : 0u))&MASK28);
    return value>=134217728 ? value-268435456 : value;
}
int q_drive(unsigned which, int32_t steps) {
    if (!soft() || which>2u) return Q_INVALID;
    site last=length(1);
    if (!last.offset) { --last.bank; last.offset=RADIX; }
    --last.offset;
    unsigned dt=(uint32_t)steps;
    for (unsigned i=0;i<(dt&3u);i++) {
        if (which!=1u) edit(0,Q_S,(site){0,0});
        if (which!=0u) edit(1,Q_SDG,last);
        if (which==2u) q_link(0,0,last.bank,last.offset);
    }
    uint64_t a=((uint32_t)q_clock(0)+(which!=1u ? dt : 0u))&MASK28;
    uint64_t b=((uint32_t)q_clock(1)+(which!=0u ? dt : 0u))&MASK28;
    encode(5,a|(b<<28),2);
    if (which==2u) {
        uint64_t t=((uint32_t)q_clock(2)+dt)&MASK28;
        encode(0,(decode(0)&MASK28)|(t<<28),2);
    }
    return Q_OK;
}
