#include <cstddef>
#include <cstring>
#include <memory>
namespace {
using std::size_t;
using V = double __attribute__((vector_size(32)));
struct Row {
    V elements[@SLOTS@];
    V& operator[](size_t i) { return elements[i]; }
    V operator[](size_t i) const { return elements[i]; }
};
using Moments = V[@MOMENTS@];

static V splat(double x) { return V{x,x,x,x}; }
static V load(const double* p) { V x; std::memcpy(&x,p,sizeof(x)); return x; }
static V pair(const double* c, const size_t* ids, size_t i) {
    return V{c[ids[0]+i], c[ids[1]+i], c[ids[2]+i], c[ids[3]+i]};
}

static void prepare(Row& t, const double* c, const size_t* ids, const double* p, const double* pos) {
    const V x = load(pos), y = load(pos+4), z = load(pos+8), d = load(pos+12);
    const double lo = p[0], hi = p[1], rb = p[2], scale = p[3];
    @PREP@
}
