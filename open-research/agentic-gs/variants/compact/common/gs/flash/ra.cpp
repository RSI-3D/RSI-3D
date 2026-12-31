// Rotation averaging. Residuals live in the world frame, so each IRLS step is one scalar-weighted graph
// Laplacian with 3 right-hand sides: a sparse CPU factorization with shared symbolic analysis.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>
typedef double D;
static void mul(const D *a, const D *b, D *c) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      c[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
}
static void tmul(const D *a, const D *b, D *c) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      c[i * 3 + j] = a[i] * b[j] + a[3 + i] * b[3 + j] + a[6 + i] * b[6 + j];
}
static void logm(const D *R, D *w) {
  D v[3] = {R[7] - R[5], R[2] - R[6], R[3] - R[1]}, s = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) / 2,
    c = (R[0] + R[4] + R[8] - 1) / 2, t = std::atan2(s, c);
  if (s < 1e-6 && c < 0) {
    int k = R[0] > R[4] ? (R[0] > R[8] ? 0 : 2) : (R[4] > R[8] ? 1 : 2);
    D a[3];
    for (int i = 0; i < 3; i++)
      a[i] = R[k * 3 + i] + (i == k);
    D n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
    for (int i = 0; i < 3; i++)
      w[i] = M_PI * a[i] / n;
    return;
  }
  D k = s < 1e-9 ? .5 : t / (2 * s);
  for (int i = 0; i < 3; i++)
    w[i] = k * v[i];
}
static void expm(const D *w, D *R) {
  D t2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2], t = std::sqrt(t2), A = t < 1e-6 ? 1 : std::sin(t) / t,
    B = t < 1e-6 ? .5 : (1 - std::cos(t)) / t2;
  D x = w[0], y = w[1], z = w[2];
  D r[9] = {1 - B * (y * y + z * z), B * x * y - A * z,       B * x * z + A * y,
            B * x * y + A * z,       1 - B * (x * x + z * z), B * y * z - A * x,
            B * x * z - A * y,       B * y * z + A * x,       1 - B * (x * x + y * y)};
  memcpy(R, r, sizeof r);
}
// Symbolic minimum-degree elimination for camera Laplacians. The weights
// change with IRLS, but the sparsity pattern is shared across iterations.
struct SparseGraph {
  int n;
  std::vector<int> perm, offsets, rows;
  SparseGraph(int views, const std::vector<int>& id, const std::vector<int>& edges,
              const int *pairs): n(views),perm(n),offsets(n+1) {
    const int words=(n+63)/64;
    using Word=unsigned long long;
    std::vector<Word> links(n*words);
    auto row=[&](int i){return links.data()+words*i;};
    for(int p:edges) {
      int i=id[pairs[2*p]],j=id[pairs[2*p+1]];
      if (i==j || i<0 || j<0)continue;
      row(i)[j/64]|=1ull<<(j%64);
      row(j)[i/64]|=1ull<<(i%64);
    }
    std::vector<int> degree(n);
    auto size=[&](int i){
      int d=0;
      for(int k=0;k<words;k++) d+=__builtin_popcountll(row(i)[k]);
      return d;
    };
    for(int i=0;i<n;i++)degree[i]=size(i);
    for(int step=0;step<n;step++){
      int i=int(std::min_element(degree.begin(),degree.end())-degree.begin());
      degree[i]=n+1;
      perm[i]=step;
      for(int k=0;k<words;k++)for(Word z=row(i)[k];z;z&=z-1){
        int j=64*k+__builtin_ctzll(z);
        rows.push_back(j);
        for(int w=0;w<words;w++)row(j)[w]|=row(i)[w];
        row(j)[i/64]&=~(1ull<<(i%64));
        row(j)[j/64]&=~(1ull<<(j%64));
        degree[j]=size(j);
      }
      offsets[step+1]=int(rows.size());
    }
    for(int& j:rows)j=perm[j];
    for(int i=0;i<n;i++)std::sort(rows.begin()+offsets[i],rows.begin()+offsets[i+1]);
  }
  bool solve(std::vector<D>& matrix,std::vector<D>& rhs)const{
    std::vector<D> v(n);
    D *a=matrix.data(), *b=rhs.data();
    for(int j=0;j<n;j++){
      D& diag=a[j*n+j];
      if(!(diag>0.))return false;
      diag=1./std::sqrt(diag);
      for(int k=0;k<3;k++)b[3*j+k]*=diag;
      int begin=offsets[j], end=offsets[j+1];
      for(int t=begin;t<end;t++){
        int i=rows[t];
        D* r=a+i*n;
        D coeff=(r[j]*=diag);
        v[t-begin]=coeff;
        for(int k=0;k<3;k++)b[3*i+k]-=coeff*b[3*j+k];
        for(int u=begin;u<=t;u++)r[rows[u]]-=coeff*v[u-begin];
      }
    }
    for(int j=n-1;j>=0;j--){
      D x=b[j*3],y=b[j*3+1],z=b[j*3+2];
      for(int t=offsets[j];t<offsets[j+1];t++){
        int i=rows[t];
        D coeff=a[i*n+j];
        x-=coeff*b[3*i];
        y-=coeff*b[3*i+1];
        z-=coeff*b[3*i+2];
      }
      D d=a[j*n+j];
      b[3*j]=x*d;
      b[3*j+1]=y*d;
      b[3*j+2]=z*d;
    }
    return true;
  }
};
// pairs: P x 2, Rel: P x 9 (X2 = R X1), w: P base weight (0 = ignore). R: N x 9 out. reg: N out. err: P out (deg).
// returns #registered
extern "C" __attribute__((visibility("default"))) int fs_rotavg(int N, int P, const int *pairs, const float *Rel,
                                                                const float *w, float *Rout, unsigned char *reg,
                                                                float *err, float sigmaDeg, int l1, int gm) {
  std::vector<int> o;
  for (int p = 0; p < P; p++)
    if (w[p] > 0)
      o.push_back(p);
  std::sort(o.begin(), o.end(), [&](int a, int b) { return w[a] > w[b]; });
  std::vector<int> uf(N), sz(N, 1);
  std::iota(uf.begin(), uf.end(), 0);
  auto find = [&](int x) {
    while (uf[x] != x)
      x = uf[x] = uf[uf[x]];
    return x;
  };
  std::vector<std::vector<std::pair<int, int>>> adj(N); // max spanning forest
  for (int p : o) {
    int a = pairs[2 * p], b = pairs[2 * p + 1], x = find(a), y = find(b);
    if (x == y)
      continue;
    uf[x] = y;
    sz[y] += sz[x];
    adj[a].push_back({b, p});
    adj[b].push_back({a, p});
  }
  int rt = 0;
  for (int i = 0; i < N; i++)
    if (find(i) == i && sz[i] > sz[rt])
      rt = i;
    else if (find(rt) != rt)
      rt = find(rt);
  std::vector<D> R(N * 9, 0.), Rl(P * 9);
  for (int i = 0; i < P * 9; i++)
    Rl[i] = Rel[i];
  std::vector<int> id(N, -1), st;
  int n = 0;
  int s0 = rt;
  for (int i = 0; i < N; i++)
    if (find(i) == rt && adj[i].size() > adj[s0].size())
      s0 = i;
  for (int k = 0; k < 3; k++)
    R[s0 * 9 + k * 4] = 1;
  id[s0] = n++;
  st.push_back(s0);
  for (size_t h = 0; h < st.size(); h++) {
    int a = st[h];
    for (auto &e : adj[a])
      if (id[e.first] < 0) {
        int b = e.first, p = e.second;
        if (pairs[2 * p] == a)
          mul(&Rl[p * 9], &R[a * 9], &R[b * 9]);
        else
          tmul(&Rl[p * 9], &R[a * 9], &R[b * 9]);
        id[b] = n++;
        st.push_back(b);
      }
  }
  std::vector<int> ed;
  for (int p : o)
    if (id[pairs[2 * p]] >= 0)
      ed.push_back(p);
  std::sort(ed.begin(), ed.end());
  SparseGraph graph(n,id,ed,pairs);
  for(int& index:id)if(index>=0)index=graph.perm[index];
  std::vector<D> r(ed.size() * 3), A((size_t)n * n), b(n * 3);
  const D sg = sigmaDeg * M_PI / 180;
  auto resid = [&]() {
    for (size_t e = 0; e < ed.size(); e++) {
      int p = ed[e];
      D t[9], u[9];
      mul(&Rl[p * 9], &R[pairs[2 * p] * 9], t);
      tmul(&R[pairs[2 * p + 1] * 9], t, u);
      logm(u, &r[e * 3]);
    }
  };
  resid();
  for (int it = 0; it < l1 + gm; it++) {
    std::fill(A.begin(), A.end(), 0.);
    std::fill(b.begin(), b.end(), 0.);
    for (size_t e = 0; e < ed.size(); e++) {
      D q = r[e * 3] * r[e * 3] + r[e * 3 + 1] * r[e * 3 + 1] + r[e * 3 + 2] * r[e * 3 + 2];
      D u = it < l1 ? 1 / std::sqrt(q + 1e-6) : sg * sg * sg * sg / ((q + sg * sg) * (q + sg * sg)) * 100;
      u *= w[ed[e]];
      int i = id[pairs[2 * ed[e]]], j = id[pairs[2 * ed[e] + 1]];
      A[(size_t)i * n + i] += u;
      A[(size_t)j * n + j] += u;
      A[(size_t)std::max(i, j) * n + std::min(i, j)] -= u;
      for (int k = 0; k < 3; k++) {
        b[j * 3 + k] += u * r[e * 3 + k];
        b[i * 3 + k] -= u * r[e * 3 + k];
      }
    }
    D tr = 0;
    for (int i = 0; i < n; i++)
      tr += A[(size_t)i * n + i];
    for (int i = 0; i < n; i++)
      A[(size_t)i * n + i] += 1e-9 * tr / n;
    A[id[s0]*(n+1)] *= 2;
    if (!graph.solve(A,b))break;
    D mx = 0;
    for (int i = 0; i < N; i++)
      if (id[i] >= 0) {
        D E[9], t[9];
        expm(&b[id[i] * 3], E);
        mul(&R[i * 9], E, t);
        memcpy(&R[i * 9], t, sizeof t);
        for (int k = 0; k < 3; k++)
          mx += std::fabs(b[id[i] * 3 + k]);
      }
    resid();
    if (mx / n < 2e-5) {
      if (it < l1)
        it = l1 - 1;
      else
        break;
    }
  }
  for (int p = 0; p < P; p++)
    err[p] = 1e3f;
  for (size_t e = 0; e < ed.size(); e++)
    err[ed[e]] = (float)(std::sqrt(r[e * 3] * r[e * 3] + r[e * 3 + 1] * r[e * 3 + 1] + r[e * 3 + 2] * r[e * 3 + 2]) *
                         180 / M_PI);
  for (int i = 0; i < N; i++) {
    reg[i] = id[i] >= 0;
    for (int k = 0; k < 9; k++)
      Rout[i * 9 + k] = id[i] >= 0 ? (float)R[i * 9 + k] : (k % 4 == 0);
  }
  return n;
}
