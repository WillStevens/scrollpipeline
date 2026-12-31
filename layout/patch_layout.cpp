// patch_layout.cpp   (version 2)
//
// Lays out a network of surface patches in 2D so that the "stress" of the
// pairwise alignments is minimised, while never placing two patches closer
// together in 2D than they are in the 3D volume.
//
// ---------------------------------------------------------------------------
// Input 1: alignment file (whitespace separated), one row per relationship
//
//     <patch1> <radius1> <patch2> a b c d e f
//
//   The 2x3 affine [a b c; d e f] relates the two patches:
//
//       pose(patch1) = pose(patch2) o T
//       theta1 = theta2 + angle(T),   p1 = p2 + R(theta2) * (c, f)
//
//   The first row is the reference patch (patch2 == -1, identity).  It is
//   held fixed at x = 0, y = 0, orientation = 0.  If the 2x2 part is not a
//   pure rotation, the nearest rotation is used: atan2(d - b, a + e).
//
// Input 2: CSV of 3D patch centres:   <patch>,vx,vy,vz
//   (header / unparsable lines skipped).  Pass "-" for no 3D constraints.
//
// Output: one row per patch   <patch> x y orientation   (radians, [-pi, pi)).
//
// ---------------------------------------------------------------------------
// Method: SE(2) pose-graph optimisation with pairwise minimum-distance
// inequality constraints, solved by an augmented Lagrangian method with a
// Levenberg-Marquardt inner solver.
//
//   Springs.  For an edge (i, j, T):
//     translation:  e_t = p_i - p_j - R(theta_j) t
//     rotation:     e_r = rot_weight * radius_i * wrap(theta_i - theta_j - alpha)
//   Each spring goes through a robust loss rho(|e|).  The default is a Cauchy
//   loss whose scale is estimated from the data, so that grossly wrong
//   alignments (e.g. a patch matched to the wrong sheet) stop pulling instead
//   of folding the layout.  "--robust none" gives pure quadratic springs.
//
//   3D constraint: |p_i - p_j| >= scale3d * |v_i - v_j| for every pair.
//
//   Pipeline
//     1. Robust linear initialisation (in the spirit of LAGO):
//        a) orientations: spanning-tree guess, then iteratively reweighted
//           least squares over ALL alignments (weighted graph Laplacian);
//        b) positions with orientations fixed: the problem is linear, solved
//           the same way.  Errors are averaged over every loop in the graph
//           instead of being accumulated along tree branches.
//     2. Levenberg-Marquardt on the full nonlinear problem (springs only).
//     0. Alignments that claim two patches are closer than they are in 3D
//        (typically matches to a neighbouring sheet) are rejected up front.
//     3. Augmented Lagrangian rounds adding the 3D constraints, with a capped
//        active set so memory stays bounded.
//     4. A final projection pass pushes apart any pair still (very slightly)
//        overlapping, so the 3D rule holds exactly for every pair.
//
//   LM steps are solved exactly with a sparse LDL^T factorisation (nested-
//   dissection ordering); if that factor would be too large, it is used as
//   a preconditioner for conjugate gradients instead.
//
// Build:   g++ -O3 -std=c++17 -fopenmp patch_layout.cpp -o patch_layout
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

const double PI = 3.14159265358979323846;

double wrapAngle(double a) {
    a = std::fmod(a + PI, 2.0 * PI);
    if (a < 0) a += 2.0 * PI;
    return a - PI;
}

struct Pose { double x = 0, y = 0, th = 0; };

struct Edge {
    int i, j;               // pose_i = pose_j o T
    double tx, ty, alpha;
    double radius;
    long long id1, id2;
};

struct Pair { int a, b; double target; double lambda; };

enum class Robust { None, Huber, Cauchy };

struct Options {
    double rotWeight = 1.0;
    bool useRadius = true;
    Robust robust = Robust::Cauchy;
    double robustScale = 0.0;   // 0 = estimate from the data
    double scale3d = 1.0;
    double tol3d = 0.0;      // allow 2D distance down to d3 - tol3d
    double slack = 1e-3;
    double margin = 0.02;
    long long maxActive = 5000000;
    int maxOuter = 100;
    int maxLM = 200;
    int cgIters = 10000;
    double rho0 = 10.0;
    double rhoMax = 1000.0;     // cap on the penalty weight (springs have weight 1)
    double reject3d = 0.0;
    bool directSolver = true;
    long long maxFactor = 60000000;    // entries in the sparse factor (~0.75 GB)      // 0 = automatic tolerance, <0 = off
    std::string residualFile;
    std::string initFile;       // optional: write layout before 3D constraints
    bool verbose = true;
};

double robustCost(Robust kind, double k, double s, double& w) {
    if (kind == Robust::None || k <= 0.0) { w = 1.0; return 0.5 * s * s; }
    if (kind == Robust::Huber) {
        if (s <= k) { w = 1.0; return 0.5 * s * s; }
        w = k / s; return k * s - 0.5 * k * k;
    }
    const double q = (s / k) * (s / k);   // Cauchy
    w = 1.0 / (1.0 + q);
    return 0.5 * k * k * std::log1p(q);
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    return v[m];
}

struct Term {
    int n[2];
    int dim;
    int hinge;              // 1 for a 3D-constraint term
    double r[2];
    double J[2][2][3];
    double w;
};

// ---------------------------------------------------------------------------

struct Problem {
    const Options& opt;
    int N = 0;
    std::vector<Edge> edges;
    std::vector<char> fixed;
    const std::vector<Pair>* pairs = nullptr;
    double rho = 0.0;
    double k = 0.0;            // robust scale actually used (length units)

    explicit Problem(const Options& o) : opt(o) {}

    double rotW(const Edge& e) const {
        return opt.rotWeight * (opt.useRadius ? e.radius : 1.0);
    }

    void edgeResiduals(const Edge& e, const std::vector<Pose>& P,
                       double et[2], double& er) const {
        const Pose& pi = P[e.i];
        const Pose& pj = P[e.j];
        const double c = std::cos(pj.th), s = std::sin(pj.th);
        et[0] = pi.x - pj.x - (c * e.tx - s * e.ty);
        et[1] = pi.y - pj.y - (s * e.tx + c * e.ty);
        er = rotW(e) * wrapAngle(pi.th - pj.th - e.alpha);
    }

    double springCost(const std::vector<Pose>& P) const {
        double F = 0.0;
        #pragma omp parallel for reduction(+:F) schedule(static)
        for (long long q = 0; q < (long long)edges.size(); ++q) {
            double et[2], er, w;
            edgeResiduals(edges[q], P, et, er);
            F += robustCost(opt.robust, k, std::hypot(et[0], et[1]), w);
            F += robustCost(opt.robust, k, std::fabs(er), w);
        }
        return F;
    }

    double cost(const std::vector<Pose>& P, std::vector<Term>* terms) const {
        double F = 0.0;
        if (!terms) {
            F = springCost(P);
            if (pairs && rho > 0.0) {
                const long long M = (long long)pairs->size();
                double H = 0.0;
                #pragma omp parallel for reduction(+:H) schedule(static)
                for (long long q = 0; q < M; ++q) {
                    const Pair& p = (*pairs)[q];
                    const double d = std::hypot(P[p.a].x - P[p.b].x, P[p.a].y - P[p.b].y);
                    const double v = p.target - d + p.lambda / rho;
                    if (v > 0.0) H += 0.5 * rho * v * v;
                }
                F += H;
            }
            return F;
        }
        terms->clear();
        auto nodeOf = [&](int n) { return fixed[n] ? -1 : n; };
        for (const Edge& e : edges) {
            double et[2], er, w;
            edgeResiduals(e, P, et, er);
            F += robustCost(opt.robust, k, std::hypot(et[0], et[1]), w);
            {
                Term t{};
                t.n[0] = nodeOf(e.i); t.n[1] = nodeOf(e.j);
                t.dim = 2; t.r[0] = et[0]; t.r[1] = et[1]; t.w = w;
                const double c = std::cos(P[e.j].th), s = std::sin(P[e.j].th);
                const double dRx = -s * e.tx - c * e.ty;
                const double dRy =  c * e.tx - s * e.ty;
                t.J[0][0][0] = 1;  t.J[0][1][1] = 1;
                t.J[1][0][0] = -1; t.J[1][0][2] = -dRx;
                t.J[1][1][1] = -1; t.J[1][1][2] = -dRy;
                terms->push_back(t);
            }
            F += robustCost(opt.robust, k, std::fabs(er), w);
            {
                const double rw = rotW(e);
                Term t{};
                t.n[0] = nodeOf(e.i); t.n[1] = nodeOf(e.j);
                t.dim = 1; t.r[0] = er; t.w = w;
                t.J[0][0][2] = rw;
                t.J[1][0][2] = -rw;
                terms->push_back(t);
            }
        }
        if (pairs && rho > 0.0) {
            for (const Pair& q : *pairs) {
                const double dx = P[q.a].x - P[q.b].x, dy = P[q.a].y - P[q.b].y;
                const double d = std::hypot(dx, dy);
                const double v = q.target - d + q.lambda / rho;
                if (v <= 0.0) continue;
                F += 0.5 * rho * v * v;
                double ux = 1.0, uy = 0.0;
                if (d > 1e-12) { ux = dx / d; uy = dy / d; }
                Term t{};
                t.n[0] = nodeOf(q.a); t.n[1] = nodeOf(q.b);
                t.dim = 1; t.r[0] = v; t.w = rho; t.hinge = 1;
                t.J[0][0][0] = -ux; t.J[0][0][1] = -uy;
                t.J[1][0][0] =  ux; t.J[1][0][1] =  uy;
                terms->push_back(t);
            }
        }
        return F;
    }
};

// y = (J^T W J + D) x, matrix free, parallel with per-thread buffers
void applyH(const std::vector<Term>& T, const std::vector<double>& D,
            const std::vector<double>& x, std::vector<double>& y,
            std::vector<std::vector<double>>& bufs) {
    const long long nT = (long long)T.size();
    const long long S = (long long)y.size();
    #pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        #pragma omp single
        bufs.resize(omp_get_num_threads());
#else
        bufs.resize(1);
#endif
        std::vector<double>& yl = bufs[tid];
        yl.assign(S, 0.0);
        #pragma omp for schedule(static)
        for (long long q = 0; q < nT; ++q) {
            const Term& t = T[q];
            double z[2] = {0.0, 0.0};
            for (int k = 0; k < 2; ++k) {
                const int n = t.n[k];
                if (n < 0) continue;
                for (int r = 0; r < t.dim; ++r)
                    for (int c = 0; c < 3; ++c) z[r] += t.J[k][r][c] * x[3 * n + c];
            }
            for (int k = 0; k < 2; ++k) {
                const int n = t.n[k];
                if (n < 0) continue;
                for (int c = 0; c < 3; ++c) {
                    double acc = 0.0;
                    for (int r = 0; r < t.dim; ++r) acc += t.J[k][r][c] * z[r];
                    yl[3 * n + c] += t.w * acc;
                }
            }
        }
        const int nb = (int)bufs.size();
        #pragma omp for schedule(static)
        for (long long i = 0; i < S; ++i) {
            double s = D[i] * x[i];
            for (int b = 0; b < nb; ++b) s += bufs[b][i];
            y[i] = s;
        }
    }
}

bool invert3(const double m[9], double out[9]) {
    const double a = m[0], b = m[1], c = m[2], d = m[3], e = m[4], f = m[5],
                 g = m[6], h = m[7], k = m[8];
    const double A = e * k - f * h, B = -(d * k - f * g), C = d * h - e * g;
    const double det = a * A + b * B + c * C;
    if (!(std::fabs(det) > 1e-300)) return false;
    const double id = 1.0 / det;
    out[0] = A * id; out[1] = -(b * k - c * h) * id; out[2] = (b * f - c * e) * id;
    out[3] = B * id; out[4] = (a * k - c * g) * id;  out[5] = -(a * f - c * d) * id;
    out[6] = C * id; out[7] = -(a * h - b * g) * id; out[8] = (a * e - b * d) * id;
    return true;
}

// ---------------------------------------------------------------------------
// Sparse direct solver for the LM normal equations (3x3 blocks per patch).
//
// Ordering: nested dissection by recursive coordinate bisection of the
// current patch positions (the alignment graph is close to planar, so this
// keeps the Cholesky factor sparse: roughly O(N log N) fill).
// Factorisation: sparse LDL^T, following T. A. Davis' "LDL" algorithm
// (elimination tree + up-looking numeric factorisation).

struct SparseLDL {
    int N = 0, n3 = 0;
    std::vector<int> pos, nbStart, nb;           // permuted node adjacency (incl. self)
    std::vector<int> Ap, Ai, Lp, Parent, Lnz, Li, Flag, Pattern;
    std::vector<double> Ax, Lx, Dg, Y;

    void ndOrder(const std::vector<int>& aS, const std::vector<int>& aj,
                 const std::vector<Pose>& P, std::vector<int>& order) {
        std::vector<int> stamp(N, 0);
        int counter = 0;
        std::vector<int> all(N);
        for (int n = 0; n < N; ++n) all[n] = n;
        order.clear();
        order.reserve(N);
        std::function<void(std::vector<int>&)> rec = [&](std::vector<int>& nodes) {
            if (nodes.size() <= 64) { order.insert(order.end(), nodes.begin(), nodes.end()); return; }
            double mnx = 1e300, mxx = -1e300, mny = 1e300, mxy = -1e300;
            for (int n : nodes) {
                mnx = std::min(mnx, P[n].x); mxx = std::max(mxx, P[n].x);
                mny = std::min(mny, P[n].y); mxy = std::max(mxy, P[n].y);
            }
            const bool ax = (mxx - mnx) >= (mxy - mny);
            const size_t mid = nodes.size() / 2;
            std::nth_element(nodes.begin(), nodes.begin() + mid, nodes.end(),
                             [&](int a, int b) { return ax ? P[a].x < P[b].x : P[a].y < P[b].y; });
            const int st = ++counter;
            for (size_t q = mid; q < nodes.size(); ++q) stamp[nodes[q]] = st;
            std::vector<int> A, B(nodes.begin() + mid, nodes.end()), S;
            for (size_t q = 0; q < mid; ++q) {
                const int a = nodes[q];
                bool sep = false;
                for (int p = aS[a]; p < aS[a + 1]; ++p) if (stamp[aj[p]] == st) { sep = true; break; }
                (sep ? S : A).push_back(a);
            }
            std::vector<int>().swap(nodes);
            rec(A);
            rec(B);
            order.insert(order.end(), S.begin(), S.end());
        };
        rec(all);
    }

    // Build ordering, pattern and symbolic factorisation from the term structure.
    bool withHinge = true;   // false: hinge terms contribute only their diagonal blocks

    void build(const std::vector<Term>& T, const std::vector<Pose>& P, int nNodes, bool hinge) {
        N = nNodes; n3 = 3 * N; withHinge = hinge;
        // node graph (original ids)
        std::vector<std::pair<int, int>> pr;
        pr.reserve(T.size() * 2);
        for (const Term& t : T)
            if (t.n[0] >= 0 && t.n[1] >= 0 && t.n[0] != t.n[1] && (withHinge || !t.hinge)) {
                pr.push_back({t.n[0], t.n[1]});
                pr.push_back({t.n[1], t.n[0]});
            }
        std::sort(pr.begin(), pr.end());
        pr.erase(std::unique(pr.begin(), pr.end()), pr.end());
        std::vector<int> aS(N + 1, 0), aj(pr.size());
        for (const auto& e : pr) aS[e.first + 1]++;
        for (int n = 0; n < N; ++n) aS[n + 1] += aS[n];
        for (size_t q = 0; q < pr.size(); ++q) aj[q] = pr[q].second;

        std::vector<int> order;
        ndOrder(aS, aj, P, order);
        pos.assign(N, 0);
        for (int k = 0; k < N; ++k) pos[order[k]] = k;

        // permuted adjacency incl. self, sorted
        nbStart.assign(N + 1, 0);
        for (int n = 0; n < N; ++n) nbStart[pos[n] + 1] = aS[n + 1] - aS[n] + 1;
        for (int k = 0; k < N; ++k) nbStart[k + 1] += nbStart[k];
        nb.resize(nbStart[N]);
        for (int n = 0; n < N; ++n) {
            const int k = pos[n];
            int w = nbStart[k];
            nb[w++] = k;
            for (int p = aS[n]; p < aS[n + 1]; ++p) nb[w++] = pos[aj[p]];
            std::sort(nb.begin() + nbStart[k], nb.begin() + nbStart[k + 1]);
        }
        // dof-level CSC (full symmetric pattern)
        Ap.assign(n3 + 1, 0);
        for (int k = 0; k < N; ++k) {
            const int deg = nbStart[k + 1] - nbStart[k];
            for (int c = 0; c < 3; ++c) Ap[3 * k + c + 1] = 3 * deg;
        }
        for (int j = 0; j < n3; ++j) Ap[j + 1] += Ap[j];
        Ai.resize(Ap[n3]);
        Ax.assign(Ap[n3], 0.0);
        for (int k = 0; k < N; ++k)
            for (int c = 0; c < 3; ++c) {
                int w = Ap[3 * k + c];
                for (int p = nbStart[k]; p < nbStart[k + 1]; ++p)
                    for (int c2 = 0; c2 < 3; ++c2) Ai[w++] = 3 * nb[p] + c2;
            }
        // symbolic
        Lp.assign(n3 + 1, 0); Parent.assign(n3, -1); Lnz.assign(n3, 0); Flag.assign(n3, 0);
        for (int k = 0; k < n3; ++k) {
            Parent[k] = -1; Flag[k] = k; Lnz[k] = 0;
            for (int p = Ap[k]; p < Ap[k + 1]; ++p) {
                int i = Ai[p];
                if (i < k)
                    for (; Flag[i] != k; i = Parent[i]) {
                        if (Parent[i] == -1) Parent[i] = k;
                        Lnz[i]++;
                        Flag[i] = k;
                    }
            }
        }
        for (int k = 0; k < n3; ++k) Lp[k + 1] = Lp[k] + Lnz[k];
    }

    long long factorSize() const { return Lp.empty() ? 0 : Lp[n3]; }

    int slot(int col, int rowNode) const {   // offset of rowNode within col's node list
        const int k = col / 3;
        const auto b = nb.begin() + nbStart[k], e = nb.begin() + nbStart[k + 1];
        return (int)(std::lower_bound(b, e, rowNode) - b);
    }

    bool factor(const std::vector<Term>& T, const std::vector<double>& D) {
        std::fill(Ax.begin(), Ax.end(), 0.0);
        for (const Term& t : T) {
            for (int k1 = 0; k1 < 2; ++k1) {
                if (t.n[k1] < 0) continue;
                const int p1 = pos[t.n[k1]];
                for (int k2 = 0; k2 < 2; ++k2) {
                    if (t.n[k2] < 0) continue;
                    if (t.hinge && !withHinge && k1 != k2) continue;
                    const int p2 = pos[t.n[k2]];
                    for (int c2 = 0; c2 < 3; ++c2) {
                        const int col = 3 * p2 + c2;
                        const int base = Ap[col] + 3 * slot(col, p1);
                        for (int c1 = 0; c1 < 3; ++c1) {
                            double h = 0.0;
                            for (int r = 0; r < t.dim; ++r) h += t.J[k1][r][c1] * t.J[k2][r][c2];
                            Ax[base + c1] += t.w * h;
                        }
                    }
                }
            }
        }
        for (int n = 0; n < N; ++n)
            for (int c = 0; c < 3; ++c) {
                const int col = 3 * pos[n] + c;
                Ax[Ap[col] + 3 * slot(col, pos[n]) + c] += D[3 * n + c];
            }
        // numeric
        Li.resize(Lp[n3]); Lx.resize(Lp[n3]); Dg.assign(n3, 0.0); Y.assign(n3, 0.0);
        Pattern.assign(n3, 0);
        for (int k = 0; k < n3; ++k) {
            Y[k] = 0.0; int top = n3; Flag[k] = k; Lnz[k] = 0;
            for (int p = Ap[k]; p < Ap[k + 1]; ++p) {
                int i = Ai[p];
                if (i <= k) {
                    Y[i] += Ax[p];
                    int len = 0;
                    for (; Flag[i] != k; i = Parent[i]) { Pattern[len++] = i; Flag[i] = k; }
                    while (len > 0) Pattern[--top] = Pattern[--len];
                }
            }
            Dg[k] = Y[k]; Y[k] = 0.0;
            for (; top < n3; ++top) {
                const int i = Pattern[top];
                const double yi = Y[i];
                Y[i] = 0.0;
                const int p2 = Lp[i] + Lnz[i];
                int p;
                for (p = Lp[i]; p < p2; ++p) Y[Li[p]] -= Lx[p] * yi;
                const double lki = yi / Dg[i];
                Dg[k] -= lki * yi;
                Li[p] = k; Lx[p] = lki;
                Lnz[i]++;
            }
            if (!(Dg[k] > 0.0)) return false;   // matrix should be positive definite
        }
        return true;
    }

    void solve(const std::vector<double>& b, std::vector<double>& x) {
        std::vector<double> X(n3);
        for (int n = 0; n < N; ++n)
            for (int c = 0; c < 3; ++c) X[3 * pos[n] + c] = b[3 * n + c];
        for (int j = 0; j < n3; ++j)
            for (int p = Lp[j]; p < Lp[j + 1]; ++p) X[Li[p]] -= Lx[p] * X[j];
        for (int j = 0; j < n3; ++j) X[j] /= Dg[j];
        for (int j = n3 - 1; j >= 0; --j)
            for (int p = Lp[j]; p < Lp[j + 1]; ++p) X[j] -= Lx[p] * X[Li[p]];
        for (int n = 0; n < N; ++n)
            for (int c = 0; c < 3; ++c) x[3 * n + c] = X[3 * pos[n] + c];
    }
};

// Levenberg-Marquardt. Returns final objective; converged=false if it hit maxIter.
double solveLM(Problem& prob, std::vector<Pose>& P, int maxIter, int& itersDone,
               bool& converged, double ftol) {
    const int N = prob.N;
    std::vector<Term> T;
    double F = prob.cost(P, &T);
    double mu = 1e-4;

    std::vector<double> g(3 * N), D(3 * N), B(9 * N), Minv(9 * N);
    std::vector<double> dx(3 * N), r(3 * N), z(3 * N), p(3 * N), Ap(3 * N);
    std::vector<Pose> Pn(N);
    std::vector<std::vector<double>> bufs;
    SparseLDL ldl;
    bool direct = prob.opt.directSolver;
    static bool warned = false;

    itersDone = 0;
    converged = false;
    for (int it = 0; it < maxIter; ++it) {
        itersDone = it + 1;
        // exact = factor everything; otherwise the factor of the springs (plus the
        // diagonal of the constraint terms) preconditions conjugate gradients
        bool exact = false, haveFactor = false;
        if (direct) {
            ldl.build(T, P, N, true);
            exact = ldl.factorSize() <= prob.opt.maxFactor;
            if (!exact) ldl.build(T, P, N, false);
            haveFactor = ldl.factorSize() <= prob.opt.maxFactor;
            if (!haveFactor && !warned) {
                std::cerr << "Note: sparse factor would need " << ldl.factorSize()
                          << " entries; falling back to block-Jacobi CG (slow)\n";
                warned = true;
            }
        }
        std::fill(g.begin(), g.end(), 0.0);
        std::fill(B.begin(), B.end(), 0.0);
        for (const Term& t : T) {
            for (int k = 0; k < 2; ++k) {
                const int n = t.n[k];
                if (n < 0) continue;
                for (int c = 0; c < 3; ++c) {
                    double acc = 0.0;
                    for (int rr = 0; rr < t.dim; ++rr) acc += t.J[k][rr][c] * t.r[rr];
                    g[3 * n + c] += t.w * acc;
                    for (int c2 = 0; c2 < 3; ++c2) {
                        double h = 0.0;
                        for (int rr = 0; rr < t.dim; ++rr) h += t.J[k][rr][c] * t.J[k][rr][c2];
                        B[9 * n + 3 * c + c2] += t.w * h;
                    }
                }
            }
        }
        double gmax = 0.0;
        for (double v : g) gmax = std::max(gmax, std::fabs(v));
        if (gmax < 1e-10) { converged = true; break; }

        bool accepted = false, stuck = false;
        double relDecrease = 0.0, stepMax = 0.0;
        while (!accepted) {
            for (int n = 0; n < N; ++n) {
                double blk[9];
                for (int q = 0; q < 9; ++q) blk[q] = B[9 * n + q];
                for (int c = 0; c < 3; ++c) {
                    const double dd = prob.fixed[n] ? 1.0
                                      : mu * std::max(B[9 * n + 4 * c], 1e-6) + 1e-12;
                    D[3 * n + c] = dd;
                    blk[4 * c] += dd;
                }
                if (!invert3(blk, &Minv[9 * n]))
                    for (int q = 0; q < 9; ++q) Minv[9 * n + q] = (q % 4 == 0) ? 1.0 : 0.0;
            }
            std::fill(dx.begin(), dx.end(), 0.0);
            bool solved = false, useLdl = false;
            if (haveFactor && ldl.factor(T, D)) {
                useLdl = true;
                if (exact) {
                    for (int q = 0; q < 3 * N; ++q) r[q] = -g[q];
                    ldl.solve(r, dx);
                    solved = true;
                }
            }
            for (int q = 0; q < 3 * N; ++q) r[q] = -g[q];
            auto precond = [&](const std::vector<double>& in, std::vector<double>& out) {
                if (useLdl) { ldl.solve(in, out); return; }
                for (int n = 0; n < N; ++n) {
                    const double* M = &Minv[9 * n];
                    const double* v = &in[3 * n];
                    out[3 * n + 0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
                    out[3 * n + 1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
                    out[3 * n + 2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
                }
            };
            precond(r, z);
            p = z;
            double rz = 0.0, bnorm = 0.0;
            for (int q = 0; q < 3 * N; ++q) { rz += r[q] * z[q]; bnorm += r[q] * r[q]; }
            bnorm = std::sqrt(bnorm);
            for (int k = 0; !solved && k < prob.opt.cgIters; ++k) {
                applyH(T, D, p, Ap, bufs);
                double pAp = 0.0;
                for (int q = 0; q < 3 * N; ++q) pAp += p[q] * Ap[q];
                if (!(pAp > 0.0)) break;
                const double a = rz / pAp;
                double rn = 0.0;
                for (int q = 0; q < 3 * N; ++q) {
                    dx[q] += a * p[q];
                    r[q] -= a * Ap[q];
                    rn += r[q] * r[q];
                }
                if (std::sqrt(rn) <= 1e-6 * bnorm) break;
                precond(r, z);
                double rzn = 0.0;
                for (int q = 0; q < 3 * N; ++q) rzn += r[q] * z[q];
                const double beta = rzn / rz;
                rz = rzn;
                for (int q = 0; q < 3 * N; ++q) p[q] = z[q] + beta * p[q];
            }

            stepMax = 0.0;
            for (int n = 0; n < N; ++n) {
                if (prob.fixed[n]) { Pn[n] = P[n]; continue; }
                Pn[n].x = P[n].x + dx[3 * n];
                Pn[n].y = P[n].y + dx[3 * n + 1];
                Pn[n].th = P[n].th + dx[3 * n + 2];
                stepMax = std::max({stepMax, std::fabs(dx[3 * n]),
                                    std::fabs(dx[3 * n + 1]), std::fabs(dx[3 * n + 2])});
            }
            const double Fn = prob.cost(Pn, nullptr);
            if (std::getenv("PL_DEBUG"))
                std::cerr << "  LM it " << it << " mu " << mu << " F " << F << " Fn " << Fn
                          << " step " << stepMax << (solved ? " direct" : (useLdl ? " pcg-ldl" : " pcg-jacobi"))
                          << " terms " << T.size() << " factor " << ldl.factorSize() << "\n";
            if (Fn < F) {
                relDecrease = (F - Fn) / std::max(F, 1e-300);
                P.swap(Pn);
                F = prob.cost(P, &T);
                mu = std::max(mu / 3.0, 1e-12);
                accepted = true;
            } else {
                mu *= 5.0;
                if (mu > 1e12 || stepMax < 1e-14) { stuck = true; break; }
            }
        }
        if (stuck) { converged = true; break; }    // no further progress possible
        if (relDecrease < ftol || stepMax < 1e-8) { converged = true; break; }
    }
    for (Pose& q : P) q.th = wrapAngle(q.th);
    return F;
}

// ---------------------------------------------------------------------------
// Weighted graph-Laplacian solve  (sum_e w_e (x_i - x_j - m_e)^2 -> min)
// Fixed nodes keep their value. x is used as the warm start. Jacobi-PCG.

struct LapEdge { int i, j; double w; };

void solveLaplacian(int N, const std::vector<LapEdge>& E, const std::vector<char>& fixed,
                    const std::vector<double>& b, std::vector<double>& x, int maxIt) {
    std::vector<double> diag(N, 0.0);
    for (const LapEdge& e : E) { diag[e.i] += e.w; diag[e.j] += e.w; }
    double dmax = 0.0;
    for (double d : diag) dmax = std::max(dmax, d);
    const double reg = 1e-10 * std::max(dmax, 1.0);   // pins floating components
    std::vector<double> xref = x;                     // regularise toward warm start
    auto apply = [&](const std::vector<double>& v, std::vector<double>& out) {
        std::fill(out.begin(), out.end(), 0.0);
        for (const LapEdge& e : E) {
            const double d = e.w * (v[e.i] - v[e.j]);
            out[e.i] += d; out[e.j] -= d;
        }
        for (int n = 0; n < N; ++n) out[n] = fixed[n] ? v[n] : out[n] + reg * v[n];
    };
    // rhs: b + reg*xref for free nodes; fixed nodes: x itself
    std::vector<double> rhs(N), r(N), z(N), p(N), Ap(N);
    // Solve for x directly, but with fixed nodes eliminated: A x = rhs
    for (int n = 0; n < N; ++n) rhs[n] = fixed[n] ? x[n] : b[n] + reg * xref[n];
    // Account for fixed neighbours: move their contribution to rhs by solving
    // on the full system where fixed rows are identity, and fixed columns are
    // handled by keeping x[fixed] constant in the residual computation.
    apply(x, Ap);
    for (int n = 0; n < N; ++n) r[n] = fixed[n] ? 0.0 : rhs[n] - Ap[n];
    auto prec = [&](const std::vector<double>& in, std::vector<double>& out) {
        for (int n = 0; n < N; ++n) out[n] = fixed[n] ? 0.0 : in[n] / (diag[n] + reg);
    };
    prec(r, z);
    p = z;
    double rz = 0.0, bn = 0.0;
    for (int n = 0; n < N; ++n) { rz += r[n] * z[n]; bn += rhs[n] * rhs[n]; }
    bn = std::sqrt(bn) + 1e-300;
    for (int it = 0; it < maxIt; ++it) {
        // A applied to a direction that is zero on fixed nodes
        std::fill(Ap.begin(), Ap.end(), 0.0);
        for (const LapEdge& e : E) {
            const double d = e.w * (p[e.i] - p[e.j]);
            Ap[e.i] += d; Ap[e.j] -= d;
        }
        double pAp = 0.0;
        for (int n = 0; n < N; ++n) {
            Ap[n] = fixed[n] ? 0.0 : Ap[n] + reg * p[n];
            pAp += p[n] * Ap[n];
        }
        if (!(pAp > 0.0)) break;
        const double a = rz / pAp;
        double rn = 0.0;
        for (int n = 0; n < N; ++n) { x[n] += a * p[n]; r[n] -= a * Ap[n]; rn += r[n] * r[n]; }
        if (std::sqrt(rn) <= 1e-10 * bn) break;
        prec(r, z);
        double rzn = 0.0;
        for (int n = 0; n < N; ++n) rzn += r[n] * z[n];
        const double beta = rzn / rz;
        rz = rzn;
        for (int n = 0; n < N; ++n) p[n] = z[n] + beta * p[n];
    }
}

// Robust linear initialisation: orientations, then positions.
void robustInit(const Problem& prob, std::vector<Pose>& P, bool verbose) {
    const int N = prob.N;
    const auto& E = prob.edges;
    const int M = (int)E.size();
    if (M == 0) return;
    std::vector<LapEdge> L(M);
    std::vector<double> w(M, 1.0), res(M), b(N), x(N);
    const int maxIt = std::max(20000, 20 * (int)std::sqrt((double)N) * 30);

    // ---- orientations: minimise sum w (theta_i - theta_j - alpha)^2, wrapped ----
    double scaleR = 0.0;
    for (int round = 0; round < 12; ++round) {
        for (int e = 0; e < M; ++e)
            res[e] = wrapAngle(P[E[e].i].th - P[E[e].j].th - E[e].alpha);
        if (round > 0) {
            std::vector<double> a(M);
            for (int e = 0; e < M; ++e) a[e] = std::fabs(res[e]);
            scaleR = std::max(3.0 * 1.4826 * median(a), 0.2 * PI / 180.0);
            for (int e = 0; e < M; ++e) {
                const double q = res[e] / scaleR;
                w[e] = 1.0 / (1.0 + q * q);
            }
        }
        // solve for an update d:  sum w (res + d_i - d_j)^2
        std::fill(b.begin(), b.end(), 0.0);
        for (int e = 0; e < M; ++e) {
            L[e] = {E[e].i, E[e].j, w[e]};
            b[E[e].i] -= w[e] * res[e];
            b[E[e].j] += w[e] * res[e];
        }
        std::fill(x.begin(), x.end(), 0.0);
        solveLaplacian(N, L, prob.fixed, b, x, maxIt);
        double maxd = 0.0;
        for (int n = 0; n < N; ++n) { P[n].th += x[n]; maxd = std::max(maxd, std::fabs(x[n])); }
        if (round > 2 && maxd < 1e-6) break;
    }
    for (Pose& q : P) q.th = wrapAngle(q.th);

    // ---- positions with orientations fixed: linear least squares ----
    std::vector<double> mx(M), my(M), bx(N), by(N), X(N), Y(N);
    for (int e = 0; e < M; ++e) {
        const double c = std::cos(P[E[e].j].th), s = std::sin(P[E[e].j].th);
        mx[e] = c * E[e].tx - s * E[e].ty;
        my[e] = s * E[e].tx + c * E[e].ty;
    }
    for (int n = 0; n < N; ++n) { X[n] = P[n].x; Y[n] = P[n].y; }
    std::fill(w.begin(), w.end(), 1.0);
    double scaleT = 0.0;
    for (int round = 0; round < 12; ++round) {
        std::fill(bx.begin(), bx.end(), 0.0);
        std::fill(by.begin(), by.end(), 0.0);
        for (int e = 0; e < M; ++e) {
            L[e] = {E[e].i, E[e].j, w[e]};
            bx[E[e].i] += w[e] * mx[e]; bx[E[e].j] -= w[e] * mx[e];
            by[E[e].i] += w[e] * my[e]; by[E[e].j] -= w[e] * my[e];
        }
        std::vector<double> X0 = X, Y0 = Y;
        solveLaplacian(N, L, prob.fixed, bx, X, maxIt);
        solveLaplacian(N, L, prob.fixed, by, Y, maxIt);
        double maxd = 0.0;
        for (int n = 0; n < N; ++n)
            maxd = std::max(maxd, std::hypot(X[n] - X0[n], Y[n] - Y0[n]));
        for (int e = 0; e < M; ++e)
            res[e] = std::hypot(X[E[e].i] - X[E[e].j] - mx[e], Y[E[e].i] - Y[E[e].j] - my[e]);
        scaleT = std::max(3.0 * median(res) / 1.1774, 1e-3);
        for (int e = 0; e < M; ++e) {
            const double q = res[e] / scaleT;
            w[e] = 1.0 / (1.0 + q * q);
        }
        if (round > 2 && maxd < 1e-3) break;
    }
    for (int n = 0; n < N; ++n) { P[n].x = X[n]; P[n].y = Y[n]; }
    if (verbose) {
        int down = 0;
        for (int e = 0; e < M; ++e) if (w[e] < 0.1) ++down;
        std::cerr << "Robust initialisation: rotation scale " << scaleR * 180.0 / PI
                  << " deg, translation scale " << scaleT << ", " << down
                  << " alignment(s) look inconsistent with the rest\n";
    }
}

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

void usage(const char* prog) {
    std::cerr <<
        "Usage: " << prog << " <alignments.txt> <centres.csv | -> <output.txt> [options]\n"
        "\n"
        "Options:\n"
        "  --robust none|huber|cauchy   spring loss (default cauchy).  'none' gives\n"
        "                   pure quadratic springs; cauchy lets grossly wrong\n"
        "                   alignments go slack instead of distorting the layout\n"
        "  --robust-scale k scale of the robust loss in length units (default:\n"
        "                   estimated from the residuals after initialisation)\n"
        "  --huber k        same as --robust huber --robust-scale k\n"
        "  --rot-weight w   weight on rotational springs (default 1)\n"
        "  --no-radius      do not scale rotation residuals by the patch radius\n"
        "  --scale3d s      multiply 3D distances by s before comparing (default 1)\n"
        "  --tolerance t    require only |p_i - p_j| >= d3 - t (default 0 = strict).\n"
        "                   A tolerance near the alignment noise avoids the slight\n"
        "                   stretching a strict rule causes on nearly flat sheets\n"
        "  --slack s        internal safety margin on the 3D constraint (default 1e-3)\n"
        "  --margin m       active-set look-ahead fraction (default 0.02)\n"
        "  --max-active n   cap on 3D-constraint pairs handled per round (default 5e6)\n"
        "  --max-outer n    max augmented-Lagrangian rounds (default 100)\n"
        "  --max-lm n       max LM iterations per round (default 200)\n"
        "  --cg             use conjugate gradients instead of the sparse direct solver\n"
        "                   (less memory, much slower on large sparse networks)\n"
        "  --cg-iters n     max CG iterations per LM step (default 10000)\n"
        "  --residuals f    write per-alignment residuals and weights\n"
        "  --init-out f     also write the layout before the 3D constraints are applied\n"
        "  --reject-3d t    drop alignments with |t| < d3 - t before solving (default:\n"
        "                   automatic tolerance; a negative value turns the check off)\n"
        "  --quiet          less progress output\n";
}

} // namespace

// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (argc < 4) { usage(argv[0]); return 1; }
    const std::string alignFile = argv[1], csvFile = argv[2], outFile = argv[3];
    Options opt;
    for (int a = 4; a < argc; ++a) {
        const std::string s = argv[a];
        auto next = [&]() -> const char* {
            if (a + 1 >= argc) { std::cerr << "Missing value for " << s << "\n"; std::exit(1); }
            return argv[++a];
        };
        if (s == "--rot-weight") opt.rotWeight = std::atof(next());
        else if (s == "--no-radius") opt.useRadius = false;
        else if (s == "--robust") {
            const std::string v = next();
            if (v == "none") opt.robust = Robust::None;
            else if (v == "huber") opt.robust = Robust::Huber;
            else if (v == "cauchy") opt.robust = Robust::Cauchy;
            else { std::cerr << "Unknown robust loss " << v << "\n"; return 1; }
        }
        else if (s == "--robust-scale") opt.robustScale = std::atof(next());
        else if (s == "--huber") { opt.robust = Robust::Huber; opt.robustScale = std::atof(next()); }
        else if (s == "--scale3d") opt.scale3d = std::atof(next());
        else if (s == "--tolerance") opt.tol3d = std::atof(next());
        else if (s == "--slack") opt.slack = std::atof(next());
        else if (s == "--margin") opt.margin = std::atof(next());
        else if (s == "--max-active") opt.maxActive = std::atoll(next());
        else if (s == "--max-outer") opt.maxOuter = std::atoi(next());
        else if (s == "--max-lm") opt.maxLM = std::atoi(next());
        else if (s == "--cg-iters") opt.cgIters = std::atoi(next());
        else if (s == "--residuals") opt.residualFile = next();
        else if (s == "--init-out") opt.initFile = next();
        else if (s == "--reject-3d") opt.reject3d = std::atof(next());
        else if (s == "--cg") opt.directSolver = false;
        else if (s == "--rho-max") opt.rhoMax = std::atof(next());
        else if (s == "--quiet") opt.verbose = false;
        else { std::cerr << "Unknown option " << s << "\n"; usage(argv[0]); return 1; }
    }

    // ---- read alignments ----
    std::ifstream fin(alignFile);
    if (!fin) { std::cerr << "Cannot open " << alignFile << "\n"; return 1; }
    std::unordered_map<long long, int> idx;
    std::vector<long long> ids;
    auto nodeIndex = [&](long long id) {
        auto it = idx.find(id);
        if (it != idx.end()) return it->second;
        const int n = (int)ids.size();
        idx[id] = n; ids.push_back(id);
        return n;
    };
    Problem prob(opt);
    int refNode = -1, lineNo = 0;
    std::string line;
    while (std::getline(fin, line)) {
        ++lineNo;
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        long long p1, p2;
        double rad, a, b, c, d, e, f;
        if (!(ss >> p1 >> rad >> p2 >> a >> b >> c >> d >> e >> f)) {
            std::cerr << "Warning: could not parse line " << lineNo << ", skipped\n";
            continue;
        }
        const int i = nodeIndex(p1);
        if (refNode < 0) refNode = i;
        if (p2 == -1) {
            if (i != refNode)
                std::cerr << "Warning: line " << lineNo << " has patch2 = -1 but is not the "
                             "first row; only the first row is used as the reference\n";
            continue;
        }
        if (p1 == p2) continue;
        const int j = nodeIndex(p2);
        Edge ed;
        ed.i = i; ed.j = j; ed.tx = c; ed.ty = f;
        ed.alpha = std::atan2(d - b, a + e);
        ed.radius = rad; ed.id1 = p1; ed.id2 = p2;
        prob.edges.push_back(ed);
    }
    if (refNode < 0) { std::cerr << "No patches read\n"; return 1; }
    const int N = (int)ids.size();
    prob.N = N;
    prob.fixed.assign(N, 0);
    prob.fixed[refNode] = 1;

    // ---- read 3D centres ----
    std::vector<char> has3d(N, 0);
    std::vector<double> V(3 * N, 0.0);
    if (csvFile != "-") {
        std::ifstream cin3(csvFile);
        if (!cin3) { std::cerr << "Cannot open " << csvFile << "\n"; return 1; }
        while (std::getline(cin3, line)) {
            line = trim(line);
            if (line.empty()) continue;
            for (char& ch : line) if (ch == ',' || ch == ';') ch = ' ';
            std::istringstream ss(line);
            long long id; double vx, vy, vz;
            if (!(ss >> id >> vx >> vy >> vz)) continue;
            auto it = idx.find(id);
            if (it == idx.end()) continue;
            has3d[it->second] = 1;
            V[3 * it->second] = vx; V[3 * it->second + 1] = vy; V[3 * it->second + 2] = vz;
        }
    }
    std::vector<int> cn;
    for (int n = 0; n < N; ++n) if (has3d[n]) cn.push_back(n);
    if (csvFile != "-" && (int)cn.size() < N)
        std::cerr << "Warning: " << (N - (int)cn.size()) << " patch(es) have no 3D centre; "
                     "they are not distance-constrained\n";
    if (opt.verbose)
        std::cerr << "Patches: " << N << "   alignments: " << prob.edges.size()
                  << "   with 3D centres: " << cn.size() << "\n";

    // ---- reject alignments that contradict the 3D geometry ----
    // A genuine alignment cannot put two patch centres closer together on the
    // sheet than they are in space (|t| >= d3).  Matches to a neighbouring
    // sheet typically violate this.  Tolerance: 3 robust sigmas of (d3 - |t|).
    std::vector<Edge> rejected;
    if (cn.size() >= 2 && opt.reject3d >= 0.0) {
        std::vector<double> ex;
        std::vector<int> has(prob.edges.size(), 0);
        for (size_t k = 0; k < prob.edges.size(); ++k) {
            const Edge& e = prob.edges[k];
            if (!has3d[e.i] || !has3d[e.j]) continue;
            const double dx = V[3 * e.i] - V[3 * e.j], dy = V[3 * e.i + 1] - V[3 * e.j + 1],
                         dz = V[3 * e.i + 2] - V[3 * e.j + 2];
            const double d3 = opt.scale3d * std::sqrt(dx * dx + dy * dy + dz * dz);
            ex.push_back(d3 - std::hypot(e.tx, e.ty));
            has[k] = 1;
        }
        double tol = opt.reject3d;
        if (tol == 0.0 && !ex.empty()) {          // automatic
            const double med = median(ex);
            std::vector<double> dev(ex.size());
            for (size_t q = 0; q < ex.size(); ++q) dev[q] = std::fabs(ex[q] - med);
            tol = std::max(3.0 * 1.4826 * median(dev), 1e-3);
        }
        std::vector<Edge> kept;
        size_t q = 0;
        for (size_t k = 0; k < prob.edges.size(); ++k) {
            if (has[k] && ex[q++] > tol) rejected.push_back(prob.edges[k]);
            else kept.push_back(prob.edges[k]);
        }
        prob.edges.swap(kept);
        if (opt.verbose)
            std::cerr << "3D check of alignments: " << rejected.size() << " rejected (they put "
                         "two patches closer than they are in 3D by more than " << tol << ")\n";
    }

    // ---- spanning-tree guess (orientations mainly; also finds components) ----
    std::vector<std::vector<int>> adj(N);
    for (int k = 0; k < (int)prob.edges.size(); ++k) {
        adj[prob.edges[k].i].push_back(k);
        adj[prob.edges[k].j].push_back(k);
    }
    std::vector<Pose> P(N);
    std::vector<char> seen(N, 0);
    std::vector<int> comp(N, -1);
    int components = 0;
    double globalMaxX = 0.0;
    std::vector<int> roots;
    roots.push_back(refNode);
    for (int n = 0; n < N; ++n) roots.push_back(n);
    for (int root : roots) {
        if (seen[root]) continue;
        std::vector<int> members;
        std::queue<int> qu;
        P[root] = Pose();
        seen[root] = 1; qu.push(root);
        while (!qu.empty()) {
            const int u = qu.front(); qu.pop();
            members.push_back(u);
            comp[u] = components;
            for (int k : adj[u]) {
                const Edge& e = prob.edges[k];
                const int v = (e.i == u) ? e.j : e.i;
                if (seen[v]) continue;
                if (e.j == u) {
                    const double c = std::cos(P[u].th), s = std::sin(P[u].th);
                    P[v].th = P[u].th + e.alpha;
                    P[v].x = P[u].x + c * e.tx - s * e.ty;
                    P[v].y = P[u].y + s * e.tx + c * e.ty;
                } else {
                    P[v].th = P[u].th - e.alpha;
                    const double c = std::cos(P[v].th), s = std::sin(P[v].th);
                    P[v].x = P[u].x - (c * e.tx - s * e.ty);
                    P[v].y = P[u].y - (s * e.tx + c * e.ty);
                }
                seen[v] = 1; qu.push(v);
            }
        }
        double mnx = 1e300, mxx = -1e300;
        for (int u : members) { mnx = std::min(mnx, P[u].x); mxx = std::max(mxx, P[u].x); }
        if (components > 0) {
            const double shift = globalMaxX + 100.0 - mnx;
            for (int u : members) P[u].x += shift;
            mxx += shift;
        }
        globalMaxX = std::max(globalMaxX, mxx);
        ++components;
    }
    if (components > 1) {
        std::vector<int> sizes(components, 0);
        for (int n = 0; n < N; ++n) sizes[comp[n]]++;
        std::cerr << "Warning: the alignment graph has " << components << " disconnected "
                     "components (reference component: " << sizes[0] << " patches). Patches "
                     "outside the reference component have no meaningful placement.\n";
    }

    // ---- 1. robust linear initialisation ----
    robustInit(prob, P, opt.verbose);

    // Park any disconnected components side by side, to the right of the
    // reference component (their placement relative to it is arbitrary).
    if (components > 1) {
        std::vector<double> mn(components, 1e300), mx(components, -1e300),
                            mny(components, 1e300), mxy(components, -1e300);
        for (int n = 0; n < N; ++n) {
            const int c = comp[n];
            mn[c] = std::min(mn[c], P[n].x); mx[c] = std::max(mx[c], P[n].x);
            mny[c] = std::min(mny[c], P[n].y); mxy[c] = std::max(mxy[c], P[n].y);
        }
        double maxR = 0.0;
        for (const Edge& e : prob.edges) maxR = std::max(maxR, e.radius);
        const double gap = 0.05 * std::max(mx[0] - mn[0], mxy[0] - mny[0]) + 4.0 * maxR + 100.0;
        std::vector<double> sx(components, 0.0), sy(components, 0.0);
        double cursor = mx[0] + gap;
        for (int c = 1; c < components; ++c) {
            sx[c] = cursor - mn[c];
            sy[c] = mny[0] - mny[c];
            cursor += (mx[c] - mn[c]) + gap;
        }
        for (int n = 0; n < N; ++n) { P[n].x += sx[comp[n]]; P[n].y += sy[comp[n]]; }
    }

    // robust scale for the nonlinear stages (also used to judge overlap size)
    {
        if (opt.robustScale > 0.0) prob.k = opt.robustScale;
        else {
            std::vector<double> rs;
            rs.reserve(prob.edges.size());
            for (const Edge& e : prob.edges) {
                double et[2], er;
                prob.edgeResiduals(e, P, et, er);
                rs.push_back(std::hypot(et[0], et[1]));
            }
            std::vector<double> tl;
            for (const Edge& e : prob.edges) tl.push_back(std::hypot(e.tx, e.ty));
            prob.k = std::max(3.0 * median(rs) / 1.1774, std::max(0.05 * median(tl), 1e-3));
        }
        if (opt.verbose && opt.robust != Robust::None)
            std::cerr << "Robust loss: " << (opt.robust == Robust::Huber ? "Huber" : "Cauchy")
                      << ", scale " << prob.k << "\n";
    }

    // ---- 2. springs only ----
    std::vector<Pair> active;
    std::unordered_map<uint64_t, double> lambdas;
    prob.pairs = &active;
    {
        prob.rho = 0.0;
        int its = 0; bool conv = false;
        solveLM(prob, P, opt.maxLM, its, conv, 1e-6);
        if (opt.verbose)
            std::cerr << "Unconstrained relaxation: stress " << prob.springCost(P)
                      << " after " << its << " LM iterations"
                      << (conv ? "" : "  (NOT converged: try --max-lm / --cg-iters)") << "\n";
    }
    if (!opt.initFile.empty()) {
        std::ofstream f(opt.initFile);
        f << std::setprecision(9);
        for (int n = 0; n < N; ++n) f << ids[n] << ' ' << P[n].x << ' ' << P[n].y << ' ' << P[n].th << '\n';
    }

    // ---- 3D pair scanning ----
    auto key = [&](int a, int b) { return (uint64_t)a * (uint64_t)N + (uint64_t)b; };
    const int NB = 4096;
    struct ScanOut { double maxViol; long long nViol; long long nCand; long long nBig; };
    const double bigViol = 10.0 * std::max(prob.k, 1e-9) + 1e-9;
    // Pass with cand == nullptr: statistics only.
    // With cand: collects pairs with d2/target below a threshold chosen so that
    // at most maxCand pairs are collected (most-overlapping pairs first).
    auto scanPairs = [&](const std::vector<Pose>& Q, double margin, long long maxCand,
                         std::vector<uint64_t>* cand) {
        const int M = (int)cn.size();
        const double qmax = 1.0 + margin;
        std::vector<long long> hist(NB, 0);
        double maxV = -std::numeric_limits<double>::infinity();
        long long nv = 0, nc = 0, nb = 0;
        #pragma omp parallel
        {
            std::vector<long long> lh(NB, 0);
            double lmax = -std::numeric_limits<double>::infinity();
            long long lnv = 0, lnc = 0, lnb = 0;
            #pragma omp for schedule(dynamic, 64) nowait
            for (int ia = 0; ia < M; ++ia) {
                const int a = cn[ia];
                for (int ib = ia + 1; ib < M; ++ib) {
                    const int b = cn[ib];
                    const double ex = V[3 * a] - V[3 * b], ey = V[3 * a + 1] - V[3 * b + 1],
                                 ez = V[3 * a + 2] - V[3 * b + 2];
                    const double d3 = std::max(0.0, opt.scale3d * std::sqrt(ex * ex + ey * ey + ez * ez) - opt.tol3d);
                    const double d2 = std::hypot(Q[a].x - Q[b].x, Q[a].y - Q[b].y);
                    const double viol = d3 - d2;
                    if (viol > lmax) lmax = viol;
                    if (viol > 0) ++lnv;
                    if (viol > bigViol) ++lnb;
                    const double q = d2 / (d3 + opt.slack);
                    if (q < qmax) {
                        ++lnc;
                        int bin = (int)(q / qmax * NB);
                        lh[std::min(std::max(bin, 0), NB - 1)]++;
                    }
                }
            }
            #pragma omp critical
            {
                if (lmax > maxV) maxV = lmax;
                nv += lnv; nc += lnc; nb += lnb;
                for (int i = 0; i < NB; ++i) hist[i] += lh[i];
            }
        }
        if (cand) {
            double qth = qmax;
            if (nc > maxCand) {
                long long cum = 0; int bmax = 0;
                for (int i = 0; i < NB; ++i) {
                    if (cum + hist[i] > maxCand) break;
                    cum += hist[i]; bmax = i + 1;
                }
                qth = qmax * bmax / NB;
            }
            cand->clear();
            #pragma omp parallel
            {
                std::vector<uint64_t> local;
                #pragma omp for schedule(dynamic, 64) nowait
                for (int ia = 0; ia < M; ++ia) {
                    const int a = cn[ia];
                    for (int ib = ia + 1; ib < M; ++ib) {
                        const int b = cn[ib];
                        const double ex = V[3 * a] - V[3 * b], ey = V[3 * a + 1] - V[3 * b + 1],
                                     ez = V[3 * a + 2] - V[3 * b + 2];
                        const double d3 = std::max(0.0, opt.scale3d * std::sqrt(ex * ex + ey * ey + ez * ez) - opt.tol3d);
                        const double d2 = std::hypot(Q[a].x - Q[b].x, Q[a].y - Q[b].y);
                        if (d2 / (d3 + opt.slack) < qth)
                            local.push_back(key(std::min(a, b), std::max(a, b)));
                    }
                }
                #pragma omp critical
                cand->insert(cand->end(), local.begin(), local.end());
            }
        }
        return ScanOut{maxV, nv, nc, nb};
    };
    auto dist3 = [&](int a, int b) {
        const double ex = V[3 * a] - V[3 * b], ey = V[3 * a + 1] - V[3 * b + 1],
                     ez = V[3 * a + 2] - V[3 * b + 2];
        return std::max(0.0, opt.scale3d * std::sqrt(ex * ex + ey * ey + ez * ez) - opt.tol3d);
    };

    // ---- 3. augmented Lagrangian rounds ----
    bool feasible = cn.size() < 2;
    if (cn.size() >= 2) {
        const ScanOut s0 = scanPairs(P, 0.0, 0, nullptr);
        if (opt.verbose)
            std::cerr << "Layout before 3D constraints: " << s0.nViol
                      << " pair(s) closer in 2D than in 3D (worst by "
                      << std::max(0.0, s0.maxViol) << ")\n";
        if (s0.nBig > 10LL * N)
            std::cerr << "Warning: " << s0.nBig << " pairs overlap by more than " << bigViol
                      << " - the springs-only layout probably folds over itself, which usually "
                         "means some alignments are badly wrong. Inspect --init-out and "
                         "--residuals output.\n";

        prob.rho = opt.rho0;
        double prevStress = std::numeric_limits<double>::infinity();
        double prevViol = std::numeric_limits<double>::infinity();
        for (int outer = 0; outer < opt.maxOuter; ++outer) {
            std::vector<uint64_t> cand;
            const ScanOut sc = scanPairs(P, opt.margin, opt.maxActive, &cand);
            const bool capped = sc.nCand > opt.maxActive;
            std::vector<uint64_t> lk;
            lk.reserve(lambdas.size());
            for (const auto& kv : lambdas) lk.push_back(kv.first);
            cand.insert(cand.end(), lk.begin(), lk.end());
            std::sort(cand.begin(), cand.end());
            cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
            active.clear();
            active.reserve(cand.size());
            for (uint64_t k : cand) {
                const int a = (int)(k / (uint64_t)N), b = (int)(k % (uint64_t)N);
                auto it = lambdas.find(k);
                active.push_back({a, b, dist3(a, b) + opt.slack,
                                  it == lambdas.end() ? 0.0 : it->second});
            }
            std::vector<uint64_t>().swap(cand);

            int lmIters = 0; bool conv = false;
            solveLM(prob, P, std::min(opt.maxLM, 50), lmIters, conv, 1e-7);
            const double stress = prob.springCost(P);

            double maxInflViol = 0.0;
            for (const Pair& q : active) {
                const double d2 = std::hypot(P[q.a].x - P[q.b].x, P[q.a].y - P[q.b].y);
                const double c = q.target - d2;
                maxInflViol = std::max(maxInflViol, c);
                const double lam = std::max(0.0, q.lambda + prob.rho * c);
                const uint64_t k = key(q.a, q.b);
                if (lam > 0.0) lambdas[k] = lam; else lambdas.erase(k);
            }
            const ScanOut sv = scanPairs(P, 0.0, 0, nullptr);
            feasible = sv.maxViol <= 0.0;

            if (opt.verbose)
                std::cerr << "Round " << std::setw(2) << outer + 1
                          << ": stress " << std::setprecision(8) << stress
                          << "  LM its " << std::setw(3) << lmIters
                          << "  active " << active.size() << (capped ? " (capped)" : "")
                          << "  binding " << lambdas.size()
                          << "  violating " << sv.nViol
                          << "  worst " << std::max(0.0, sv.maxViol)
                          << "  rho " << prob.rho << "\n";

            const double change = std::fabs(stress - prevStress) / std::max(stress, 1e-12);
            if (feasible && (change < 1e-6 || stress < 1e-12)) break;
            // remaining overlaps negligible next to the alignment noise: finish by projection
            if (outer >= 2 && sv.maxViol < 0.02 * prob.k && change < 1e-5) break;
            prevStress = stress;
            const double viol = std::max(maxInflViol, std::max(0.0, sv.maxViol));
            if (!feasible && viol > 0.25 * prevViol)
                prob.rho = std::min(prob.rho * 4.0, opt.rhoMax);
            prevViol = viol;
        }
    }

    // ---- 4. final projection: push apart any pairs that still overlap ----
    if (cn.size() >= 2 && !feasible) {
        int sweep = 0;
        long long moved = 0;
        for (; sweep < 500; ++sweep) {
            std::vector<uint64_t> bad;
            const ScanOut s = scanPairs(P, -1.0 + 1.0, opt.maxActive, &bad);  // q < 1
            if (s.maxViol <= 0.0) { feasible = true; break; }
            for (uint64_t k : bad) {
                const int a = (int)(k / (uint64_t)N), b = (int)(k % (uint64_t)N);
                const double target = dist3(a, b) + opt.slack;
                double dx = P[a].x - P[b].x, dy = P[a].y - P[b].y;
                double d = std::hypot(dx, dy);
                if (d >= target) continue;
                if (d < 1e-12) { dx = 1.0; dy = 0.0; d = 1.0; }
                const double push = (target - d) * (1.0 + 1e-6) + 1e-9;
                const double fa = prob.fixed[a] ? 0.0 : (prob.fixed[b] ? 1.0 : 0.5);
                const double fb = 1.0 - fa;
                P[a].x += fa * push * dx / d; P[a].y += fa * push * dy / d;
                P[b].x -= fb * push * dx / d; P[b].y -= fb * push * dy / d;
                ++moved;
            }
        }
        if (opt.verbose)
            std::cerr << "Final projection: " << sweep << " sweep(s), " << moved
                      << " small push(es) to remove the last overlaps\n";
    }

    // ---- report ----
    double sumT = 0.0, sumR = 0.0, maxT = 0.0, maxR = 0.0, stress = 0.0;
    long long slack = 0;
    std::ofstream fres;
    if (!opt.residualFile.empty()) {
        fres.open(opt.residualFile);
        fres << "# patch1 patch2 translation_error rotation_error_degrees weight\n";
    }
    for (const Edge& e : prob.edges) {
        double et[2], er, w;
        prob.edgeResiduals(e, P, et, er);
        const double tn = std::hypot(et[0], et[1]);
        const double rd = std::fabs(wrapAngle(P[e.i].th - P[e.j].th - e.alpha)) * 180.0 / PI;
        stress += 0.5 * (tn * tn + er * er);
        robustCost(opt.robust, prob.k, tn, w);
        if (w < 0.1) ++slack;
        sumT += tn * tn; sumR += rd * rd;
        maxT = std::max(maxT, tn); maxR = std::max(maxR, rd);
        if (fres) fres << e.id1 << ' ' << e.id2 << ' ' << tn << ' ' << rd << ' ' << w << '\n';
    }
    if (fres)
        for (const Edge& e : rejected) {
            double et[2], er;
            prob.edgeResiduals(e, P, et, er);
            fres << e.id1 << ' ' << e.id2 << ' ' << std::hypot(et[0], et[1]) << ' '
                 << std::fabs(wrapAngle(P[e.i].th - P[e.j].th - e.alpha)) * 180.0 / PI
                 << " 0 rejected-3d\n";
        }
    const size_t E = std::max<size_t>(prob.edges.size(), 1);
    std::cerr << std::setprecision(6)
              << "Final quadratic stress: " << stress
              << "   RMS translation error: " << std::sqrt(sumT / E) << " (max " << maxT << ")"
              << "   RMS rotation error: " << std::sqrt(sumR / E) << " deg (max " << maxR << ")\n";
    if (opt.robust != Robust::None)
        std::cerr << slack << " alignment(s) effectively ignored as inconsistent (weight < 0.1)\n";
    if (cn.size() >= 2) {
        const ScanOut s = scanPairs(P, 0.0, 0, nullptr);
        if (s.maxViol <= 0.0)
            std::cerr << "3D constraint" << (opt.tol3d > 0 ? " (with tolerance)" : "") << " satisfied for all "
                      << (long long)cn.size() * ((long long)cn.size() - 1) / 2
                      << " pairs (" << lambdas.size() << " binding)\n";
        else
            std::cerr << "WARNING: " << s.nViol << " pair(s) still closer in 2D than in 3D, worst by "
                      << s.maxViol << ". Try --max-outer larger.\n";
    }

    std::ofstream fout(outFile);
    if (!fout) { std::cerr << "Cannot write " << outFile << "\n"; return 1; }
    fout << std::setprecision(9);
    for (int n = 0; n < N; ++n) {
        double th = wrapAngle(P[n].th);
        if (std::fabs(th) < 1e-15) th = 0.0;
        fout << ids[n] << ' ' << P[n].x << ' ' << P[n].y << ' ' << th << '\n';
    }
    return feasible ? 0 : 2;
}