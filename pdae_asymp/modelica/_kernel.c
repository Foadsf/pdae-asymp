/* Taylor series of a flat model, order by order.
 *
 * Every quantity of the model has a slot with its coefficients of 1, s, s^2, ... for the time t + s. A list of
 * operations computes the coefficient of one order from those of lower orders; blocks of equations are solved with the
 * same factors for all orders. `kernel.py` describes the data, and holds the same algorithms in Python for computers
 * without a compiler. Plain C99, no dependencies.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

enum {
    ADD = 1, SUB, NEG, MUL, SCALE, DIV, SQR, SQRT, POWC, EXP, LOG, SINCOS, SINHCOSH, TAN, TANH, INTEG, IF, COPY, ATAN2,
    DIVS, ATAN2N,
    LT = 30, LE, GT, GE, EQ, NE, NOT, AND, OR, FLOOR, CURVE, CALL, POW, HISTORY
};

typedef struct {
    int n, extrapolation, constant;
    double start, shift, period;
    const double *breaks, *coeffs; /* n + 1 (or more) borders, 4 n coefficients */
    int n_breaks;
} Curve;

typedef struct {
    int n, ready;
    int *row_of, *col_of;         /* row and column of the matrix that became number i */
    int *start, *diag, *col;      /* pattern of L and U by rows */
    double *val;
    int *where;                   /* position of each given entry */
    double *work;
    double *dense; /* with ready == 2: a singular matrix, eliminated with full pivoting */
    int rank, *dense_row, *dense_col;
} Factor;

typedef struct {
    int n, nnz, is_linear;
    int *unknown, *residual, *row, *col, *entry;
    int n0, nj, nk, nd;
    int *ops0, *opsj, *opsk, *opsd; /* residuals, their derivatives, order k, and what depends on the unknowns there */
    double *nominal, *f, *du, *keep;
    int sweep; /* a plan that computes some unknowns from the others, or -1 */
    Factor lu;
} Block;

typedef struct {
    int n, m, nnz; /* m constraints between n states */
    int *state, *residual, *row, *col, *entry;
    int n0, nj;
    int *ops0, *opsj;
    double *weight, *a, *f;
} Constraint;

typedef struct {
    int steps, *kind, *arg;
    int **list0, *len0, **listk, *lenk;
} Plan;

/* A loop through conditions: `plan` is repeated until the new values of the discrete variables are the old ones. */
typedef struct {
    int plan, n, *var;
    int *follows; /* n by n: whether variable j follows from variable i without continuous ones in between */
    int early;     /* the first variables do not depend on the equations */
    int *logical;  /* true or false only */
    double *old, *other, *keep;
} Loop;

/* What a variable was in the past, for delay(...): the series of each step. */
typedef struct {
    int source, n, room;
    double first, *begin, *origin, *coef;
    int steady; /* the source changes at events only */
} History;

/* Functions that only the caller can compute: the value of call number i. */
typedef void (*Callback)(int);

typedef struct Model Model;

/* A function that is a formula for the present arguments, with a model of its own: see trace.py. When it takes another
 * course, the caller gives another model. */
typedef struct {
    Model *sub;
    int plan, n, *here, *there;                     /* its arguments, here and in the other model */
    int n_fixed, *fixed, n_tests, *tests, n_results, *results;
    double *value, *expected;                        /* arguments and conditions for which the formula holds */
    double *when, *next, beyond;                     /* how far the last steps went beyond a change, relative */
    int order;                                       /* the highest that is there for the present arguments, or -1 */
} Link;

struct Model {
    int slots, orders;
    double *c; /* slots * orders */
    int n_ops;
    int *op, *out, *a, *b, *x, *y;
    int n_rel;
    double *hint, *mode, *scale, *noise;
    int *quiet, *rel_op;
    int live;
    int clock;
    int full; /* no memory is left for the past of delayed variables */
    double base; /* the usual value of `loose` */
    int attempt, unsettled; /* during an event: the round, and the step of a loop without a solution in this round */
    double loose; /* widens what counts as equal in conditions, when they do not settle */
    int n_curves;
    Curve *curves;
    int n_blocks;
    Block *blocks;
    int n_constraints;
    Constraint *constraints;
    int n_plans;
    Plan *plans;
    int n_loops;
    Loop *loops;
    int n_history;
    History *history;
    int n_chain, *chain_x, *chain_d;
    double *abs_tol;
    int n_watch, *watch; /* quantities whose series must hold for the whole step as well: results and what is compared */
    double *size, *floor_;
    double watch_tol, coarse, last_cut; /* see step_size */
    Callback call;
    int n_links, frozen, *link_of, *part_of; /* for each call its link or -1, and which of its results */
    Link *links;
    int failed; /* the block without a solution */
    long long singular; /* how many times a block left some unknowns open */
    double *poly;
};

#define C(s) (m->c + (size_t)(s) * m->orders)

static int *ints(const int *p, int n) {
    int *q = malloc((n > 0 ? n : 1) * sizeof(int));
    if (n > 0) memcpy(q, p, n * sizeof(int));
    return q;
}

static double *reals(const double *p, int n) {
    double *q = calloc(n > 0 ? n : 1, sizeof(double));
    if (n > 0 && p) memcpy(q, p, n * sizeof(double));
    return q;
}

/* ------------------------------------------------------------------------------------------------ building */

API Model *pm_new(int slots, int orders, int n_ops, const int *op, const int *out, const int *a, const int *b, const int *x,
                  const int *y, int n_rel, const int *quiet, Callback call) {
    Model *m = calloc(1, sizeof(Model));
    m->slots = slots;
    m->orders = orders;
    m->c = calloc((size_t)slots * orders, sizeof(double));
    m->n_ops = n_ops;
    m->op = ints(op, n_ops), m->out = ints(out, n_ops), m->a = ints(a, n_ops), m->b = ints(b, n_ops);
    m->x = ints(x, n_ops), m->y = ints(y, n_ops);
    m->n_rel = n_rel;
    m->hint = calloc(n_rel + 1, sizeof(double)), m->mode = calloc(n_rel + 1, sizeof(double));
    m->scale = calloc(n_rel + 1, sizeof(double)), m->noise = calloc(n_rel + 1, sizeof(double));
    m->quiet = ints(quiet, n_rel);
    m->rel_op = calloc(n_rel + 1, sizeof(int));
    for (int i = 0; i < n_rel; i++) m->rel_op[i] = -1;
    for (int i = 0; i < n_ops; i++)
        if (op[i] >= LT && (op[i] <= NE || op[i] == FLOOR || op[i] == CURVE || op[i] == HISTORY) && y[i] >= 0) m->rel_op[y[i]] = i;
    m->call = call;
    m->link_of = calloc(n_ops + 1, sizeof(int)), m->part_of = calloc(n_ops + 1, sizeof(int));
    for (int i = 0; i < n_ops; i++) m->link_of[i] = -1;
    m->poly = calloc(4 * orders + 8, sizeof(double));
    m->failed = -1;
    m->loose = m->base = 1.0;
    return m;
}

static void one_order(Model *m, Plan *p, int k);
API int pm_values_from(Model *m, int plan, int first);

static void clear_link(Link *l) {
    free(l->here), free(l->there), free(l->fixed), free(l->tests), free(l->results);
    free(l->value), free(l->expected), free(l->when), free(l->next);
}

static void freeze(Model *s, int on) {
    for (int r = 0; r < s->n_rel; r++) s->hint[r] = on ? s->mode[r] : NAN;
    s->live = !on;
}

/* The formula of link `number`, whose values for the present arguments are there. Without a model: there is none. */
API void pm_link(Model *m, int number, Model *sub, int plan, int n, const int *from, const int *to, int n_fixed, const int *fixed,
                 const double *value, int n_tests, const int *tests, const double *expected, int n_results, const int *results) {
    while (number >= m->n_links) {
        m->links = realloc(m->links, (m->n_links + 1) * sizeof(Link));
        memset(&m->links[m->n_links], 0, sizeof(Link));
        m->n_links++;
    }
    Link *l = &m->links[number];
    clear_link(l);
    int n_rel = sub ? sub->n_rel : 0;
    l->sub = sub, l->plan = plan, l->n = n, l->n_fixed = n_fixed, l->n_tests = n_tests, l->n_results = n_results;
    l->here = ints(from, n), l->there = ints(to, n), l->fixed = ints(fixed, n_fixed), l->tests = ints(tests, n_tests);
    l->results = ints(results, n_results);
    l->value = reals(value, n_fixed), l->expected = reals(expected, n_tests);
    l->when = calloc(n_rel + 1, sizeof(double)), l->next = calloc(n_rel + 1, sizeof(double));
    l->order = 0, l->beyond = 0.0;
    if (sub && m->frozen) freeze(sub, 1);
}

API void pm_link_call(Model *m, int call, int number, int part) { m->link_of[call] = number, m->part_of[call] = part; }

/* Whether the values of a link's results are there for the present arguments. */
static int started(Model *m, Link *l) {
    Model *s = l->sub;
    if (!s) return 0;
    for (int i = 0; i < l->n_fixed; i++)
        if (C(l->fixed[i])[0] != l->value[i]) return 0;
    int same = l->order >= 0;
    for (int i = 0; i < l->n; i++) {
        double v = C(l->here[i])[0], *x = s->c + (size_t)l->there[i] * s->orders;
        if (!isfinite(v)) return 0;
        if (x[0] != v) same = 0;
        x[0] = v;
    }
    if (same) return 1;
    l->order = -1;
    if (!m->frozen) freeze(s, 0);
    if (pm_values_from(s, l->plan, 0)) return 0;
    if (!m->frozen)
        for (int i = 0; i < l->n_tests; i++)
            if (s->c[(size_t)l->tests[i] * s->orders] != l->expected[i]) return 0;
    l->order = 0;
    return 1;
}

static void call0(Model *m, int x, int out) {
    int i = m->link_of[x];
    if (i >= 0) {
        Link *l = &m->links[i];
        if (m->part_of[x] < l->n_results && started(m, l)) {
            C(out)[0] = l->sub->c[(size_t)l->results[m->part_of[x]] * l->sub->orders];
            return;
        }
    }
    m->call(x);
}

static void callk(Model *m, int x, int out, int k) {
    int i = m->link_of[x];
    if (i < 0 || !m->links[i].sub || m->links[i].order < 0 || m->part_of[x] >= m->links[i].n_results) {
        C(out)[k] = NAN;
        return;
    }
    Link *l = &m->links[i];
    Model *s = l->sub;
    int same = l->order >= k;
    for (int j = 0; j < l->n; j++) {
        double v = C(l->here[j])[k], *a = s->c + (size_t)l->there[j] * s->orders;
        if (a[k] != v) same = 0;
        a[k] = v;
    }
    if (!same) {
        one_order(s, &s->plans[l->plan], k);
        l->order = k;
    }
    C(out)[k] = s->c[(size_t)l->results[m->part_of[x]] * s->orders + k];
}

/* The course of each function: the one at the beginning of a step stays for the whole step (`on`), or it follows from the
 * values. */
static void freeze_links(Model *m, int on) {
    m->frozen = on;
    for (int i = 0; i < m->n_links; i++)
        if (m->links[i].sub) freeze(m->links[i].sub, on);
}

API double *pm_coefficients(Model *m) { return m->c; }
API double *pm_hint(Model *m) { return m->hint; }
API double *pm_mode(Model *m) { return m->mode; }
API double *pm_scale(Model *m) { return m->scale; }
API double *pm_noise(Model *m) { return m->noise; }
API void pm_loosen(Model *m, double factor) { m->loose = m->base = factor; }
API void pm_live(Model *m, int live) { m->live = live; }
API int pm_failed(Model *m) { return m->failed; }
API long long pm_singular(Model *m) { return m->singular; }

API void pm_curve(Model *m, int n, int n_breaks, const double *breaks, const double *coeffs, int extrapolation, int constant,
                  double start, double shift, double period) {
    m->curves = realloc(m->curves, (m->n_curves + 1) * sizeof(Curve));
    Curve *c = &m->curves[m->n_curves++];
    c->n = n, c->n_breaks = n_breaks, c->extrapolation = extrapolation, c->constant = constant;
    c->start = start, c->shift = shift, c->period = period;
    c->breaks = reals(breaks, n_breaks), c->coeffs = reals(coeffs, 4 * n);
}

API int pm_block(Model *m, int n, const int *unknown, const int *residual, int nnz, const int *row, const int *col, const int *entry,
                 int n0, const int *ops0, int nj, const int *opsj, int nk, const int *opsk, int nd, const int *opsd, int is_linear,
                 const double *nominal, int sweep) {
    m->blocks = realloc(m->blocks, (m->n_blocks + 1) * sizeof(Block));
    Block *b = &m->blocks[m->n_blocks];
    memset(b, 0, sizeof(Block));
    b->n = n, b->nnz = nnz, b->is_linear = is_linear;
    b->unknown = ints(unknown, n), b->residual = ints(residual, n);
    b->row = ints(row, nnz), b->col = ints(col, nnz), b->entry = ints(entry, nnz);
    b->n0 = n0, b->nj = nj, b->nk = nk, b->nd = nd;
    b->ops0 = ints(ops0, n0), b->opsj = ints(opsj, nj), b->opsk = ints(opsk, nk), b->opsd = ints(opsd, nd);
    b->nominal = reals(nominal, n);
    b->f = calloc(n, sizeof(double)), b->du = calloc(n, sizeof(double)), b->keep = calloc(n, sizeof(double));
    b->lu.n = n;
    b->sweep = sweep;
    return m->n_blocks++;
}

API int pm_constraint(Model *m, int count, int n, const int *state, const int *residual, int nnz, const int *row, const int *col,
                      const int *entry, int n0, const int *ops0, int nj, const int *opsj, const double *weight) {
    m->constraints = realloc(m->constraints, (m->n_constraints + 1) * sizeof(Constraint));
    Constraint *q = &m->constraints[m->n_constraints];
    memset(q, 0, sizeof(Constraint));
    q->n = n, q->m = count, q->nnz = nnz;
    q->state = ints(state, n), q->residual = ints(residual, count);
    q->row = ints(row, nnz), q->col = ints(col, nnz), q->entry = ints(entry, nnz);
    q->n0 = n0, q->nj = nj;
    q->ops0 = ints(ops0, n0), q->opsj = ints(opsj, nj);
    q->weight = reals(weight, n);
    q->a = calloc((size_t)count * (count + n), sizeof(double)), q->f = calloc(count, sizeof(double));
    return m->n_constraints++;
}

API int pm_history(Model *m, int source, int steady) {
    m->history = realloc(m->history, (m->n_history + 1) * sizeof(History));
    History *h = &m->history[m->n_history];
    memset(h, 0, sizeof(History));
    h->source = source, h->steady = steady;
    return m->n_history++;
}

API void pm_history_clear(Model *m) {
    for (int i = 0; i < m->n_history; i++) m->history[i].n = 0, m->history[i].first = C(m->history[i].source)[0];
}

static void displace(double *p, int n, double shift);

static void remember(Model *m, double begin, double origin, double end) {
    const int K = m->orders;
    for (int i = 0; i < m->n_history; i++) {
        History *h = &m->history[i];
        const double *c = C(h->source);
        if (h->n) { /* the piece before may describe this step as well */
            double *p = m->poly, reach = fmax(fabs(end - origin), fabs(begin - origin)), diff = 0.0, size = 0.0, f = 1.0;
            memcpy(p, h->coef + (size_t)(h->n - 1) * K, K * sizeof(double));
            displace(p, K, origin - h->origin[h->n - 1]);
            for (int k = 0; k < K; k++, f *= reach) diff += fabs(p[k] - c[k]) * f, size += fabs(c[k]) * f;
            if (diff <= 1e-13 * size) continue;
        }
        if (h->n == h->room) {
            const size_t room = 2 * h->room + 64;
            double *a = realloc(h->begin, room * sizeof(double)), *b, *d;
            if (a) h->begin = a;
            if ((b = realloc(h->origin, room * sizeof(double)))) h->origin = b;
            if ((d = realloc(h->coef, room * m->orders * sizeof(double)))) h->coef = d;
            if (!a || !b || !d) { /* no memory: the run ends */
                m->full = 1;
                return;
            }
            h->room = (int)room;
        }
        h->begin[h->n] = begin, h->origin[h->n] = origin;
        memcpy(h->coef + (size_t)h->n * m->orders, C(h->source), m->orders * sizeof(double));
        h->n++;
    }
}

API int pm_loop(Model *m, int plan, int n, const int *var, const int *follows, int early, const int *logical) {
    m->loops = realloc(m->loops, (m->n_loops + 1) * sizeof(Loop));
    Loop *l = &m->loops[m->n_loops];
    l->plan = plan, l->n = n, l->var = ints(var, n), l->follows = ints(follows, n * n), l->old = calloc(3 * n + 3, sizeof(double));
    l->other = l->old + n + 1, l->keep = l->other + n + 1, l->early = early, l->logical = ints(logical, n);
    return m->n_loops++;
}

/* kind 0: operations, given by offset and length in `pool` for order 0 and for the others; 1: arg <- value; 2: block;
 * 3: loop */
API int pm_plan(Model *m, int steps, const int *kind, const int *arg, const int *from0, const int *len0, const int *fromk,
                const int *lenk, const int *pool) {
    m->plans = realloc(m->plans, (m->n_plans + 1) * sizeof(Plan));
    Plan *p = &m->plans[m->n_plans];
    p->steps = steps;
    p->kind = ints(kind, steps), p->arg = ints(arg, steps);
    p->len0 = ints(len0, steps), p->lenk = ints(lenk, steps);
    p->list0 = calloc(steps + 1, sizeof(int *)), p->listk = calloc(steps + 1, sizeof(int *));
    for (int i = 0; i < steps; i++) {
        p->list0[i] = ints(pool + from0[i], kind[i] == 0 ? len0[i] : 0);
        p->listk[i] = ints(pool + fromk[i], kind[i] == 0 ? lenk[i] : 0);
        if (kind[i] == 1) p->list0[i][0] = from0[i];
    }
    return m->n_plans++;
}

API void pm_chain(Model *m, int n, const int *x, const int *d, const double *abs_tol) {
    m->n_chain = n;
    m->chain_x = ints(x, n), m->chain_d = ints(d, n), m->abs_tol = reals(abs_tol, n);
}

API void pm_watch(Model *m, int n, const int *slots, const double *floors, double tol) {
    m->n_watch = n;
    m->watch = ints(slots, n), m->floor_ = reals(floors, n), m->size = calloc(n + 1, sizeof(double)), m->watch_tol = tol;
}

static void lu_free(Factor *f) {
    free(f->row_of), free(f->col_of), free(f->start), free(f->diag), free(f->col), free(f->val), free(f->where), free(f->work);
    free(f->dense), free(f->dense_row), free(f->dense_col);
    f->dense = NULL, f->dense_row = f->dense_col = NULL;
    f->row_of = f->col_of = f->start = f->diag = f->col = f->where = NULL;
    f->val = f->work = NULL;
    f->ready = 0;
}

API void pm_free(Model *m) {
    if (!m) return;
    for (int i = 0; i < m->n_blocks; i++) {
        Block *b = &m->blocks[i];
        free(b->unknown), free(b->residual), free(b->row), free(b->col), free(b->entry), free(b->ops0), free(b->opsj);
        free(b->opsk), free(b->opsd), free(b->nominal), free(b->f), free(b->du), free(b->keep);
        lu_free(&b->lu);
    }
    for (int i = 0; i < m->n_constraints; i++) {
        Constraint *q = &m->constraints[i];
        free(q->state), free(q->residual), free(q->row), free(q->col), free(q->entry), free(q->ops0), free(q->opsj);
        free(q->weight), free(q->a), free(q->f);
    }
    for (int i = 0; i < m->n_plans; i++) {
        Plan *p = &m->plans[i];
        for (int k = 0; k < p->steps; k++) free(p->list0[k]), free(p->listk[k]);
        free(p->kind), free(p->arg), free(p->len0), free(p->lenk), free(p->list0), free(p->listk);
    }
    for (int i = 0; i < m->n_loops; i++) free(m->loops[i].var), free(m->loops[i].follows), free(m->loops[i].logical), free(m->loops[i].old);
    free(m->loops);
    for (int i = 0; i < m->n_history; i++) free(m->history[i].begin), free(m->history[i].origin), free(m->history[i].coef);
    free(m->history);
    for (int i = 0; i < m->n_curves; i++) free((void *)m->curves[i].breaks), free((void *)m->curves[i].coeffs);
    free(m->blocks), free(m->constraints), free(m->plans), free(m->curves), free(m->c), free(m->op), free(m->out), free(m->a);
    free(m->b), free(m->x), free(m->y), free(m->hint), free(m->mode), free(m->scale), free(m->noise), free(m->quiet), free(m->rel_op);
    free(m->chain_x), free(m->chain_d), free(m->abs_tol), free(m->poly), free(m->link_of), free(m->part_of);
    for (int i = 0; i < m->n_links; i++) clear_link(&m->links[i]);
    free(m->links);
    free(m->watch), free(m->size), free(m->floor_), free(m);
}

/* ------------------------------------------------------------------------------------------------- curves */

static int upper(const double *x, int n, double u) { /* how many of x are <= u */
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (x[mid] <= u) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static double curve_piece(const Curve *c, double u) {
    if (u < c->start) return -2.0 - 1e9;
    u -= c->shift;
    double first = c->breaks[0], last = c->breaks[c->n_breaks - 1];
    if (c->extrapolation == 3 && c->period > 0) {
        double turns = floor((u - first) / c->period);
        u -= turns * c->period;
        int k = upper(c->breaks, c->n_breaks, u) - 1;
        if (k > c->n - 1) k = c->n - 1;
        if (k < 0) k = 0;
        return k + turns * c->n;
    }
    if (u < first) return -1.0;
    if (u >= last) return c->n;
    return upper(c->breaks, c->n_breaks, u) - 1;
}

/* where the piece begins and ends, its origin and its coefficients */
static void curve_data(const Curve *c, double k, double *lo, double *hi, double *origin, double *p) {
    p[0] = p[1] = p[2] = p[3] = 0.0;
    *lo = -INFINITY, *hi = INFINITY, *origin = 0.0;
    if (k < -1e8) {
        *hi = c->start;
        return;
    }
    if (c->extrapolation == 3 && c->period > 0) {
        double turns = floor(k / c->n), base = turns * c->period + c->shift;
        int i = (int)(k - turns * c->n);
        memcpy(p, c->coeffs + 4 * i, 4 * sizeof(double));
        *origin = c->breaks[i] + base;
        *lo = *origin > c->start ? *origin : c->start;
        *hi = c->breaks[i + 1 < c->n_breaks ? i + 1 : c->n_breaks - 1] + base;
        return;
    }
    if (k >= 0 && k < c->n) {
        int i = (int)k;
        memcpy(p, c->coeffs + 4 * i, 4 * sizeof(double));
        *origin = *lo = c->breaks[i] + c->shift;
        *hi = c->breaks[i + 1 < c->n_breaks ? i + 1 : c->n_breaks - 1] + c->shift;
    } else {
        double slope;
        if (k < 0) {
            *origin = *hi = c->breaks[0] + c->shift;
            p[0] = c->coeffs[0], slope = c->coeffs[1];
        } else {
            const double *q = c->coeffs + 4 * (c->n - 1);
            double last = c->breaks[c->n_breaks - 1], h = c->n_breaks > c->n ? last - c->breaks[c->n - 1] : 0.0;
            *origin = *lo = last + c->shift;
            p[0] = q[0] + h * (q[1] + h * (q[2] + h * q[3]));
            slope = q[1] + h * (2 * q[2] + 3 * h * q[3]);
        }
        p[1] = c->extrapolation == 1 || c->constant ? 0.0 : slope;
        if (c->extrapolation == 4) p[0] = NAN;
    }
    if (*lo < c->start) *lo = c->start;
}

/* the borders of a piece of the past; piece -1 is the time before the beginning */
static void history_borders(const History *h, int k, double *lo, double *hi) {
    *lo = k < 0 ? -INFINITY : h->begin[k];
    *hi = k + 1 < h->n ? h->begin[k + 1] : INFINITY;
}

/* --------------------------------------------------------------------------------------------- operations */

static inline double relation(Model *m, int op, double a, double b, int r) {
    if (r >= 0) {
        if (!m->live) return m->mode[r] = m->hint[r];
        double d = fabs(a - b), s = m->scale[r];
        if ((d <= 1e-12 * s * m->loose || d <= m->noise[r] * m->loose) && m->hint[r] >= 0) return m->mode[r] = m->hint[r];
    }
    int v = op == LT ? a < b : op == LE ? a <= b : op == GT ? a > b : op == GE ? a >= b : op == EQ ? a == b : a != b;
    if (r >= 0 && fabs(a - b) <= 4.5e-16 * fabs(a)) v = op == LE || op == GE || op == EQ; /* 0.1*3 is 0.3 */
    if (r >= 0) m->mode[r] = v;
    return v;
}

static double integral0(int code, double a) {
    switch (code) {
    case 1: return atan(a);
    case 2: return asin(a);
    case 3: return acos(a);
    case 4: return asinh(a);
    case 5: return acosh(a);
    case 6: return atanh(a);
    case 7: return erf(a);
    case 8: return erfc(a);
    case 9: return log10(a);
    }
    return NAN;
}

/* Operations that depend on a condition, at order 0: floor, a piece of a table, a step of the past. The coefficients of a
 * piece go to `to`. */
static double floor0(Model *m, double u, int y) {
    double r = floor(u);
    if (y >= 0) {
        double h = m->hint[y], tol = 1e-12 * m->scale[y];
        if (!m->live || fabs(u - h) <= tol || fabs(u - h - 1.0) <= tol) r = h;
        m->mode[y] = r;
    }
    return r;
}

static double curve0(Model *m, double u, int x, int y, double *to) {
    const Curve *w = &m->curves[x];
    double lo, hi, origin, p[4], k;
    if (m->live) {
        k = curve_piece(w, u);
        double h = m->hint[y], tol = 1e-12 * m->scale[y];
        if (k != h && h == h) {
            curve_data(w, h, &lo, &hi, &origin, p);
            if (fabs(u - lo) <= tol || fabs(u - hi) <= tol) k = h;
        }
    } else
        k = m->hint[y];
    m->mode[y] = k;
    curve_data(w, k, &lo, &hi, &origin, p);
    for (int j = 0; j < 4; j++) to[j * m->orders] = p[j];
    return origin;
}

static double history0(Model *m, double u, int x, int y, double *to) {
    const int K = m->orders;
    const History *w = &m->history[x];
    double lo, hi;
    int k = isnan(m->hint[y]) ? -1 : (int)m->hint[y];
    if (m->live) {
        k = upper(w->begin, w->n, u) - 1;
        if (!isnan(m->hint[y]) && m->hint[y] != k && m->hint[y] < w->n) {
            history_borders(w, (int)m->hint[y], &lo, &hi);
            double tol = 1e-12 * m->scale[y];
            if (fabs(u - lo) <= tol || fabs(u - hi) <= tol) k = (int)m->hint[y];
        }
    }
    if (k >= w->n) k = w->n - 1;
    m->mode[y] = k;
    for (int j = 0; j < K; j++) to[j * K] = k < 0 ? (j == 0 ? w->first : 0.0) : w->coef[(size_t)k * K + j];
    return k < 0 ? 0.0 : w->origin[k];
}

/* order 0: the values themselves */
static void eval0(Model *m, const int *list, int n) {
    const int K = m->orders;
    double *c = m->c;
#define V(s) c[(size_t)(s) * K]
    for (int q = 0; q < n; q++) {
        const int i = list[q], op = m->op[i], out = m->out[i], a = m->a[i], b = m->b[i], x = m->x[i], y = m->y[i];
        double r;
        switch (op) {
        case ADD: r = V(a) + V(b); break;
        case SUB: r = V(a) - V(b); break;
        case NEG: r = -V(a); break;
        case MUL: case SCALE:
            r = V(a) * V(b);
            if (r != r && (V(a) == 0.0 || V(b) == 0.0)) r = 0.0; /* the slope of a branch that does not apply */
            break;
        case DIV: case DIVS: r = V(a) / V(b); break;
        case SQR: r = V(a) * V(a); break;
        case SQRT: r = sqrt(V(a)); break;
        case POWC: r = pow(V(a), V(b)); break;
        case POW: r = x ? atan2(V(a), V(b)) : pow(V(a), V(b)); break;
        case EXP: r = exp(V(a)); break;
        case LOG: r = log(V(a)); break;
        case SINCOS: V(out + 1) = cos(V(a)); r = sin(V(a)); break;
        case SINHCOSH: V(out + 1) = cosh(V(a)); r = sinh(V(a)); break;
        case TAN: r = tan(V(a)); V(out + 1) = 1.0 + r * r; break;
        case TANH: r = tanh(V(a)); V(out + 1) = 1.0 - r * r; break;
        case INTEG: r = integral0(x, V(a)); break;
        case ATAN2: r = atan2(V(a) > 0.0 ? V(a) : 0.0, V(b)); break; /* for V(a) >= 0, by decision of a condition */
        case ATAN2N: r = atan2(V(a) < 0.0 ? V(a) : -0.0, V(b)); break;
        case IF: r = V(a) != 0.0 ? V(b) : V(x); break;
        case COPY: r = V(a); break;
        case LT: case LE: case GT: case GE: case EQ: case NE: r = relation(m, op, V(a), V(b), y); break;
        case NOT: r = V(a) == 0.0; break;
        case AND: r = V(a) != 0.0 && V(b) != 0.0; break;
        case OR: r = V(a) != 0.0 || V(b) != 0.0; break;
        case FLOOR: r = floor0(m, V(a), y); break;
        case CURVE: r = curve0(m, V(a), x, y, &V(out + 1)); break;
        case HISTORY: r = history0(m, V(a), x, y, &V(out + 1)); break;
        case CALL: call0(m, x, out); continue;
        default: r = NAN;
        }
        V(out) = r;
    }
#undef V
}

static inline double conv(const double *a, const double *b, int from, int to, int k) { /* sum of a[j] b[k - j] */
    double s = 0.0;
    for (int j = from; j <= to; j++) s += a[j] * b[k - j];
    return s;
}

static inline double slope(const double *a, const double *g, int k) { /* sum of j a[j] g[k - j] for j = 1..k */
    double s = 0.0;
    for (int j = 1; j <= k; j++) s += j * a[j] * g[k - j];
    return s;
}

static int is_zero(const double *a, int k) {
    for (int j = 0; j <= k; j++)
        if (a[j] != 0.0) return 0;
    return 1;
}

/* the coefficient of order k >= 1 */
static void evalk(Model *m, const int *list, int n, int k) {
    const int K = m->orders;
    double *c = m->c;
#define S(s) (c + (size_t)(s) * K)
    for (int q = 0; q < n; q++) {
        const int i = list[q];
        double *y = S(m->out[i]);
        const double *a = S(m->a[i]), *b = S(m->b[i]);
        switch (m->op[i]) {
        case ADD: y[k] = a[k] + b[k]; break;
        case SUB: y[k] = a[k] - b[k]; break;
        case NEG: y[k] = -a[k]; break;
        case COPY: y[k] = a[k]; break;
        case SCALE: y[k] = a[0] * b[k]; break;
        case MUL: y[k] = conv(a, b, 0, k, k); break;
        case SQR: {
            double s = 2.0 * conv(a, a, 0, (k - 1) / 2, k);
            if (k % 2 == 0) s += a[k / 2] * a[k / 2];
            y[k] = s;
            break;
        }
        case DIV: y[k] = (a[k] - conv(b, y, 1, k, k)) / b[0]; break;
        case DIVS: y[k] = a[k] / b[0]; break;
        case SQRT:
            if (y[0] == 0.0) y[k] = is_zero(a, k) ? 0.0 : NAN;
            else y[k] = (a[k] - conv(y, y, 1, k - 1, k)) / (2.0 * y[0]);
            break;
        case POWC: {
            double p = b[0], s = 0.0;
            if (a[0] == 0.0) {
                y[k] = is_zero(a, k) ? 0.0 : (p > k ? 0.0 : NAN);
                break;
            }
            for (int j = 0; j < k; j++) s += (p * (k - j) - j) * a[k - j] * y[j];
            y[k] = s / (k * a[0]);
            break;
        }
        case EXP: y[k] = slope(a, y, k) / k; break;
        case LOG: y[k] = 0.0, y[k] = (a[k] - slope(y, a, k) / k) / a[0]; break;
        case SINCOS: {
            double *z = y + K;
            double s = slope(a, z, k) / k, t = -slope(a, y, k) / k;
            y[k] = s, z[k] = t;
            break;
        }
        case SINHCOSH: {
            double *z = y + K;
            double s = slope(a, z, k) / k, t = slope(a, y, k) / k;
            y[k] = s, z[k] = t;
            break;
        }
        case TAN: case TANH: {
            double *z = y + K;
            y[k] = slope(a, z, k) / k;
            double s = conv(y, y, 0, k, k);
            z[k] = m->op[i] == TAN ? s : -s;
            break;
        }
        case INTEG: y[k] = slope(a, b, k) / k; break;
        case ATAN2: case ATAN2N: y[k] = (slope(a, S(m->x[i]), k) - slope(b, S(m->y[i]), k)) / k; break;
        case IF: y[k] = a[0] != 0.0 ? b[k] : S(m->x[i])[k]; break;
        case CALL: callk(m, m->x[i], m->out[i], k); break;
        default: break; /* constant between two events */
        }
    }
#undef S
}

/* ---------------------------------------------------------------------------------------- sparse matrices */

typedef struct {
    int n, room, *col;
    double *val;
} Row;

static double *row_find(Row *r, int col) {
    int lo = 0, hi = r->n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (r->col[mid] < col) lo = mid + 1;
        else hi = mid;
    }
    return lo < r->n && r->col[lo] == col ? r->val + lo : NULL;
}

static void row_put(Row *r, int col, double v) {
    int lo = 0, hi = r->n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (r->col[mid] < col) lo = mid + 1;
        else hi = mid;
    }
    if (lo < r->n && r->col[lo] == col) {
        r->val[lo] += v;
        return;
    }
    if (r->n == r->room) {
        r->room = 2 * r->room + 8;
        r->col = realloc(r->col, r->room * sizeof(int)), r->val = realloc(r->val, r->room * sizeof(double));
    }
    memmove(r->col + lo + 1, r->col + lo, (r->n - lo) * sizeof(int));
    memmove(r->val + lo + 1, r->val + lo, (r->n - lo) * sizeof(double));
    r->col[lo] = col, r->val[lo] = v, r->n++;
}

/* Order of elimination with little fill-in (Markowitz) and pivots of at least a tenth of their row. */
static int lu_analyse(Factor *f, int nnz, const int *row, const int *col, const double *value) {
    const int n = f->n;
    lu_free(f);
    Row *rows = calloc(n, sizeof(Row)), *low = calloc(n, sizeof(Row));
    int *count = calloc(n, sizeof(int)), *used = calloc(n, sizeof(int)), bad = 0;
    f->row_of = malloc(n * sizeof(int)), f->col_of = malloc(n * sizeof(int));
    for (int i = 0; i < nnz; i++) row_put(&rows[row[i]], col[i], value[i]);
    double *biggest = calloc(n, sizeof(double));
    for (int i = 0; i < n; i++)
        for (int j = 0; j < rows[i].n; j++) {
            count[rows[i].col[j]]++;
            if (fabs(rows[i].val[j]) > biggest[i]) biggest[i] = fabs(rows[i].val[j]);
        }
    for (int step = 0; step < n && !bad; step++) {
        int best = -1, at = -1;
        double cost = INFINITY, size = 0.0;
        for (int len = 1, seen = 0; len <= n && seen < 4; len++) {
            if ((double)(len - 1) * (len - 1) > cost && best >= 0) break;
            int more = 0;
            for (int i = 0; i < n; i++) {
                if (used[i] || rows[i].n > len) {
                    if (!used[i]) more = 1;
                    continue;
                }
                if (rows[i].n != len) continue;
                double top = 0.0;
                for (int j = 0; j < len; j++)
                    if (fabs(rows[i].val[j]) > top) top = fabs(rows[i].val[j]);
                if (!(top > 1e-14 * biggest[i]) || !isfinite(top)) {
                    bad = 1;
                    break;
                }
                for (int j = 0; j < len; j++) {
                    double v = fabs(rows[i].val[j]);
                    if (v < 0.1 * top) continue;
                    double now = (double)(len - 1) * (count[rows[i].col[j]] - 1);
                    if (now < cost || (now == cost && v / top > size)) cost = now, best = i, at = j, size = v / top;
                }
                seen++;
                if (cost == 0.0) break;
            }
            if (bad || cost == 0.0 || (!more && best >= 0)) break;
        }
        if (bad || best < 0) {
            bad = 1;
            break;
        }
        Row *p = &rows[best];
        int pc = p->col[at];
        double pivot = p->val[at];
        used[best] = 1;
        f->row_of[step] = best, f->col_of[step] = pc;
        for (int j = 0; j < p->n; j++) count[p->col[j]]--;
        for (int i = 0; i < n; i++) {
            if (used[i]) continue;
            Row *r = &rows[i];
            double *v = row_find(r, pc);
            if (!v) continue;
            double l = *v / pivot;
            int pos = (int)(v - r->val);
            memmove(r->col + pos, r->col + pos + 1, (r->n - pos - 1) * sizeof(int));
            memmove(r->val + pos, r->val + pos + 1, (r->n - pos - 1) * sizeof(double));
            r->n--;
            row_put(&low[i], step, l);
            for (int j = 0; j < p->n; j++) {
                if (p->col[j] == pc) continue;
                int before = r->n;
                row_put(r, p->col[j], -l * p->val[j]);
                count[p->col[j]] += r->n - before;
            }
        }
    }
    if (!bad) {
        int *place = malloc(n * sizeof(int)), total = 0;
        for (int i = 0; i < n; i++) place[f->col_of[i]] = i;
        for (int i = 0; i < n; i++) total += rows[i].n + low[i].n;
        f->start = malloc((n + 1) * sizeof(int)), f->diag = malloc(n * sizeof(int));
        f->col = malloc((total + 1) * sizeof(int)), f->val = calloc(total + 1, sizeof(double));
        f->work = calloc(2 * n + 1, sizeof(double));
        int pos = 0;
        for (int i = 0; i < n; i++) {
            Row *u = &rows[f->row_of[i]], *l = &low[f->row_of[i]];
            f->start[i] = pos;
            for (int j = 0; j < l->n; j++) f->col[pos++] = l->col[j];
            f->diag[i] = pos;
            f->col[pos++] = i;
            for (int j = 0; j < u->n; j++)
                if (place[u->col[j]] != i) f->col[pos++] = place[u->col[j]];
        }
        f->start[n] = pos;
        int *back = malloc(n * sizeof(int));
        for (int i = 0; i < n; i++) back[f->row_of[i]] = i;
        f->where = malloc((nnz + 1) * sizeof(int));
        for (int e = 0; e < nnz; e++) {
            int i = back[row[e]], j = place[col[e]];
            for (int k = f->start[i]; k < f->start[i + 1]; k++)
                if (f->col[k] == j) f->where[e] = k;
        }
        free(back), free(place);
        f->ready = 1;
    }
    for (int i = 0; i < n; i++) free(rows[i].col), free(rows[i].val), free(low[i].col), free(low[i].val);
    free(rows), free(low), free(count), free(used), free(biggest);
    return bad;
}

static int lu_refactor(Factor *f, int nnz, const double *value) {
    const int n = f->n;
    double *w = f->work;
    memset(f->val, 0, f->start[n] * sizeof(double));
    for (int e = 0; e < nnz; e++) f->val[f->where[e]] += value[e];
    for (int i = 0; i < n; i++) {
        double top = 0.0;
        for (int k = f->start[i]; k < f->start[i + 1]; k++) w[f->col[k]] = f->val[k];
        for (int k = f->start[i]; k < f->diag[i]; k++) {
            int p = f->col[k];
            double l = w[p] / f->val[f->diag[p]];
            w[p] = l;
            if (l != 0.0)
                for (int j = f->diag[p] + 1; j < f->start[p + 1]; j++) w[f->col[j]] -= l * f->val[j];
        }
        for (int k = f->start[i]; k < f->start[i + 1]; k++) {
            f->val[k] = w[f->col[k]];
            if (k >= f->diag[i] && fabs(f->val[k]) > top) top = fabs(f->val[k]);
            w[f->col[k]] = 0.0;
        }
        if (!(fabs(f->val[f->diag[i]]) > 1e-3 * top) || !isfinite(top)) return 1;
    }
    return 0;
}

/* A singular matrix: as many unknowns as there are independent equations are corrected, the others stay. */
static int dense_factor(Factor *f, int nnz, const int *row, const int *col, const double *value) {
    const int n = f->n;
    lu_free(f);
    double *a = f->dense = calloc((size_t)n * n + 1, sizeof(double));
    f->dense_row = malloc((n + 1) * sizeof(int)), f->dense_col = malloc((n + 1) * sizeof(int));
    f->work = calloc(2 * n + 1, sizeof(double));
    for (int e = 0; e < nnz; e++) {
        if (!isfinite(value[e])) return 1;
        a[(size_t)row[e] * n + col[e]] += value[e];
    }
    for (int i = 0; i < n; i++) {
        double top = 0.0;
        for (int j = 0; j < n; j++) top = fmax(top, fabs(a[(size_t)i * n + j]));
        f->work[i] = top > 0.0 ? 1.0 / top : 1.0; /* equations in comparable units */
        for (int j = 0; j < n; j++) a[(size_t)i * n + j] *= f->work[i];
        f->dense_row[i] = i, f->dense_col[i] = i;
    }
    for (int k = 0; k < n; k++) {
        int p = k, q = k;
        double top = 0.0;
        for (int i = k; i < n; i++)
            for (int j = k; j < n; j++)
                if (fabs(a[(size_t)i * n + j]) > top) top = fabs(a[(size_t)i * n + j]), p = i, q = j;
        if (top < 1e-10) break;
        if (p != k) {
            for (int j = 0; j < n; j++) {
                double t = a[(size_t)k * n + j];
                a[(size_t)k * n + j] = a[(size_t)p * n + j], a[(size_t)p * n + j] = t;
            }
            int t = f->dense_row[k];
            f->dense_row[k] = f->dense_row[p], f->dense_row[p] = t;
        }
        if (q != k) {
            for (int i = 0; i < n; i++) {
                double t = a[(size_t)i * n + k];
                a[(size_t)i * n + k] = a[(size_t)i * n + q], a[(size_t)i * n + q] = t;
            }
            int t = f->dense_col[k];
            f->dense_col[k] = f->dense_col[q], f->dense_col[q] = t;
        }
        for (int i = k + 1; i < n; i++) {
            double l = a[(size_t)i * n + k] /= a[(size_t)k * n + k];
            if (l != 0.0)
                for (int j = k + 1; j < n; j++) a[(size_t)i * n + j] -= l * a[(size_t)k * n + j];
        }
        f->rank = k + 1;
    }
    f->ready = 2;
    return 0;
}

static int lu_factor(Factor *f, int nnz, const int *row, const int *col, const double *value) {
    if (f->ready == 1 && !lu_refactor(f, nnz, value)) return 0;
    if (!lu_analyse(f, nnz, row, col, value) && !lu_refactor(f, nnz, value)) return 0;
    f->rank = 0;
    return dense_factor(f, nnz, row, col, value);
}

static void lu_solve(Factor *f, const double *rhs, double *x) {
    const int n = f->n;
    if (f->ready == 2) {
        double *w = f->work + n, *a = f->dense;
        const int r = f->rank;
        for (int i = 0; i < r; i++) {
            double s = rhs[f->dense_row[i]] * f->work[f->dense_row[i]];
            for (int k = 0; k < i; k++) s -= a[(size_t)i * n + k] * w[k];
            w[i] = s;
        }
        for (int i = r - 1; i >= 0; i--) {
            double s = w[i];
            for (int k = i + 1; k < r; k++) s -= a[(size_t)i * n + k] * w[k];
            w[i] = s / a[(size_t)i * n + i];
        }
        for (int i = 0; i < n; i++) x[f->dense_col[i]] = i < r ? w[i] : 0.0;
        return;
    }
    double *w = f->work + n;
    for (int i = 0; i < n; i++) {
        double s = rhs[f->row_of[i]];
        for (int k = f->start[i]; k < f->diag[i]; k++) s -= f->val[k] * w[f->col[k]];
        w[i] = s;
    }
    for (int i = n - 1; i >= 0; i--) {
        double s = w[i];
        for (int k = f->diag[i] + 1; k < f->start[i + 1]; k++) s -= f->val[k] * w[f->col[k]];
        w[i] = s / f->val[f->diag[i]];
    }
    for (int i = 0; i < n; i++) x[f->col_of[i]] = w[i];
}

/* a matrix for tests and for other parts of the program */
API int pm_sparse_solve(int n, int nnz, const int *row, const int *col, const double *value, const double *rhs, double *x) {
    Factor f;
    memset(&f, 0, sizeof f);
    f.n = n;
    int bad = lu_factor(&f, nnz, row, col, value);
    if (!bad) lu_solve(&f, rhs, x);
    int fill = bad || f.ready == 2 ? -1 : f.start[n];
    lu_free(&f);
    return fill;
}

/* ------------------------------------------------------------------------------------------------- blocks */

static double residual(Model *m, Block *b, const double *row_max) {
    double worst = 0.0;
    if (b->sweep >= 0) {
        Plan *p = &m->plans[b->sweep];
        for (int i = 0; i < p->steps; i++) {
            if (p->kind[i] == 0) eval0(m, p->list0[i], p->len0[i]);
            else C(p->arg[i])[0] = C(p->list0[i][0])[0];
        }
    }
    eval0(m, b->ops0, b->n0);
    for (int i = 0; i < b->n; i++) {
        double r = C(b->residual[i])[0];
        b->f[i] = r;
        r = fabs(r) / (row_max && row_max[i] > 0 ? row_max[i] : 1.0);
        if (!(r <= worst)) worst = r;
    }
    return worst;
}

/* Newton's method for the values; the factors stay for the higher orders */
static int solve0(Model *m, Block *b) {
    const int n = b->n;
    double *value = malloc((b->nnz + n) * sizeof(double)), *row_max = value + b->nnz;
    double before = INFINITY, norm = residual(m, b, NULL);
    int bad = 1;
    for (int it = 0; it < 60; it++) {
        if (it == 0 || !b->is_linear) {
            eval0(m, b->opsj, b->nj);
            for (int i = 0; i < n; i++) row_max[i] = 0.0;
            for (int e = 0; e < b->nnz; e++) {
                value[e] = C(b->entry[e])[0];
                int i = b->row[e];
                if (fabs(value[e]) > row_max[i]) row_max[i] = fabs(value[e]);
            }
            if (lu_factor(&b->lu, b->nnz, b->row, b->col, value)) break;
        }
        norm = 0.0;
        for (int i = 0; i < n; i++) {
            double r = fabs(b->f[i]) / (row_max[i] > 0 ? row_max[i] : 1.0);
            if (!(r <= norm)) norm = r;
        }
        if (!isfinite(norm)) break;
        lu_solve(&b->lu, b->f, b->du);
        double size = 0.0;
        for (int i = 0; i < n; i++) {
            double *u = C(b->unknown[i]);
            b->keep[i] = u[0];
            double r = fabs(b->du[i]) / (fabs(u[0]) + b->nominal[i]);
            if (!(r <= size)) size = r;
        }
        if (!isfinite(size)) break;
        double part = 1.0, now = 0.0;
        for (int half = 0; half < 12; half++, part *= 0.5) {
            for (int i = 0; i < n; i++) C(b->unknown[i])[0] = b->keep[i] - part * b->du[i];
            now = residual(m, b, row_max);
            if (isfinite(now) && (now <= norm * (1.0 - 0.1 * part) || size < 1e-7 || b->is_linear)) break;
        }
        if (!isfinite(now)) break;
        if (b->lu.ready == 2 && size < 1e-9) { /* the equations that were left out must hold too */
            bad = !(now < 1e-9 * (1.0 + b->n));
            if (!bad) m->singular++;
            break;
        }
        if (size <= 4e-16 || (size < 1e-7 && size >= 0.2 * before) || (size < 1e-9 && !b->is_linear)) {
            bad = 0;
            break;
        }
        before = size;
        if (b->is_linear && it >= 4) {
            bad = size > 1e-6;
            break;
        }
    }
    free(value);
    if (bad) m->failed = (int)(b - m->blocks);
    return bad;
}

static int solvek(Model *m, Block *b, int k) {
    const int n = b->n;
    for (int i = 0; i < n; i++) C(b->unknown[i])[k] = 0.0;
    evalk(m, b->opsk, b->nk, k);
    for (int i = 0; i < n; i++) b->f[i] = C(b->residual[i])[k];
    lu_solve(&b->lu, b->f, b->du);
    for (int i = 0; i < n; i++) C(b->unknown[i])[k] = -b->du[i];
    evalk(m, b->opsd, b->nd, k);
    return 0;
}

API int pm_values_from(Model *m, int plan, int first);

static int other_than(double a, double b) { return a != b && !(isnan(a) && isnan(b)); }

/* All combinations of the values `old` and `other` of the variables in `free`: 0 if one of them agrees with itself. */
static int try_all(Model *m, Loop *l, int q, const int *free_, double *before) {
    const size_t all = (size_t)m->slots * m->orders;
    static const double loose[] = {1.0, 0.0, 1e3, 1e6};
    for (int g = 0; g < 4; g++) {
        m->loose = loose[g] > m->base || g == 1 ? loose[g] : m->base;
        for (unsigned mask = 0; mask < 1u << q; mask++) {
            for (int i = 0; i < q; i++) C(l->var[free_[i]])[0] = mask >> i & 1 ? l->other[free_[i]] : l->keep[free_[i]];
            for (int round = 0; round < 4; round++) {
                for (int i = 0; i < l->n; i++) l->old[i] = C(l->var[i])[0];
                if (pm_values_from(m, l->plan, 0)) {
                    memcpy(m->c, before, all * sizeof(double)); /* unknowns without a meaning would spoil what follows */
                    break;
                }
                int changed = 0, free_changed = 0;
                for (int i = 0; i < l->n; i++) changed += other_than(l->old[i], C(l->var[i])[0]);
                if (!changed) return 0;
                for (int i = 0; i < q; i++) free_changed += other_than(l->old[free_[i]], C(l->var[free_[i]])[0]);
                if (free_changed) break;
            }
        }
    }
    return 1;
}

static int solve_loop(Model *m, Loop *l) {
    enum { SOME = 10, ROUNDS = 13 };
    int free_[SOME], q = 0, many = 0, failed = 0;
    const size_t all = (size_t)m->slots * m->orders;
    for (int i = 0; i < l->n; i++) l->other[i] = NAN;
    double *before = NULL;
    for (int it = 0; it < ROUNDS; it++) {
        int changed = 0;
        for (int i = 0; i < l->n; i++) l->old[i] = C(l->var[i])[0];
        if (!before && it > 3) {
            before = malloc(all * sizeof(double));
            memcpy(before, m->c, all * sizeof(double));
        }
        if (pm_values_from(m, l->plan, 0)) {
            failed = 1;
            break;
        }
        for (int i = 0; i < l->n; i++) {
            double v = C(l->var[i])[0];
            if (!other_than(v, l->old[i])) continue;
            changed = 1;
            if (it > 3 && i >= l->early) l->other[i] = v, l->keep[i] = l->old[i];
        }
        if (!changed) {
            free(before);
            return 0;
        }
    }
    for (int i = l->early; i < l->n; i++) {
        if (failed && l->logical[i]) l->keep[i] = l->old[i], l->other[i] = l->old[i] == 0.0;
        if (!isnan(l->other[i]) || (failed && l->logical[i])) {
            if (q < SOME) free_[q++] = i;
            else many = 1;
        }
    }
    int bad = 1;
    if (q && !many) {
        if (!before) {
            before = malloc(all * sizeof(double));
            memcpy(before, m->c, all * sizeof(double));
        }
        bad = try_all(m, l, q, free_, before);
        m->loose = m->base;
        if (bad) memcpy(m->c, before, all * sizeof(double));
    }
    free(before);
    if (!bad) return 0;
    const int most = 64 + 4 * l->n + (m->attempt & 1);
    for (int it = 0; it < most; it++) {
        for (int i = 0; i < l->n; i++) l->old[i] = C(l->var[i])[0];
        if (pm_values_from(m, l->plan, 0)) break;
        if (it == most - 1 && m->attempt) bad = -1;
        int first = -1;
        for (int i = 0; i < l->n; i++) {
            double *v = C(l->var[i]), o = l->old[i];
            if (v[0] == o || (isnan(v[0]) && isnan(o))) continue;
            if (first < 0) first = i;
            else if (it > 12 && !l->follows[first * l->n + i]) v[0] = o; /* one at a time, against going round in circles */
        }
        if (first < 0) {
            bad = 0;
            break;
        }
        /* rounding may hide the solution: compare exactly for a while, then with more and more tolerance */
        if (it == 16) m->loose = 0.0;
        else if (it == 28) m->loose = 2.0 * m->base;
        else if (it > 28 && m->loose < 1e6) m->loose *= 2.0;
    }
    m->loose = m->base;
    return bad;
}

/* all values, from the states; 0, or one more than the number of the step that found no solution */
API int pm_values_from(Model *m, int plan, int first) {
    Plan *p = &m->plans[plan];
    for (int i = first; i < p->steps; i++) {
        int kind = p->kind[i];
        if (kind == 0) eval0(m, p->list0[i], p->len0[i]);
        else if (kind == 1) C(p->arg[i])[0] = C(p->list0[i][0])[0];
        else if (kind == 2) {
            if (solve0(m, &m->blocks[p->arg[i]])) return i + 1;
        } else {
            int bad = solve_loop(m, &m->loops[p->arg[i]]);
            if (bad > 0) return i + 1;
            if (bad < 0) m->unsettled = i + 1;
        }
    }
    return 0;
}

API int pm_values(Model *m, int plan) { return pm_values_from(m, plan, 0); }

/* f and its derivatives, dense by rows, at the present values, which stay as they are: for solvers outside */
API void pm_residual(Model *m, int block, double *f, double *jacobian) {
    Block *b = &m->blocks[block];
    const int sweep = b->sweep;
    b->sweep = -1;
    residual(m, b, NULL);
    b->sweep = sweep;
    memcpy(f, b->f, b->n * sizeof(double));
    if (!jacobian) return;
    eval0(m, b->opsj, b->nj);
    memset(jacobian, 0, (size_t)b->n * b->n * sizeof(double));
    for (int e = 0; e < b->nnz; e++) jacobian[(size_t)b->row[e] * b->n + b->col[e]] += C(b->entry[e])[0];
}

/* The values at an event: repeated with the new previous values until nothing changes (8.6). `flags` are the slots that
 * are true in the first round only. Some elements of friction have a consistent state only after pre(...) has changed:
 * a loop that finds none passes its last values on to the next round.
 * Returns 0, the number of the failed step + 1, or -1 if it goes on for ever. */
API int pm_event(Model *m, int plan, int n_pre, const int *pre, const int *now, int n_reinit, const int *active, const int *state,
                 const int *value, int n_flags, const int *flags, int *rounds) {
    double *fresh = malloc((n_reinit + 1) * sizeof(double));
    int bad = 0;
    for (*rounds = 1;; ++*rounds) {
        m->attempt = *rounds, m->unsettled = 0;
        if ((bad = pm_values_from(m, plan, 0))) break;
        int changed = m->unsettled;
        for (int i = 0; i < n_reinit; i++) fresh[i] = C(value[i])[0];
        for (int i = 0; i < n_reinit; i++)
            if (C(active[i])[0] != 0.0) C(state[i])[0] = fresh[i], changed = 1;
        for (int i = 0; i < n_pre; i++) {
            double *p = C(pre[i]), v = C(now[i])[0];
            if (p[0] != v && !(isnan(p[0]) && isnan(v))) p[0] = v, changed = 1;
        }
        for (int i = 0; i < n_flags; i++) {
            double *f = C(flags[i]);
            if (f[0] != 0.0) f[0] = 0.0, changed = 1;
        }
        if (!changed) break;
        if (*rounds > (m->unsettled ? 20 : 200)) {
            bad = m->unsettled ? m->unsettled : -1;
            break;
        }
    }
    m->attempt = 0;
    free(fresh);
    return bad;
}

static void integrate(Model *m, int k) {
    double r = 1.0 / (k + 1);
    for (int i = 0; i < m->n_chain; i++) C(m->chain_x[i])[k + 1] = C(m->chain_d[i])[k] * r;
}

/* the higher orders, after pm_values */
API int pm_expand(Model *m, int plan, int top) {
    Plan *p = &m->plans[plan];
    if (top > 0) integrate(m, 0);
    for (int k = 1; k <= top; k++) {
        for (int i = 0; i < p->steps; i++) {
            if (p->kind[i] == 0) evalk(m, p->listk[i], p->lenk[i], k);
            else if (p->kind[i] == 1) C(p->arg[i])[k] = C(p->list0[i][0])[k];
            else solvek(m, &m->blocks[p->arg[i]], k);
        }
        if (k < top) integrate(m, k);
    }
    return 0;
}

/* All coefficients when those of the free states are given: no equation is integrated. */
API int pm_given(Model *m, int plan, int top) {
    int bad = pm_values_from(m, plan, 0);
    if (bad) return bad;
    Plan *p = &m->plans[plan];
    for (int k = 1; k <= top; k++)
        for (int i = 0; i < p->steps; i++) {
            if (p->kind[i] == 0) evalk(m, p->listk[i], p->lenk[i], k);
            else if (p->kind[i] == 1) C(p->arg[i])[k] = C(p->list0[i][0])[k];
            else solvek(m, &m->blocks[p->arg[i]], k);
        }
    return 0;
}

/* one order, when the lower ones and those of the states are there */
static void one_order(Model *m, Plan *p, int k) {
    for (int i = 0; i < p->steps; i++) {
        if (p->kind[i] == 0) evalk(m, p->listk[i], p->lenk[i], k);
        else if (p->kind[i] == 1) C(p->arg[i])[k] = C(p->list0[i][0])[k];
        else solvek(m, &m->blocks[p->arg[i]], k);
    }
}

API void pm_order(Model *m, int plan, int k) { one_order(m, &m->plans[plan], k); }

/* Derivatives of the slots d with respect to the slots x, by rows: the coefficients of order 1 are linear in one another. */
API void pm_jacobian(Model *m, int plan, int n, const int *x, const int *d, double *out) {
    Plan *p = &m->plans[plan];
    double *base = malloc((n + 1) * sizeof(double));
    for (int i = 0; i < n; i++) C(x[i])[1] = 0.0;
    one_order(m, p, 1);
    for (int i = 0; i < n; i++) base[i] = C(d[i])[1];
    for (int j = 0; j < n; j++) {
        C(x[j])[1] = 1.0;
        one_order(m, p, 1);
        for (int i = 0; i < n; i++) out[(size_t)i * n + j] = C(d[i])[1] - base[i];
        C(x[j])[1] = 0.0;
    }
    free(base);
}

/* Move the states by the least amount that makes the constraints hold. */
API int pm_project(Model *m, int most) {
    for (int g = 0; g < m->n_constraints; g++) {
        Constraint *q = &m->constraints[g];
        const int n = q->n, r = q->m;
        double *j = q->a + (size_t)r * r; /* r by n */
        double before = INFINITY;
        for (int it = 0; it < most; it++) {
            eval0(m, q->ops0, q->n0);
            eval0(m, q->opsj, q->nj);
            memset(q->a, 0, (size_t)r * (r + n) * sizeof(double));
            for (int e = 0; e < q->nnz; e++) j[q->row[e] * n + q->col[e]] += C(q->entry[e])[0] * q->weight[q->col[e]];
            double worst = 0.0;
            for (int i = 0; i < r; i++) {
                double top = 0.0, size = 0.0;
                q->f[i] = C(q->residual[i])[0];
                for (int k = 0; k < n; k++) {
                    double v = fabs(j[i * n + k]), s = v * fabs(C(q->state[k])[0]) / q->weight[k];
                    if (v > top) top = v;
                    if (s > size) size = s;
                }
                if (top == 0.0) return 1;
                for (int k = 0; k < n; k++) j[i * n + k] /= top;
                q->f[i] /= top;
                double v = fabs(q->f[i]) / (size / top + 1e-3);
                if (!(v <= worst)) worst = v;
            }
            if (!isfinite(worst)) return 1;
            if (worst < 2e-16 || worst >= 0.5 * before) break;
            before = worst;
            for (int i = 0; i < r; i++)
                for (int k = 0; k <= i; k++) {
                    double s = 0.0;
                    for (int l = 0; l < n; l++) s += j[i * n + l] * j[k * n + l];
                    q->a[i * r + k] = s;
                }
            for (int i = 0; i < r; i++) { /* Cholesky; a dependent constraint is left out */
                for (int k = 0; k <= i; k++) {
                    double s = q->a[i * r + k];
                    for (int l = 0; l < k; l++) s -= q->a[i * r + l] * q->a[k * r + l];
                    if (i == k) q->a[i * r + i] = s > 1e-13 ? sqrt(s) : INFINITY;
                    else q->a[i * r + k] = s / q->a[k * r + k];
                }
            }
            for (int i = 0; i < r; i++) {
                double s = q->f[i];
                for (int k = 0; k < i; k++) s -= q->a[i * r + k] * q->f[k];
                q->f[i] = s / q->a[i * r + i];
            }
            for (int i = r - 1; i >= 0; i--) {
                double s = q->f[i];
                for (int k = i + 1; k < r; k++) s -= q->a[k * r + i] * q->f[k];
                q->f[i] = s / q->a[i * r + i];
            }
            for (int l = 0; l < n; l++) {
                double s = 0.0;
                for (int i = 0; i < r; i++) s += j[i * n + l] * q->f[i];
                C(q->state[l])[0] -= s * q->weight[l];
            }
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------------------------------- events */

static double horner(const double *p, int n, double s) {
    double v = 0.0;
    for (int k = n - 1; k >= 0; k--) v = v * s + p[k];
    return v;
}

/* First s in [lo, hi] with p(s) < -tol, or 2; p is expanded about `lo` in units of `hi - lo` in q (which is used up). */
/* `patience` bounds the search near a polynomial that touches the border */

static double below(const double *p, int n, double lo, double hi, double tol, int depth, double *room, int *patience) {
    *patience -= 1;
    if (*patience < 0) return 2.0;
    double mid = 0.5 * (lo + hi), half = 0.5 * (hi - lo);
    double *q = room;
    memcpy(q, p, n * sizeof(double));
    for (int i = 0; i < n - 1; i++) /* Taylor shift to the middle */
        for (int k = n - 2; k >= i; k--) q[k] += mid * q[k + 1];
    double spread = 0.0, f = half;
    for (int k = 1; k < n; k++, f *= half) spread += fabs(q[k]) * f;
    if (q[0] - spread >= -tol) return 2.0;
    double v = horner(p, n, lo);
    if (v < -tol) return lo;
    if (depth == 0) return horner(p, n, hi) < -tol ? hi : 2.0;
    double r = below(p, n, lo, mid, tol, depth - 1, room, patience);
    if (r <= 1.0) return r;
    return below(p, n, mid, hi, tol, depth - 1, room, patience);
}

/* p must stay at or above zero for s in [0, 1]: the last moment before it does not, or 2 */
static double leaves(const double *p, int n, double tol, double *room) {
    double rest = 0.0;
    for (int k = 1; k < n; k++) rest += fabs(p[k]);
    if (p[0] - rest >= -tol) return 2.0;
    double from = 0.0;
    if (p[0] < 0.0 && p[0] > -1e-6 * rest && n > 1 && p[1] > 0.0) { /* below by rounding only, and rising */
        double s = -2.0 * p[0] / p[1];
        if (s < 1e-3 && horner(p, n, s) > 0.0) from = s;
    }
    int patience = 4000;
    double hi = below(p, n, from, 1.0, tol, 40, room, &patience);
    if (hi > 1.0) return 2.0;
    double lo = from;
    if (horner(p, n, from) <= 0.0) { /* starts at the border: does it rise first? */
        double probe = hi;
        int up = 0;
        for (int i = 0; i < 40 && !up; i++) {
            probe *= 0.5;
            if (horner(p, n, probe) > 0.0) up = 1;
        }
        if (!up) return 0.0;
        lo = probe;
    }
    for (int i = 0; i < 100 && hi - lo > 1e-16 * hi; i++) {
        double mid = 0.5 * (lo + hi);
        if (horner(p, n, mid) >= 0.0) lo = mid;
        else hi = mid;
    }
    return hi;
}

/* p(s + shift) instead of p(s) */
static void displace(double *p, int n, double shift) {
    if (shift == 0.0) return;
    for (int i = 0; i < n - 1; i++)
        for (int k = n - 2; k >= i; k--) p[k] += shift * p[k + 1];
}

/* Conditions that change within h: returns the first moment as a part of h (2: none) and writes their new values.
 * The series are those about the moment `back` after the beginning. */
API double pm_crossing(Model *m, int top, double h, double back, double *when, double *next) {
    const double shift = -back / h, now = fabs(C(m->clock)[0]) * 0x1p-52 / (h > 0.0 ? h : 1.0); /* rounding of the time */
    const int n = top + 1;
    double first = 2.0, *p = m->poly, *room = p + n;
    for (int r = 0; r < m->n_rel; r++) {
        when[r] = 2.0;
        int i = m->rel_op[r];
        if (i < 0 || m->quiet[r] == 2) continue; /* 2: used at the beginning or in assertions only */
        const double *a = C(m->a[i]), *b = C(m->b[i]);
        int op = m->op[i];
        if (!isnan(m->hint[r])) m->mode[r] = m->hint[r]; /* conditions used at events only are not evaluated in between */
        double f = 1.0, big = 0.0, moving = 0.0;
        if (op == FLOOR || op == CURVE || op == HISTORY) {
            double lo, hi, origin, q[4];
            for (int k = 0; k < n; k++, f *= h) {
                p[k] = a[k] * f;
                big += fabs(p[k]);
                if (k) moving += fabs(p[k]);
            }
            displace(p, n, shift);
            if (big < 4e12 * now * moving) big = 4e12 * now * moving;
            m->scale[r] = big;
            double mode = m->mode[r];
            if (op == FLOOR) lo = mode, hi = mode + 1.0;
            else if (op == HISTORY) {
                const History *w = &m->history[m->x[i]];
                history_borders(w, (int)mode, &lo, &hi);
                /* the past ends where this step begins, but a constant source goes on as it is */
                if (mode >= w->n - 1 && !(w->steady && w->n && w->coef[(size_t)(w->n - 1) * m->orders] == C(w->source)[0]))
                    hi = C(m->b[i])[0] - back;
            }
            else curve_data(&m->curves[m->x[i]], mode, &lo, &hi, &origin, q);
            double keep = p[0], up = 2.0, down = 2.0;
            if (isfinite(lo)) {
                p[0] = keep - lo;
                down = leaves(p, n, 1e-13 * big, room);
            }
            if (isfinite(hi)) {
                for (int k = 1; k < n; k++) p[k] = -p[k];
                p[0] = hi - keep;
                up = leaves(p, n, 1e-13 * big, room);
                if (up > 1.0 && fabs(p[0]) <= 1e-13 * big && n > 1 && p[1] == 0.0 && op == CURVE) up = 2.0;
            }
            when[r] = up < down ? up : down;
            if (when[r] <= 1.0) {
                if (op == FLOOR || op == HISTORY) next[r] = up < down ? mode + 1.0 : mode - 1.0;
                else if (up < down) next[r] = curve_piece(&m->curves[m->x[i]], hi);
                else {
                    const Curve *w = &m->curves[m->x[i]];
                    double k = mode - 1.0, l, u, o;
                    if (lo <= w->start) k = -2.0 - 1e9;
                    else
                        for (int t = 0; t < 3; t++) { /* no pieces without length */
                            curve_data(w, k, &l, &u, &o, q);
                            if (u > l) break;
                            k -= 1.0;
                        }
                    next[r] = k;
                }
            }
        } else {
            double sign = op == LT || op == LE ? 1.0 : -1.0; /* true: sign * (b - a) >= 0 */
            if (m->mode[r] == 0.0) sign = -sign;
            double sum = 0.0;
            for (int k = 0; k < n; k++, f *= h) {
                p[k] = sign * (b[k] - a[k]) * f;
                sum += fabs(p[k]);
                if (k) moving += fabs(p[k]);
                big += (fabs(a[k]) + fabs(b[k])) * f;
            }
            displace(p, n, shift);
            moving *= now;
            if (big < 4e12 * moving) big = 4e12 * moving;
            m->scale[r] = big;
            double tol = 1e-13 * sum + 1e-15 * big;
            if (op == EQ || op == NE) { /* what is equal and moves is so for a moment only */
                double change = 0.0;
                for (int k = 1; k < n; k++) change += fabs(p[k]);
                if ((m->mode[r] != 0.0) == (op == EQ) && change > tol && change > m->noise[r]) {
                    when[r] = first = 0.0;
                    next[r] = op == NE;
                }
                continue;
            }
            if (tol < m->noise[r]) tol = m->noise[r];
            if (tol < 2.0 * moving) tol = 2.0 * moving;
            when[r] = leaves(p, n, tol, room);
            next[r] = m->mode[r] == 0.0;
        }
        if (when[r] < first) first = when[r];
    }
    return first;
}

/* ------------------------------------------------------------------------------------------- moving in time */

static double step_size(Model *m, int top, double tol, double cap) {
    double h = cap;
    for (int i = 0; i < m->n_chain; i++) {
        const double *x = C(m->chain_x[i]);
        double allow = tol * (fabs(x[0]) + m->abs_tol[i]);
        for (int k = top - 1; k <= top; k++) {
            double v = fabs(x[k]);
            if (isnan(v)) return NAN;
            if (v > 0.0 && k > 0) {
                double s = pow(allow / v, 1.0 / k);
                if (s < h) h = s;
            }
        }
    }
    const double most = h;
    for (int i = 0; i < m->n_watch; i++) {
        const double *x = C(m->watch[i]);
        double v = fabs(x[0]);
        if (v > m->size[i] && isfinite(v)) m->size[i] = v;
        double allow = m->watch_tol * (m->size[i] + m->floor_[i]);
        for (int k = top - 1; k <= top && k > 0; k++) {
            v = fabs(x[k]);
            if (v > 0.0 && isfinite(v)) {
                double p = v, limit = allow; /* x h^k <= allow? the power is taken only if it matters */
                for (int j = 0; j < k; j++) p *= h;
                if (p > limit) {
                    double s = pow(allow / v, 1.0 / k);
                    if (s < h) h = s;
                }
            }
        }
    }
    /* After a point where a quantity is singular the steps grow quickly. Near one that has a kink, or with rounding errors in
     * its high orders, they would stay short for ever: a limit that rises with each such step ends this soon. */
    if (h > 1e-3 * most) {
        m->coarse = m->last_cut = 0.0;
        return h;
    }
    if (h < 2.0 * m->last_cut) m->coarse = m->coarse == 0.0 ? 1e-9 : m->coarse < 1e-4 ? 30.0 * m->coarse : 1e-3;
    if (h < m->coarse * most) h = m->coarse * most;
    double least = 4e-15 * (1.0 + fabs(C(m->clock)[0]));
    if (h < least) h = least < 1e-3 * most ? least : 1e-3 * most;
    m->last_cut = h;
    return h;
}

/* How much shorter (< 1) a step must be for the watched series about its middle to hold. */
static double watched(Model *m, int top, double half) {
    double worst = 0.0;
    for (int i = 0; i < m->n_watch; i++) {
        const double *x = C(m->watch[i]);
        double v = fabs(x[0]), f = 1.0;
        if (v > m->size[i] && isfinite(v)) m->size[i] = v;
        for (int k = 1; k < top; k++) f *= half;
        v = fabs(x[top - 1]) * f + fabs(x[top]) * f * half;
        v /= m->watch_tol * (m->size[i] + m->floor_[i]);
        if (isfinite(v) && v > worst) worst = v;
    }
    return worst > 0.0 ? 0.9 * pow(worst, -1.0 / top) : 10.0;
}

static void move(Model *m, int top, double h) {
    for (int i = 0; i < m->n_chain; i++) {
        double *x = C(m->chain_x[i]);
        x[0] = horner(x, top + 1, h);
    }
}

API void pm_move(Model *m, int top, double h) { move(m, top, h); }
API double pm_step_size(Model *m, int top, double tol, double cap) { return step_size(m, top, tol, cap); }

/* The part of a step in which no function takes another course. */
static double course(Model *m, double h, double back, double least) {
    double s = h;
    for (int i = 0; i < m->n_links; i++) {
        Link *l = &m->links[i];
        if (!l->sub || l->order < 1 || !l->sub->n_rel) continue;
        double first = pm_crossing(l->sub, l->order, h, back, l->when, l->next);
        if (first <= 1.0) { /* a little beyond the change, so that the next step takes the other course */
            l->beyond = first <= 1e-9 ? (l->beyond > 0.0 ? 32.0 * l->beyond : 1e-9) : 0.0;
            double t = (first + (l->beyond > 0.0 ? l->beyond : 1e-13)) * h;
            if (t < s) s = t;
        } else
            l->beyond = 0.0;
    }
    return s < least ? least : s;
}

/* Steps until `stop`, a change of a condition, or `most` steps. For each step its start, its length and the
 * coefficients of the slots in `keep`. Returns the number of steps; `why`: 0 the end, 1 a condition, 2 no more room,
 * 3 no solution, 4 a step too small. */
API int pm_run(Model *m, int plan, int clock, double stop, int top, double tol, double cap, double least, int most, int n_keep,
               const int *keep, double *begin, double *length, double *store, double *when, double *next, int *why) {
    int done = 0;
    double *t = C(clock);
    m->clock = clock;
    for (int k = 1; k < m->orders; k++) t[k] = k == 1;
    *why = 2;
    while (done < most) {
        if (m->full) {
            *why = 5;
            break;
        }
        double left = stop - t[0];
        if (left <= 0.0) {
            *why = 0;
            break;
        }
        if (pm_values(m, plan)) {
            *why = 3;
            break;
        }
        pm_expand(m, plan, top);
        double h = step_size(m, top, tol, cap < left ? cap : left);
        if (!(h > least * (1.0 + fabs(t[0]))) && h < left) {
            *why = 4;
            break;
        }
        if (left - h < 0.02 * h) h = left;
        if (m->n_links) {
            double s = course(m, h, 0.0, 4e-16 * (1.0 + fabs(t[0])));
            if (s < h) h = s;
        }
        double first = pm_crossing(m, top, h, 0.0, when, next);
        int hit = first <= 1.0;
        double taken = hit ? first * h : h;
        begin[done] = t[0], length[done] = taken;
        for (int i = 0; i < n_keep; i++) memcpy(store + ((size_t)done * n_keep + i) * (top + 1), C(keep[i]), (top + 1) * sizeof(double));
        if (hit) {
            for (int r = 0; r < m->n_rel; r++) when[r] = when[r] <= first + 1e-12 ? 1.0 : 0.0;
        }
        done++;
        if (taken > 0.0) remember(m, t[0], t[0], t[0] + taken);
        move(m, top, taken);
        t[0] = !hit && h == left ? stop : t[0] + taken;
        if (hit) {
            *why = 1;
            break;
        }
        if (m->n_constraints && pm_project(m, 4)) {
            *why = 3;
            break;
        }
    }
    return done;
}

/* ------------------------------------------------------------------------- the implicit method (see stiff.py) */

typedef struct {
    int s, top, n, all; /* degree, order of the right side, free states, all states */
    int *free, *slope, *state;
    double *project, *full, *last, *abs; /* s by top + 1, top + 1 by s, top + 1, n */
    int *kind;                           /* of each eigenvalue: 0 real, 1 complex, 2 the conjugate of the one before */
    double *value, *vectors, *back;      /* complex numbers as pairs */
    double *jac, *lu;
    int *pivot;
    int have_jac;
    double lu_h;
    double *a, *coef, *f, *r, *w, *start, *before, *last_coef, *unit, *tmp;
    int shortened; /* how many times in succession for the sake of the watched series */
    double last_middle, last_half; /* of the step before; last_half = 0: none */
    long long tried, taken, rounds, jacobians;
} Stiff;

API Stiff *pm_stiff_new(int s, int top, int n, const int *free_, const int *slope, int all, const int *state, const double *abs_,
                        const double *project, const double *full, const double *last, const int *kind, const double *value,
                        const double *vectors, const double *back) {
    Stiff *q = calloc(1, sizeof(Stiff));
    q->s = s, q->top = top, q->n = n, q->all = all;
    q->free = ints(free_, n), q->slope = ints(slope, n), q->state = ints(state, all);
    q->abs = reals(abs_, n), q->project = reals(project, s * (top + 1)), q->full = reals(full, s * (top + 1));
    q->last = reals(last, top + 1), q->kind = ints(kind, s), q->value = reals(value, 2 * s);
    q->vectors = reals(vectors, 2 * s * s), q->back = reals(back, 2 * s * s);
    q->jac = calloc((size_t)n * n + 1, sizeof(double)), q->lu = calloc((size_t)2 * s * n * n + 1, sizeof(double));
    q->pivot = calloc((size_t)s * n + 1, sizeof(int));
    int m = top + 1;
    q->a = calloc((size_t)s * n + 1, sizeof(double)), q->coef = calloc((size_t)m * n + 1, sizeof(double));
    q->f = calloc((size_t)m * n + 1, sizeof(double)), q->r = calloc((size_t)s * n + 1, sizeof(double));
    q->w = calloc((size_t)2 * s * n + 1, sizeof(double)), q->start = calloc(n + 1, sizeof(double));
    q->before = calloc(all + 1, sizeof(double)), q->last_coef = calloc((size_t)m * n + 1, sizeof(double));
    q->unit = calloc(m + 1, sizeof(double)), q->tmp = calloc(4 * (size_t)n + m + 1, sizeof(double));
    q->lu_h = -1.0;
    return q;
}

API void pm_stiff_free(Stiff *q) {
    if (!q) return;
    free(q->free), free(q->slope), free(q->state), free(q->abs), free(q->project), free(q->full), free(q->last), free(q->kind);
    free(q->value), free(q->vectors), free(q->back), free(q->jac), free(q->lu), free(q->pivot), free(q->a), free(q->coef);
    free(q->f), free(q->r), free(q->w), free(q->start), free(q->before), free(q->last_coef), free(q->unit), free(q->tmp);
    free(q);
}

API void pm_stiff_forget(Stiff *q) { q->have_jac = 0, q->last_half = 0.0, q->lu_h = -1.0; }
API void pm_stiff_counts(Stiff *q, double *out) {
    out[0] = q->tried, out[1] = q->taken, out[2] = q->rounds, out[3] = q->jacobians;
}

/* I - h/2 v J = P L U with complex numbers */
static int complex_factor(double *a, int *pivot, int n) {
    for (int k = 0; k < n; k++) {
        int p = k;
        double top = -1.0;
        for (int i = k; i < n; i++) {
            double v = fabs(a[2 * (i * n + k)]) + fabs(a[2 * (i * n + k) + 1]);
            if (v > top) top = v, p = i;
        }
        pivot[k] = p;
        if (!(top > 0.0) || !isfinite(top)) return 1;
        if (p != k)
            for (int j = 0; j < 2 * n; j++) {
                double t = a[2 * k * n + j];
                a[2 * k * n + j] = a[2 * p * n + j], a[2 * p * n + j] = t;
            }
        double re = a[2 * (k * n + k)], im = a[2 * (k * n + k) + 1], d = re * re + im * im;
        double ir = re / d, ii = -im / d;
        for (int i = k + 1; i < n; i++) {
            double *row = a + 2 * i * n, *up = a + 2 * k * n;
            double x = row[2 * k], y = row[2 * k + 1];
            if (x == 0.0 && y == 0.0) continue;
            double lr = x * ir - y * ii, li = x * ii + y * ir;
            row[2 * k] = lr, row[2 * k + 1] = li;
            for (int j = k + 1; j < n; j++) {
                row[2 * j] -= lr * up[2 * j] - li * up[2 * j + 1];
                row[2 * j + 1] -= lr * up[2 * j + 1] + li * up[2 * j];
            }
        }
    }
    return 0;
}

static void complex_solve(const double *a, const int *pivot, int n, double *x) {
    for (int k = 0; k < n; k++)
        if (pivot[k] != k) {
            int p = pivot[k];
            double r = x[2 * k], i = x[2 * k + 1];
            x[2 * k] = x[2 * p], x[2 * k + 1] = x[2 * p + 1], x[2 * p] = r, x[2 * p + 1] = i;
        }
    for (int i = 0; i < n; i++) {
        double r = x[2 * i], m = x[2 * i + 1];
        const double *row = a + 2 * i * n;
        for (int j = 0; j < i; j++) {
            r -= row[2 * j] * x[2 * j] - row[2 * j + 1] * x[2 * j + 1];
            m -= row[2 * j] * x[2 * j + 1] + row[2 * j + 1] * x[2 * j];
        }
        x[2 * i] = r, x[2 * i + 1] = m;
    }
    for (int i = n - 1; i >= 0; i--) {
        double r = x[2 * i], m = x[2 * i + 1];
        const double *row = a + 2 * i * n;
        for (int j = i + 1; j < n; j++) {
            r -= row[2 * j] * x[2 * j] - row[2 * j + 1] * x[2 * j + 1];
            m -= row[2 * j] * x[2 * j + 1] + row[2 * j + 1] * x[2 * j];
        }
        double re = row[2 * i], im = row[2 * i + 1], d = re * re + im * im;
        x[2 * i] = (r * re + m * im) / d, x[2 * i + 1] = (m * re - r * im) / d;
    }
}

static int stiff_factor(Stiff *q, double half) {
    const int n = q->n;
    for (int e = 0; e < q->s; e++) {
        if (q->kind[e] == 2) continue;
        double *a = q->lu + (size_t)2 * e * n * n;
        double re = half * q->value[2 * e], im = half * q->value[2 * e + 1];
        for (int i = 0; i < n * n; i++) a[2 * i] = -re * q->jac[i], a[2 * i + 1] = -im * q->jac[i];
        for (int i = 0; i < n; i++) a[2 * (i * n + i)] += 1.0;
        if (complex_factor(a, q->pivot + e * n, n)) return 1;
    }
    return 0;
}

/* the series of all quantities for the present coefficients of the free states, and those of their derivatives */
static int stiff_series(Model *m, Stiff *q, int plan) {
    const int n = q->n, K = q->top + 1, s = q->s;
    for (int i = 0; i < n; i++) {
        double *x = C(q->free[i]);
        for (int k = 0; k < K; k++) {
            double v = k == 0 ? q->start[i] : 0.0;
            for (int j = 0; j < s; j++) v += q->full[k * s + j] * q->a[j * n + i];
            q->coef[k * n + i] = v;
            x[k] = v / q->unit[k];
        }
    }
    if (pm_given(m, plan, q->top)) return 1;
    for (int i = 0; i < n; i++) {
        const double *d = C(q->slope[i]);
        for (int k = 0; k < K; k++) {
            double v = d[k] * q->unit[k];
            if (!isfinite(v)) return 2;
            q->f[k * n + i] = v;
        }
    }
    return 0;
}

static void stiff_restore(Model *m, Stiff *q, int clock, double t) {
    for (int i = 0; i < q->all; i++) {
        double *x = C(q->state[i]);
        memset(x, 0, m->orders * sizeof(double));
        x[0] = q->before[i];
    }
    C(clock)[0] = t;
}

/* 0: the step holds; 1: too long for the accuracy; 2: Newton's method does not converge; 3: no solution */
static int stiff_step(Model *m, Stiff *q, int plan, int clock, double t, double h, double tol, double *proposal) {
    const int n = q->n, s = q->s, K = q->top + 1;
    const double half = 0.5 * h;
    q->tried++;
    double *scale = q->tmp;
    for (int i = 0; i < n; i++) {
        q->start[i] = C(q->free[i])[0];
        scale[i] = tol * (fabs(q->start[i]) + q->abs[i]);
    }
    for (int i = 0; i < q->all; i++) q->before[i] = C(q->state[i])[0];
    q->unit[0] = 1.0;
    for (int k = 1; k < K; k++) q->unit[k] = q->unit[k - 1] * half;
    memset(q->a, 0, (size_t)s * n * sizeof(double));
    if (q->last_half > 0.0 && fabs(q->last_middle + q->last_half - t) <= 1e-9 * h && h <= 6.0 * q->last_half) {
        double shift = (t + half - q->last_middle) / q->last_half, ratio = half / q->last_half;
        double *p = scale + n;
        for (int i = 0; i < n; i++) { /* the polynomial of the step before, continued */
            for (int k = 0; k <= s; k++) p[k] = q->last_coef[k * n + i];
            displace(p, s + 1, shift);
            double f = ratio;
            for (int k = 1; k <= s; k++, f *= ratio) q->a[(k - 1) * n + i] = p[k] * f;
        }
    }
    C(clock)[0] = t + half;
    double before = INFINITY;
    int fresh = 0, slow = 0, why = 2, bad;
    for (int round = 0; round < 12; round++) {
        q->rounds++;
        if ((bad = stiff_series(m, q, plan))) {
            why = bad == 1 ? 3 : 2;
            break;
        }
        if (!q->have_jac || (slow >= 2 && !fresh)) {
            pm_jacobian(m, plan, n, q->free, q->slope, q->jac);
            q->jacobians++;
            fresh = 1, slow = 0, q->lu_h = -1.0, q->have_jac = 1;
            for (int i = 0; i < n * n; i++)
                if (!isfinite(q->jac[i])) q->have_jac = 0;
            if (!q->have_jac) break;
        }
        if (q->lu_h != h) {
            if (stiff_factor(q, half)) {
                q->lu_h = -1.0;
                break;
            }
            q->lu_h = h;
        }
        for (int e = 0; e < s; e++)
            for (int i = 0; i < n; i++) {
                double v = 0.0;
                for (int k = 0; k < K; k++) v += q->project[e * K + k] * q->f[k * n + i];
                q->r[e * n + i] = half * v - q->a[e * n + i];
            }
        for (int e = 0; e < s; e++) {
            double *w = q->w + 2 * e * n;
            if (q->kind[e] == 2) {
                for (int i = 0; i < n; i++) w[2 * i] = w[2 * (i - n)], w[2 * i + 1] = -w[2 * (i - n) + 1];
                continue;
            }
            for (int i = 0; i < n; i++) {
                double x = 0.0, y = 0.0;
                for (int j = 0; j < s; j++) {
                    x += q->back[2 * (e * s + j)] * q->r[j * n + i];
                    y += q->back[2 * (e * s + j) + 1] * q->r[j * n + i];
                }
                w[2 * i] = x, w[2 * i + 1] = y;
            }
            complex_solve(q->lu + (size_t)2 * e * n * n, q->pivot + e * n, n, w);
        }
        double size = 0.0;
        for (int i = 0; i < n; i++) {
            double sum = 0.0;
            for (int e = 0; e < s; e++) {
                double v = 0.0;
                for (int j = 0; j < s; j++)
                    v += q->vectors[2 * (e * s + j)] * q->w[2 * (j * n + i)] - q->vectors[2 * (e * s + j) + 1] * q->w[2 * (j * n + i) + 1];
                q->a[e * n + i] += v;
                sum += fabs(v);
            }
            sum /= scale[i];
            if (!(sum <= size)) size = sum;
        }
        if (!isfinite(size)) break;
        if (size < 1e-2) { /* the series that are there are good enough */
            why = -1;
            break;
        }
        if (size < 0.3 && size < 0.3 * before) {
            why = 0;
            break;
        }
        if (size > 0.3 * before) {
            slow++;
            if ((size > 2.0 * before && fresh) || slow > 3) break;
        }
        before = size;
    }
    if (why > 0) {
        stiff_restore(m, q, clock, t);
        if (!fresh && q->have_jac) {
            q->have_jac = 0;
            *proposal = h;
        } else
            *proposal = 0.25 * h;
        return why;
    }
    if (why == 0 && (bad = stiff_series(m, q, plan))) {
        stiff_restore(m, q, clock, t);
        *proposal = 0.25 * h;
        return bad == 1 ? 3 : 2;
    }
    /* What the residual keeps, and the end of the series of the right side, as errors of the solution. */
    double size = 0.0, *w = scale + n;
    int real = -1;
    for (int e = 0; e < s; e++)
        if (q->kind[e] == 0) real = e;
    for (int part = 0; part < 2; part++) {
        for (int i = 0; i < n; i++) {
            double v = 0.0;
            if (part) v = half * q->f[q->top * n + i];
            else {
                for (int k = 0; k < K; k++) v += q->last[k] * q->f[k * n + i];
                v *= h / s;
            }
            w[2 * i] = v, w[2 * i + 1] = 0.0;
        }
        if (real >= 0) complex_solve(q->lu + (size_t)2 * real * n * n, q->pivot + real * n, n, w);
        for (int i = 0; i < n; i++) {
            double v = hypot(w[2 * i], w[2 * i + 1]) / scale[i];
            if (!(v <= size)) size = v;
        }
    }
    double factor = 0.85 * pow(1.0 / (size > 1e-12 ? size : 1e-12), 1.0 / (s + 1));
    if (!isfinite(size) || size > 1.0) {
        stiff_restore(m, q, clock, t);
        if (!(factor > 0.1)) factor = 0.1;
        *proposal = h * (factor < 0.8 ? factor : 0.8);
        return 1;
    }
    double shorter = watched(m, q->top, half);
    if (shorter < 0.9 && q->shortened < 8) {
        q->shortened++;
        stiff_restore(m, q, clock, t);
        *proposal = h * (shorter > 0.1 ? shorter : 0.1);
        return 1;
    }
    q->shortened = 0;
    if (shorter < factor) factor = shorter > 0.9 ? shorter : 0.9;
    memcpy(q->last_coef, q->coef, (size_t)(s + 1) * n * sizeof(double));
    q->last_middle = t + half, q->last_half = half;
    q->taken++;
    *proposal = h * (factor < 4.0 ? factor : 4.0);
    /* A step that could grow a little keeps its length, and with it the factors. */
    if (*proposal > h && *proposal < 1.3 * h) *proposal = h;
    return 0;
}

/* Like pm_run; `whole` receives the length of each step without regard to a condition that ended it, and the series are
 * those about the middle of this whole step. */
API int pm_stiff_run(Model *m, Stiff *q, int plan, int clock, double stop, double tol, double *next_h, int most, int n_keep,
                     const int *keep, double *begin, double *length, double *whole, double *store, double *when, double *next,
                     int *why) {
    const int K = q->top + 1;
    int done = 0, failures = 0;
    double *t = C(clock);
    m->clock = clock;
    *why = 2;
    while (done < most) {
        if (m->full) {
            *why = 5;
            break;
        }
        double now = t[0], left = stop - now, proposal;
        if (left <= 0.0) {
            *why = 0;
            break;
        }
        double h = *next_h < left ? *next_h : left;
        if (left - h < 0.1 * h) h = left;
        if (m->n_links && !failures) { /* the course of a function is the one at the beginning for the whole step */
            freeze_links(m, 0);
            if (pm_values_from(m, plan, 0)) {
                *why = 3;
                break;
            }
            freeze_links(m, 1);
        }
        int bad = stiff_step(m, q, plan, clock, now, h, tol, &proposal);
        if (bad) {
            *next_h = proposal;
            if (++failures > 60 || proposal < 1e-15 * (1.0 + fabs(now))) {
                *why = bad == 3 ? 3 : 4;
                break;
            }
            continue;
        }
        failures = 0;
        double first = pm_crossing(m, q->top, h, 0.5 * h, when, next);
        int hit = first <= 1.0, cut = 0;
        double taken = hit ? first * h : h;
        if (m->n_links) {
            double s = course(m, h, 0.5 * h, 4e-16 * (1.0 + fabs(now)));
            if (s < taken) taken = s, hit = 0, cut = 1, q->last_half = 0.0;
        }
        begin[done] = now, length[done] = taken, whole[done] = h;
        double *out = store + (size_t)done * n_keep * m->orders;
        memset(out, 0, (size_t)n_keep * m->orders * sizeof(double));
        for (int i = 0; i < n_keep; i++) memcpy(out + (size_t)i * m->orders, C(keep[i]), K * sizeof(double));
        done++;
        if (taken > 0.0) remember(m, now, now + 0.5 * h, now + taken);
        for (int i = 0; i < q->all; i++) {
            double *x = C(q->state[i]);
            double v = horner(x, K, taken - 0.5 * h);
            memset(x, 0, m->orders * sizeof(double));
            x[0] = v;
        }
        t[0] = !hit && !cut && h == left ? stop : now + taken;
        if (!(h == left && proposal > h) || proposal > *next_h) *next_h = proposal;
        if (hit) {
            for (int r = 0; r < m->n_rel; r++) when[r] = when[r] <= first + 1e-12 ? 1.0 : 0.0;
            q->last_half = 0.0;
            *why = 1;
            break;
        }
        if (m->n_constraints && pm_project(m, 4)) {
            *why = 3;
            break;
        }
    }
    if (m->n_links) freeze_links(m, 0);
    return done;
}

/* the steps of a plan after blocks that are solved first */
API int pm_plan_after(Model *m, int plan, int n, const int *blocks) {
    m->plans = realloc(m->plans, (m->n_plans + 1) * sizeof(Plan));
    Plan *p = &m->plans[m->n_plans], *q = &m->plans[plan];
    int steps = p->steps = q->steps + n;
    p->kind = malloc((steps + 1) * sizeof(int)), p->arg = malloc((steps + 1) * sizeof(int));
    p->len0 = calloc(steps + 1, sizeof(int)), p->lenk = calloc(steps + 1, sizeof(int));
    p->list0 = calloc(steps + 1, sizeof(int *)), p->listk = calloc(steps + 1, sizeof(int *));
    for (int i = 0; i < n; i++) p->kind[i] = 2, p->arg[i] = blocks[i], p->list0[i] = ints(NULL, 0), p->listk[i] = ints(NULL, 0);
    for (int i = 0; i < q->steps; i++) {
        int j = i + n;
        p->kind[j] = q->kind[i], p->arg[j] = q->arg[i], p->len0[j] = q->len0[i], p->lenk[j] = q->lenk[i];
        p->list0[j] = ints(q->list0[i], q->kind[i] == 1 ? 1 : q->len0[i]), p->listk[j] = ints(q->listk[i], q->lenk[i]);
    }
    return m->n_plans++;
}

API int pm_version(void) { return 2; }

#ifdef PM_PYTHON
/* An empty module, so that the usual tools build this file; `kernel.py` opens it with ctypes. */
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_kernel", NULL, -1, NULL, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__kernel(void) { return PyModule_Create(&module); }
#endif
