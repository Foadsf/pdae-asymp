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

#ifdef _MSC_VER
#define THREAD __declspec(thread)
#else
#define THREAD __thread
#endif

enum {
    ADD = 1, SUB, NEG, MUL, SCALE, DIV, SQR, SQRT, POWC, EXP, LOG, SINCOS, SINHCOSH, TAN, TANH, INTEG, IF, COPY, ATAN2,
    DIVS, ATAN2N,
    LT = 30, LE, GT, GE, EQ, NE, NOT, AND, OR, FLOOR, CURVE, CALL, POW, HISTORY, BELT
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
    int n, nnz, is_linear; /* 2: the matrix is constant between two events */
    int *unknown, *residual, *row, *col, *entry;
    int n0, nj, nk, nd;
    int *ops0, *opsj, *opsk, *opsd; /* residuals, their derivatives, order k, and what depends on the unknowns there */
    double *nominal, *f, *du, *keep, *good, *last, *wide; /* good: the unknowns after the last step that held;
                                                             * last: the entries of the present factors */
    int sweep; /* a plan that computes some unknowns from the others, or -1 */
    Factor lu;
} Block;

typedef struct {
    int n, m, nnz; /* m constraints between n states */
    int *state, *residual, *row, *col, *entry;
    int n0, nj;
    int *ops0, *opsj;
    double *weight, *a, *f;
    int *chosen; /* the states that follow from the others in the implicit method, or NULL */
    double *swap, limit;
} Constraint;

typedef struct {
    int steps, *kind, *arg;
    int **list0, *len0, **listk, *lenk;
    int core, tail; /* plans for what the slopes of the states need and for the rest, or -1 */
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
    int before; /* the number of pieces before the last step */
    double until, once; /* it is known up to here; and before the last step */
    int apart;  /* the pieces must rise or fall as a whole */
} History;

/* What a moving belt carries, for spatialDistribution(...): it leaves at one end, one length after it came in at the other
 * one, or where it came in if the belt has turned back. */
typedef struct {
    int track, inlet, outlet; /* histories of the position and of what comes in at the ends 0 and 1 */
    int far;                  /* the end where it leaves now */
    int n_place;
    double *place, *content; /* at the beginning */
    int out;                   /* the slot of the moment at which it came in */
    int from_where, leg, load; /* 0: since the beginning, 1 and 2: from the end 0 or 1, 3: none; pieces of the histories */
    double ticket;             /* the number of this combination */
    double edge; /* from this position on, what came in at the other end when the belt turned in between leaves first */
} Belt;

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
    int loud;                                        /* whether another course is an event */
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
    double unit; /* the time that is computed, at most 1: rounding errors of the moment are judged by it */
    int attempt, unsettled; /* during an event: the round, and the step of a loop without a solution in this round */
    double loose; /* widens what counts as equal in conditions, when they do not settle */
    int n_curves;
    Curve *curves;
    int n_blocks;
    Block *blocks;
    int n_constraints, lenient, tries;
    Constraint *constraints;
    int n_plans;
    Plan *plans;
    int n_loops;
    Loop *loops;
    int n_history;
    History *history;
    int n_belts;
    double brief; /* where a belt turns, the next step must not be longer than this */
    Belt *belts;
    int n_chain, *chain_x, *chain_d;
    double *abs_tol;
    int n_watch, *watch; /* quantities whose series must hold for the whole step as well: results and what is compared */
    double *size, *floor_, *rest, *guess, *left; /* rest: the first values of `floor_`, negative for what is
                                                  * compared in conditions; guess: their values at the end of the
                                                  * step by the series; left: the states before */
    double *off; /* how far they were from their series in the attempts at this step */
    int *shown;  /* results that nothing else needs */
    int *terms, *term; /* the slots of the terms, if it is a sum: those of number i are term[terms[i]], ... */
    int *slope_of; /* the slot of the variable whose derivative it is, or -1 */
    double *haze; /* rounding errors of such a result that have been seen lately, for instance in the angle of a zero vector */
    int *slaved; /* derivatives that only follow the errors of something very stiff */
    int *jumps; /* how often they were something else than their series said, however short the step */
    double watch_tol, coarse, last_cut, usual; /* see step_size */
    int loud; /* whether the last step ends where a loud function takes another course */
    int hazy, doubts; /* the last comparison was passed thanks to `haze` only; how often a change was doubted for that */
    double last_h;                             /* the length of the last step, and how often it became much shorter */
    int shrunk;
    double *first_slope; /* of the states then */
    Callback call;
    int n_links, frozen, *link_of, *part_of; /* for each call its link or -1, and which of its results */
    Link *links;
    int failed; /* the block without a solution */
    long long singular; /* how many times a block left some unknowns open */
    double *poly;
};

#define C(s) (m->c + (size_t)(s) * m->orders)

/* ------------------------------------------------------------------------------------------------ memory */

/* Whether a request for memory was refused since pm_starved was asked last. The functions then leave everything in a state
 * that pm_free accepts, and `kernel.py` asks after each call, so that the results of such a call are never used. */
static THREAD int starved;

API int pm_starved(void) {
    int was = starved;
    starved = 0;
    return was;
}

#ifdef PM_TEST_MEMORY
/* for tests: the request with this number is refused, and all later ones too if pm_refuse_all is set */
API int pm_refuse = -1, pm_refuse_all = 0, pm_requests = 0;
static int refused(void) {
    pm_requests++;
    if (pm_refuse < 0) return 0;
    if (pm_refuse > 0) return pm_refuse--, 0;
    if (!pm_refuse_all) pm_refuse = -1;
    return 1;
}
#define calloc(n, size) (refused() ? NULL : calloc(n, size))
#define malloc(size) (refused() ? NULL : malloc(size))
#define realloc(p, size) (refused() ? NULL : realloc(p, size))
#endif

static void *zeros(size_t n, size_t size) {
    void *p = calloc(n ? n : 1, size);
    if (!p) starved = 1;
    return p;
}

static void *raw(size_t size) {
    void *p = malloc(size ? size : 1);
    if (!p) starved = 1;
    return p;
}

/* The same piece with another size; NULL if there is none, and then the old one stays. */
static void *larger(void *p, size_t size) {
    void *q = realloc(p, size);
    if (!q) starved = 1;
    return q;
}

/* A list with room for one more item than its n; without memory it stays as it is. */
static void *longer(void *list, int n, size_t size) {
    void *p = larger(list, ((size_t)n + 1) * size);
    return p ? p : list;
}

static int *ints(const int *p, int n) {
    int *q = raw((n > 0 ? n : 1) * sizeof(int));
    if (n > 0 && q) memcpy(q, p, n * sizeof(int));
    return q;
}

static double *reals(const double *p, int n) {
    double *q = zeros(n > 0 ? n : 1, sizeof(double));
    if (n > 0 && p && q) memcpy(q, p, n * sizeof(double));
    return q;
}

/* ------------------------------------------------------------------------------------------------ building */

API void pm_free(Model *m);

API Model *pm_new(int slots, int orders, int n_ops, const int *op, const int *out, const int *a, const int *b, const int *x,
                  const int *y, int n_rel, const int *quiet, Callback call) {
    Model *m = zeros(1, sizeof(Model));
    if (!m) return NULL;
    m->slots = slots;
    m->orders = orders;
    m->c = zeros((size_t)slots * orders, sizeof(double));
    m->n_ops = n_ops;
    m->op = ints(op, n_ops), m->out = ints(out, n_ops), m->a = ints(a, n_ops), m->b = ints(b, n_ops);
    m->x = ints(x, n_ops), m->y = ints(y, n_ops);
    m->n_rel = n_rel;
    m->hint = zeros(n_rel + 1, sizeof(double)), m->mode = zeros(n_rel + 1, sizeof(double));
    m->scale = zeros(n_rel + 1, sizeof(double)), m->noise = zeros(n_rel + 1, sizeof(double));
    m->quiet = ints(quiet, n_rel);
    m->rel_op = zeros(n_rel + 1, sizeof(int));
    m->link_of = zeros(n_ops + 1, sizeof(int)), m->part_of = zeros(n_ops + 1, sizeof(int));
    m->poly = zeros(4 * orders + 8, sizeof(double));
    if (starved) {
        pm_free(m);
        return NULL;
    }
    for (int i = 0; i < n_rel; i++) m->rel_op[i] = -1;
    for (int i = 0; i < n_ops; i++)
        if (op[i] >= LT && (op[i] <= NE || op[i] == FLOOR || op[i] == CURVE || op[i] == HISTORY || op[i] == BELT) && y[i] >= 0) m->rel_op[y[i]] = i;
    m->call = call;
    for (int i = 0; i < n_ops; i++) m->link_of[i] = -1;
    m->failed = -1;
    m->loose = m->base = m->unit = 1.0;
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
        m->links = longer(m->links, m->n_links, sizeof(Link));
        if (starved) return;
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
    l->when = zeros(n_rel + 1, sizeof(double)), l->next = zeros(n_rel + 1, sizeof(double));
    l->order = 0, l->beyond = 0.0;
    if (starved) { /* as if there were no formula */
        l->sub = NULL, l->n_results = 0;
        return;
    }
    if (sub && m->frozen) freeze(sub, 1);
}

API void pm_loud(Model *m, int number) { m->links[number].loud = 1; }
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

/* `guard` is the condition of the when clause in which the call stands, or -1: elsewhere its value has no meaning. */
static void call0(Model *m, int x, int out, int guard) {
    if (guard >= 0 && C(guard)[0] == 0.0) {
        C(out)[0] = NAN;
        return;
    }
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
API void pm_unit(Model *m, double unit) { m->unit = unit; }
API void pm_loosen(Model *m, double factor) { m->loose = m->base = factor; }
/* Whether steps go on where a watched quantity has a value, but no series. */
API void pm_lenient(Model *m, int on) { m->lenient = on; }
API void pm_live(Model *m, int live) { m->live = live; }
API int pm_failed(Model *m) { return m->failed; }
API long long pm_singular(Model *m) { return m->singular; }

API void pm_curve(Model *m, int n, int n_breaks, const double *breaks, const double *coeffs, int extrapolation, int constant,
                  double start, double shift, double period) {
    m->curves = longer(m->curves, m->n_curves, sizeof(Curve));
    if (starved) return;
    Curve *c = &m->curves[m->n_curves++];
    c->n = n, c->n_breaks = n_breaks, c->extrapolation = extrapolation, c->constant = constant;
    c->start = start, c->shift = shift, c->period = period;
    c->breaks = reals(breaks, n_breaks), c->coeffs = reals(coeffs, 4 * n);
}

API int pm_block(Model *m, int n, const int *unknown, const int *residual, int nnz, const int *row, const int *col, const int *entry,
                 int n0, const int *ops0, int nj, const int *opsj, int nk, const int *opsk, int nd, const int *opsd, int is_linear,
                 const double *nominal, int sweep) {
    m->blocks = longer(m->blocks, m->n_blocks, sizeof(Block));
    if (starved) return -1;
    Block *b = &m->blocks[m->n_blocks];
    memset(b, 0, sizeof(Block));
    b->n = n, b->nnz = nnz, b->is_linear = is_linear;
    b->unknown = ints(unknown, n), b->residual = ints(residual, n);
    b->row = ints(row, nnz), b->col = ints(col, nnz), b->entry = ints(entry, nnz);
    b->n0 = n0, b->nj = nj, b->nk = nk, b->nd = nd;
    b->ops0 = ints(ops0, n0), b->opsj = ints(opsj, nj), b->opsk = ints(opsk, nk), b->opsd = ints(opsd, nd);
    b->nominal = reals(nominal, n);
    b->f = zeros(n, sizeof(double)), b->du = zeros(n, sizeof(double)), b->keep = zeros(n, sizeof(double));
    b->good = zeros(n, sizeof(double));
    b->last = zeros(nnz + 1, sizeof(double)), b->wide = zeros((size_t)n * m->orders, sizeof(double));
    b->lu.n = n;
    b->sweep = sweep;
    return m->n_blocks++;
}

API int pm_constraint(Model *m, int count, int n, const int *state, const int *residual, int nnz, const int *row, const int *col,
                      const int *entry, int n0, const int *ops0, int nj, const int *opsj, const double *weight) {
    m->constraints = longer(m->constraints, m->n_constraints, sizeof(Constraint));
    if (starved) return -1;
    Constraint *q = &m->constraints[m->n_constraints];
    memset(q, 0, sizeof(Constraint));
    q->n = n, q->m = count, q->nnz = nnz;
    q->state = ints(state, n), q->residual = ints(residual, count);
    q->row = ints(row, nnz), q->col = ints(col, nnz), q->entry = ints(entry, nnz);
    q->n0 = n0, q->nj = nj;
    q->ops0 = ints(ops0, n0), q->opsj = ints(opsj, nj);
    q->weight = reals(weight, n);
    q->a = zeros((size_t)count * (count + n), sizeof(double)), q->f = zeros(count, sizeof(double));
    q->swap = zeros((size_t)count * n + 1, sizeof(double)), q->chosen = NULL, q->limit = 0.0;
    return m->n_constraints++;
}

/* The constraint determines these of its states; none (n = 0) if that does not matter any longer. */
API void pm_choice(Model *m, int number, int n, const int *chosen) {
    Constraint *q = &m->constraints[number];
    free(q->chosen);
    q->chosen = n ? ints(chosen, n) : NULL, q->limit = 0.0;
}

/* How much one of the chosen states changes at most with one of the others, both in units of their weights; pm_project has
 * just left the derivatives. */
static double leverage(Constraint *q) {
    const int n = q->n, r = q->m;
    double *a = q->swap, most = 0.0;
    memcpy(a, q->a + (size_t)r * r, (size_t)r * n * sizeof(double));
    for (int i = 0; i < r; i++) { /* a becomes the identity in the chosen columns */
        const int c = q->chosen[i];
        int p = i;
        for (int l = i + 1; l < r; l++)
            if (fabs(a[l * n + c]) > fabs(a[p * n + c])) p = l;
        double v = a[p * n + c];
        if (!(fabs(v) > 1e-14)) return INFINITY;
        for (int k = 0; k < n; k++) {
            double t = a[p * n + k];
            a[p * n + k] = a[i * n + k], a[i * n + k] = t / v;
        }
        for (int l = 0; l < r; l++) {
            double f = a[l * n + c];
            if (l == i || f == 0.0) continue;
            for (int k = 0; k < n; k++) a[l * n + k] -= f * a[i * n + k];
        }
    }
    for (int i = 0; i < r * n; i++)
        if (fabs(a[i]) > most) most = fabs(a[i]);
    return most;
}

/* Whether other states should follow from the constraints than those chosen: near a singular choice the equations have no
 * accurate solution, as for the coordinates of a vector that turns. */
static int worn(Model *m) {
    for (int g = 0; g < m->n_constraints; g++) {
        Constraint *q = &m->constraints[g];
        if (!q->chosen || !q->nj) continue;
        double now = leverage(q);
        if (q->limit == 0.0) q->limit = 8.0 * (now > 1.0 ? now : 1.0);
        else if (now > q->limit) return 1;
    }
    return 0;
}

API int pm_history(Model *m, int source, int steady) {
    m->history = longer(m->history, m->n_history, sizeof(History));
    if (starved) return -1;
    History *h = &m->history[m->n_history];
    memset(h, 0, sizeof(History));
    h->source = source, h->steady = steady;
    return m->n_history++;
}

API void pm_history_clear(Model *m) {
    for (int i = 0; i < m->n_history; i++) m->history[i].n = 0, m->history[i].first = C(m->history[i].source)[0], m->history[i].until = m->history[i].once = C(m->clock)[0];
    for (int i = 0; i < m->n_belts; i++) m->belts[i].ticket = NAN;
}

API int pm_belt(Model *m, int track, int inlet, int outlet, int far, int n, const double *place, const double *content) {
    m->belts = longer(m->belts, m->n_belts, sizeof(Belt));
    if (starved) return -1;
    Belt *w = &m->belts[m->n_belts];
    memset(w, 0, sizeof(Belt));
    w->track = track, w->inlet = inlet, w->outlet = outlet, w->far = far, w->n_place = n;
    w->place = reals(place, n), w->content = reals(content, n);
    w->ticket = NAN;
    m->history[track].apart = 1;
    return m->n_belts++;
}

static void displace(double *p, int n, double shift);

static double incline(const double *p, int n, double s) {
    double r = 0.0;
    for (int k = n - 1; k >= 1; k--) r = r * s + k * p[k];
    return r;
}

static void remember(Model *m, double begin, double origin, double end) {
    const int K = m->orders;
    for (int i = 0; i < m->n_history; i++) {
        History *h = &m->history[i];
        h->before = h->n, h->once = h->until, h->until = end;
        const double *c = C(h->source);
        int alone = h->n == 0;
        if (!alone && h->apart) {
            const int l = h->n - 1;
            alone = !(incline(h->coef + (size_t)l * K, K, h->begin[l] - h->origin[l]) * incline(c, K, end - origin) > 0.0);
        }
        if (!alone) { /* the piece before may describe this step as well */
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
    m->loops = longer(m->loops, m->n_loops, sizeof(Loop));
    if (starved) return -1;
    Loop *l = &m->loops[m->n_loops];
    l->plan = plan, l->n = n, l->var = ints(var, n), l->follows = ints(follows, n * n), l->old = zeros(3 * n + 3, sizeof(double));
    l->early = early, l->logical = ints(logical, n);
    m->n_loops++;
    if (starved) return -1;
    l->other = l->old + n + 1, l->keep = l->other + n + 1;
    return m->n_loops - 1;
}

/* kind 0: operations, given by offset and length in `pool` for order 0 and for the others; 1: arg <- value; 2: block;
 * 3: loop */
API int pm_plan(Model *m, int steps, const int *kind, const int *arg, const int *from0, const int *len0, const int *fromk,
                const int *lenk, const int *pool) {
    m->plans = longer(m->plans, m->n_plans, sizeof(Plan));
    if (starved) return -1;
    Plan *p = &m->plans[m->n_plans];
    p->steps = 0, p->core = p->tail = -1;
    p->kind = ints(kind, steps), p->arg = ints(arg, steps);
    p->len0 = ints(len0, steps), p->lenk = ints(lenk, steps);
    p->list0 = zeros(steps + 1, sizeof(int *)), p->listk = zeros(steps + 1, sizeof(int *));
    m->n_plans++;
    if (starved) return -1;
    p->steps = steps;
    for (int i = 0; i < steps; i++) {
        p->list0[i] = ints(pool + from0[i], kind[i] == 0 ? len0[i] : 0);
        p->listk[i] = ints(pool + fromk[i], kind[i] == 0 ? lenk[i] : 0);
        if (starved) return -1;
        if (kind[i] == 1) p->list0[i][0] = from0[i];
    }
    return m->n_plans - 1;
}

API void pm_split(Model *m, int plan, int core, int tail) { m->plans[plan].core = core, m->plans[plan].tail = tail; }

API void pm_chain(Model *m, int n, const int *x, const int *d, const double *abs_tol) {
    m->n_chain = n;
    m->chain_x = ints(x, n), m->chain_d = ints(d, n), m->abs_tol = reals(abs_tol, n);
}

API void pm_watch(Model *m, int n, const int *slots, const double *floors, const int *shown, const int *slope_of,
                  const int *terms, const int *term, double tol) {
    m->shown = ints(shown, n), m->slope_of = ints(slope_of, n), m->terms = ints(terms, n + 1), m->term = ints(term, terms[n]);
    m->n_watch = n;
    m->watch = ints(slots, n), m->floor_ = reals(floors, n), m->rest = reals(floors, n), m->watch_tol = tol;
    m->size = zeros(n + 1, sizeof(double)), m->jumps = zeros(n + 1, sizeof(int));
    m->off = zeros(n + 1, sizeof(double)), m->haze = zeros(n + 1, sizeof(double));
    m->slaved = zeros(n + 1, sizeof(int));
    m->guess = zeros(n + 1, sizeof(double)), m->left = zeros(m->n_chain + 1, sizeof(double));
    m->first_slope = zeros(m->n_chain + 1, sizeof(double));
    if (starved) return;
    for (int i = 0; i < n; i++) m->floor_[i] = fabs(floors[i]);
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
        free(b->opsk), free(b->opsd), free(b->nominal), free(b->f), free(b->du), free(b->keep), free(b->good);
        free(b->last), free(b->wide);
        lu_free(&b->lu);
    }
    for (int i = 0; i < m->n_constraints; i++) {
        Constraint *q = &m->constraints[i];
        free(q->state), free(q->residual), free(q->row), free(q->col), free(q->entry), free(q->ops0), free(q->opsj);
        free(q->weight), free(q->a), free(q->f), free(q->chosen), free(q->swap);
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
    for (int i = 0; i < m->n_belts; i++) free(m->belts[i].place), free(m->belts[i].content);
    free(m->belts);
    for (int i = 0; i < m->n_curves; i++) free((void *)m->curves[i].breaks), free((void *)m->curves[i].coeffs);
    free(m->blocks), free(m->constraints), free(m->plans), free(m->curves), free(m->c), free(m->op), free(m->out), free(m->a);
    free(m->b), free(m->x), free(m->y), free(m->hint), free(m->mode), free(m->scale), free(m->noise), free(m->quiet), free(m->rel_op);
    free(m->chain_x), free(m->chain_d), free(m->abs_tol), free(m->poly), free(m->link_of), free(m->part_of);
    for (int i = 0; i < m->n_links; i++) clear_link(&m->links[i]);
    free(m->links);
    free(m->watch), free(m->size), free(m->floor_), free(m->rest), free(m->jumps), free(m->slaved), free(m->shown), free(m->slope_of), free(m->terms), free(m->term), free(m->haze), free(m->off), free(m->guess), free(m->left), free(m->first_slope), free(m);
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

static inline int compares(int op, double a, double b) {
    int v = op == LT ? a < b : op == LE ? a <= b : op == GT ? a > b : op == GE ? a >= b : op == EQ ? a == b : a != b;
    if (fabs(a - b) <= 4.5e-16 * fabs(a)) v = op == LE || op == GE || op == EQ; /* 0.1*3 is 0.3 */
    return v;
}

/* Negative noise marks what only jumps: there is no side from which a tie is reached. */
static inline double relation(Model *m, int op, double a, double b, int r) {
    if (r >= 0) {
        if (!m->live) return m->mode[r] = m->hint[r];
        double d = fabs(a - b), s = m->scale[r];
        if (m->noise[r] >= 0.0 && (d <= 1e-12 * s * m->loose || d <= m->noise[r] * m->loose) && m->hint[r] >= 0) return m->mode[r] = m->hint[r];
    }
    if (r < 0) return op == LT ? a < b : op == LE ? a <= b : op == GT ? a > b : op == GE ? a >= b : op == EQ ? a == b : a != b;
    return m->mode[r] = compares(op, a, b);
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

/* So near to a border, the piece that was there before counts; more so if the same border is met again and again. */
static double tie_of(const Model *m, double u, int y) {
    const double tie = 1e-12 * m->scale[y];
    return fmax(tie, fmin(tie * m->loose, 1e-9 * (1.0 + fabs(u))));
}

/* Operations that depend on a condition, at order 0: floor, a piece of a table, a step of the past. The coefficients of a
 * piece go to `to`. */
static double floor0(Model *m, double u, int y) {
    double r = floor(u);
    if (y >= 0) {
        double h = m->hint[y], tol = tie_of(m, u, y);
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
        double h = m->hint[y], tol = tie_of(m, u, y);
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
            double tol = tie_of(m, u, y);
            if (fabs(u - lo) <= tol || fabs(u - hi) <= tol) k = (int)m->hint[y];
        }
    }
    if (k >= w->n) k = w->n - 1;
    m->mode[y] = k;
    for (int j = 0; j < K; j++) to[j * K] = k < 0 ? (j == 0 ? w->first : 0.0) : w->coef[(size_t)k * K + j];
    return k < 0 ? 0.0 : w->origin[k];
}

static double horner(const double *p, int n, double s);
static double leaves(const double *p, int n, double tol, double *room);

/* the borders within which what leaves the belt has the same series */
static void belt_borders(const Model *m, const Belt *w, double *lo, double *hi) {
    *lo = -INFINITY, *hi = INFINITY;
    if (w->from_where == 0) *lo = w->place[w->load], *hi = w->place[w->load + 1];
    if (w->from_where == 1 || w->from_where == 2) {
        double l, h;
        history_borders(&m->history[w->track], w->leg, lo, hi);
        history_borders(&m->history[w->from_where == 1 ? w->inlet : w->outlet], w->load, &l, &h);
        *lo = fmax(*lo, l), *hi = fmin(*hi, h);
    }
}

/* The position at which the first or the last moment of this piece leaves. */
static double belt_place(const Model *m, const Belt *w, int last) {
    const int K = m->orders;
    double lo, hi, value = 0.0;
    belt_borders(m, w, &lo, &hi);
    const double *q = C(w->out + 3 + K);
    if (w->from_where) hi = fmin(hi, m->history[w->track].until);
    const double u = (last ? hi : lo) - C(w->out + 2 + K)[0];
    for (int k = K - 1; k >= 0; k--) value = value * u + q[(size_t)k * K];
    return value;
}

/* Where what leaves now has come from: back in time, the position differs by less than one length until it comes in.
 * `tie`: so near to a border, the next piece counts. */
static double belt_search(Model *m, Belt *w, double x, double now, double tol, double tie) {
    const int K = m->orders;
    const History *h = &m->history[w->track];
    const double sign = w->far ? 1.0 : -1.0;
    double *p = m->poly, *room = p + K, end = now, most = 0.0; /* how far it has been from here in between */
    for (int k = h->n - 1; k >= 0; k--) {
        w->edge = x + sign * (1.0 - most);
        const double b = h->begin[k], long_ = end - b, slack = tie * (m->unit + fabs(end));
        if (long_ > 0.0) {
            memcpy(p, h->coef + (size_t)k * K, K * sizeof(double));
            displace(p, K, end - h->origin[k]);
            double f = -sign;
            for (int j = 0; j < K; j++, f *= -long_) p[j] *= f; /* the time goes back, in lengths of the piece */
            p[0] += sign * x;
            const double back = leaves(p, K, tol, room); /* comes in at the end where it leaves */
            const double last = horner(p, K, 1.0);
            for (int j = 0; j < K; j++) p[j] = -p[j];
            p[0] += 1.0;
            double over = leaves(p, K, tol, room);
            if (over > 1.0 && back > 1.0 && last >= 1.0 - fmax(tie, 1e-11)) over = 1.0;
            if (over <= 1.0 && over <= back) {
                double s = end - over * long_;
                w->from_where = w->far ? 1 : 2, w->leg = k;
                if (end - s <= slack && k + 1 < h->n) w->leg = k + 1, s = end;
                const History *v = &m->history[w->from_where == 1 ? w->inlet : w->outlet];
                w->load = upper(v->begin, v->n, s + slack) - 1;
                if (w->load >= 0) s = fmax(s, v->begin[w->load]);
                return s;
            }
            if (back <= 1.0 && end - back * long_ - b > slack) {
                double s = end - back * long_;
                w->from_where = w->far ? 2 : 1, w->leg = k;
                const History *v = &m->history[w->from_where == 1 ? w->inlet : w->outlet];
                w->load = upper(v->begin, v->n, s - slack) - 1;
                if (w->load + 1 < v->n) s = fmin(s, v->begin[w->load + 1]);
                return s;
            }
            most = fmax(most, last);
        }
        end = b;
    }
    w->edge = x + sign * (1.0 - most);
    double at = h->first - x + (w->far ? 1.0 : 0.0);
    if (h->n > 0 && (w->far ? at <= fmax(tie, 1e-11) : at >= 1.0 - fmax(tie, 1e-11))) { /* what came in first */
        w->from_where = w->far ? 1 : 2, w->leg = w->load = 0;
        return h->begin[0];
    }
    at = fmin(fmax(at, w->place[0]), w->place[w->n_place - 1]);
    w->from_where = 0, w->leg = 0;
    if (w->far) { /* it comes nearer to the place 0 */
        w->load = w->n_place - 2;
        while (w->load > 0 && !(w->place[w->load] < at - tol && w->place[w->load] < w->place[w->load + 1])) w->load--;
    } else {
        w->load = 0;
        while (w->load < w->n_place - 2 && !(w->place[w->load + 1] > at + tol && w->place[w->load] < w->place[w->load + 1])) w->load++;
    }
    return at;
}

/* The moment at which it came in, or its place at the beginning; its series and that of the position about it follow in
 * the slots after `out`: the origin and the coefficients of both. */
static double belt0(Model *m, int number, int y, int a, int b, int out) {
    const int K = m->orders;
    Belt *w = &m->belts[number];
    w->out = out;
    const double x = C(a)[0], now = C(m->clock)[0], tol = 1e-13 * (1.0 + fabs(x));
    double r = C(out)[0];
    int again = m->live || w->ticket != w->ticket || w->ticket != m->hint[y];
    if (C(b)[0] != 0.0 && w->from_where && !again)
        again = w->leg >= m->history[w->track].n || w->load >= m->history[w->from_where == 1 ? w->inlet : w->outlet].n;
    if (again) {
        const int from_where = w->from_where, leg = w->leg, load = w->load;
        const int known = w->ticket == w->ticket;
        if (C(b)[0] == 0.0) w->from_where = 3, w->leg = w->load = 0, r = 0.0;
        else r = belt_search(m, w, x, now, tol, known && m->hint[y] != w->ticket ? 1e-9 : 1e-13); /* a piece has ended */
        if (!known || (m->hint[y] == m->hint[y] && m->hint[y] != w->ticket)) w->ticket = m->hint[y] == m->hint[y] ? m->hint[y] : 0.0;
        else if (from_where != w->from_where || leg != w->leg || load != w->load) w->ticket += 1.0;
    }
    m->mode[y] = w->ticket;
    double *s = C(out + 2), *q = C(out + 3 + K); /* one coefficient in each slot */
    for (int j = 0; j < K; j++) s[(size_t)j * K] = 0.0, q[(size_t)j * K] = 0.0;
    C(out + 1)[0] = 0.0, C(out + 2 + K)[0] = 0.0;
    if (w->from_where == 3) return r;
    if (w->from_where == 0) {
        const double lo = w->place[w->load], hi = w->place[w->load + 1], v = w->content[w->load];
        C(out + 1)[0] = lo, s[0] = v, s[K] = hi > lo ? (w->content[w->load + 1] - v) / (hi - lo) : 0.0;
        q[0] = m->history[w->track].first + (w->far ? 1.0 : 0.0), q[K] = -1.0;
        return q[0] - x;
    }
    const History *h = &m->history[w->track], *v = &m->history[w->from_where == 1 ? w->inlet : w->outlet];
    const double *t = h->coef + (size_t)w->leg * K, *u = v->coef + (size_t)(w->load < 0 ? 0 : w->load) * K;
    for (int j = 0; j < K; j++) {
        q[(size_t)j * K] = t[j];
        s[(size_t)j * K] = w->load < 0 ? (j == 0 ? v->first : 0.0) : u[j];
    }
    if (w->far && w->from_where == 1) q[0] += 1.0;
    if (!w->far && w->from_where == 2) q[0] -= 1.0;
    const double middle = h->origin[w->leg];
    C(out + 1)[0] = w->load < 0 ? 0.0 : v->origin[w->load], C(out + 2 + K)[0] = middle;
    if (!again) { /* a little further than before, within a piece that rises or falls as a whole */
        double lo, hi, low = 0.0, high = 0.0;
        belt_borders(m, w, &lo, &hi);
        hi = fmin(hi, h->until);
        for (int k = K - 1; k >= 0; k--) low = low * (lo - middle) + q[(size_t)k * K], high = high * (hi - middle) + q[(size_t)k * K];
        const int within = (low <= x) != (high <= x);
        double least = lo, most = hi;
        if (!within) r = fabs(low - x) < fabs(high - x) ? lo : hi;
        const double near = fmin(fabs(low - x), fabs(high - x));
        for (int j = 0; j < 100 && (within || near > 1e3 * tol); j++) { /* a border where the belt turns is good enough */
            double value = 0.0, slope_ = 0.0;
            for (int k = K - 1; k >= 0; k--) slope_ = slope_ * (r - middle) + value, value = value * (r - middle) + q[(size_t)k * K];
            if (within) {
                if ((value <= x) == (low <= x)) least = r;
                else most = r;
            }
            double next = slope_ != 0.0 ? r + (x - value) / slope_ : within && value != x ? NAN : r;
            if (within && !(next >= least && next <= most)) next = 0.5 * (least + most);
            if (!within) { /* at most one length of the piece beyond it: there something else leaves already */
                const double far = hi - lo;
                next = isfinite(next) ? fmin(fmax(next, lo - far), hi + far) : r;
            }
            const double d = fabs(next - r);
            r = next;
            if (!(d > 1e-15 * (m->unit + fabs(r)))) break;
        }
    }
    return r;
}

/* The coefficient of order k: the position at that moment has the series of the present position. */
static double beltk(Model *m, int a, int out, int k) {
    const int K = m->orders;
    const double *r = C(out), *x = C(a), *q = C(out + 3 + K), u = r[0] - C(out + 2 + K)[0];
    double *sum = m->poly, slope_ = 0.0, first = 0.0;
    for (int i = 0; i <= k; i++) sum[i] = 0.0;
    for (int j = K - 1; j >= 0; j--) {
        slope_ = slope_ * u + first, first = first * u + q[(size_t)j * K];
        for (int i = k; i >= 0; i--) {
            double v = sum[i] * u;
            for (int l = 1; l < k && l <= i; l++) v += sum[i - l] * r[l];
            sum[i] = v;
        }
        sum[0] += q[(size_t)j * K];
    }
    /* What came in while the belt turned or started: a very short step without a series leads away from there. If it turns
     * now, what came in last leaves first; later, the moment changes like a square root. */
    double bend = 0.0; /* how much the slope changes over so short a time */
    for (int j = K - 1; j >= 2; j--) bend = 1e-8 * m->unit * (bend + j * fabs(q[(size_t)j * K]));
    if (bend > 0.0 && fabs(slope_) <= bend) {
        const int now = fabs(x[1]) <= bend;
        m->brief = fmin(m->brief, (now ? 1e-6 : 1e-10) * m->unit);
        return now && k == 1 ? -1.0 : 0.0;
    }
    const double rest = x[k] - sum[k];
    return rest == 0.0 ? 0.0 : rest / slope_;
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
        case BELT: r = belt0(m, x, y, a, b, out); break;
        case CALL: call0(m, x, out, m->y[i]); continue;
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
    if (s != s) { /* what does not change needs no derivative, like the angle of a vector that stays zero */
        int j = 1;
        while (j <= k && a[j] == 0.0) j++;
        if (j > k) return 0.0;
    }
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
        case BELT: y[k] = 0.0, y[k] = beltk(m, m->a[i], m->out[i], k); break;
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
        const size_t room = 2 * (size_t)r->room + 8;
        int *c = larger(r->col, room * sizeof(int));
        if (c) r->col = c;
        double *d = larger(r->val, room * sizeof(double));
        if (d) r->val = d;
        if (!c || !d) return;
        r->room = (int)room;
    }
    memmove(r->col + lo + 1, r->col + lo, (r->n - lo) * sizeof(int));
    memmove(r->val + lo + 1, r->val + lo, (r->n - lo) * sizeof(double));
    r->col[lo] = col, r->val[lo] = v, r->n++;
}

/* Order of elimination with little fill-in (Markowitz) and pivots of at least a tenth of their row. */
static int lu_order(Factor *f, int nnz, const int *row, const int *col, const double *value, Row *rows, Row *low, int *count,
                    int *used, double *biggest) {
    const int n = f->n;
    int bad = 0;
    for (int i = 0; i < nnz; i++) row_put(&rows[row[i]], col[i], value[i]);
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
    return bad || starved;
}

/* The pattern of L and U by rows, and where each entry of the matrix goes; `place` and `back` have room for n numbers. */
static int lu_pattern(Factor *f, int nnz, const int *row, const int *col, const Row *rows, const Row *low, int *place, int *back) {
    const int n = f->n;
    int total = 0, pos = 0;
    for (int i = 0; i < n; i++) total += rows[i].n + low[i].n;
    f->start = raw((n + 1) * sizeof(int)), f->diag = raw(n * sizeof(int));
    f->col = raw((total + 1) * sizeof(int)), f->val = zeros(total + 1, sizeof(double));
    f->work = zeros(2 * n + 1, sizeof(double)), f->where = raw((nnz + 1) * sizeof(int));
    if (starved) return 1;
    for (int i = 0; i < n; i++) place[f->col_of[i]] = i, back[f->row_of[i]] = i;
    for (int i = 0; i < n; i++) {
        const Row *u = &rows[f->row_of[i]], *l = &low[f->row_of[i]];
        f->start[i] = pos;
        for (int j = 0; j < l->n; j++) f->col[pos++] = l->col[j];
        f->diag[i] = pos;
        f->col[pos++] = i;
        for (int j = 0; j < u->n; j++)
            if (place[u->col[j]] != i) f->col[pos++] = place[u->col[j]];
    }
    f->start[n] = pos;
    for (int e = 0; e < nnz; e++) {
        int i = back[row[e]], j = place[col[e]];
        for (int k = f->start[i]; k < f->start[i + 1]; k++)
            if (f->col[k] == j) f->where[e] = k;
    }
    f->ready = 1;
    return 0;
}

static void rows_free(Row *rows, int n) {
    if (rows)
        for (int i = 0; i < n; i++) free(rows[i].col), free(rows[i].val);
    free(rows);
}

static int lu_analyse(Factor *f, int nnz, const int *row, const int *col, const double *value) {
    const int n = f->n;
    lu_free(f);
    Row *rows = zeros(n, sizeof(Row)), *low = zeros(n, sizeof(Row));
    int *count = zeros(n, sizeof(int)), *used = zeros(n, sizeof(int));
    double *biggest = zeros(n, sizeof(double));
    f->row_of = raw(n * sizeof(int)), f->col_of = raw(n * sizeof(int));
    int bad = starved || lu_order(f, nnz, row, col, value, rows, low, count, used, biggest);
    if (!bad) bad = lu_pattern(f, nnz, row, col, rows, low, count, used);
    rows_free(rows, n), rows_free(low, n);
    free(count), free(used), free(biggest);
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
    double *a = f->dense = zeros((size_t)n * n + 1, sizeof(double));
    f->dense_row = raw((n + 1) * sizeof(int)), f->dense_col = raw((n + 1) * sizeof(int));
    f->work = zeros(2 * n + 1, sizeof(double));
    if (starved) return 1;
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
    double *value = raw((b->nnz + n) * sizeof(double));
    if (!value) {
        m->failed = (int)(b - m->blocks);
        return 1;
    }
    double *row_max = value + b->nnz;
    double before = INFINITY, norm = residual(m, b, NULL);
    int bad = 1;
    for (int it = 0; it < 60; it++) {
        if (it == 0 || !b->is_linear) {
            eval0(m, b->opsj, b->nj);
            for (int i = 0; i < n; i++) row_max[i] = 0.0;
            for (int e = 0; e < b->nnz; e++) {
                value[e] = C(b->entry[e])[0];
                int i = b->row[e];
                double effect = fabs(value[e]) * b->nominal[b->col[e]];
                if (effect > row_max[i]) row_max[i] = effect;
            }
            int same = b->is_linear && b->lu.ready;
            for (int e = 0; e < b->nnz && same; e++) same = value[e] == b->last[e];
            if (!same) {
                if (lu_factor(&b->lu, b->nnz, b->row, b->col, value)) {
                    b->lu.ready = 0;
                    break;
                }
                memcpy(b->last, value, b->nnz * sizeof(double));
            }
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
        int better = 0;
        for (int half = 0; half < 12; half++, part *= 0.5) {
            for (int i = 0; i < n; i++) C(b->unknown[i])[0] = b->keep[i] - part * b->du[i];
            now = residual(m, b, row_max);
            better = isfinite(now) && now <= norm * (1.0 - 0.1 * part);
            if (better || (isfinite(now) && (size < 1e-9 || b->is_linear))) break;
        }
        if (!better && size < 1e-7 && size >= 1e-9 && !b->is_linear) { /* rounding errors: the whole correction */
            for (int i = 0; i < n; i++) C(b->unknown[i])[0] = b->keep[i] - b->du[i];
            now = residual(m, b, row_max);
        }
        if (!isfinite(now)) break;
        if (b->lu.ready == 2 && size < 1e-9) { /* the equations that were left out must hold too */
            bad = !(now < 1e-9 * (1.0 + b->n));
            if (!bad) m->singular++;
            break;
        }
        if (size <= 4e-16 || (size < 1e-7 && size >= 0.2 * before && (!better || part == 1.0)) || (size < 1e-9 && !b->is_linear)) {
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
            before = raw(all * sizeof(double));
            if (!before) return 1;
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
            before = raw(all * sizeof(double));
            if (!before) return 1;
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
    double *fresh = raw((n_reinit + 1) * sizeof(double));
    int bad = 0;
    *rounds = 1;
    if (!fresh) return 1;
    for (*rounds = 1;; ++*rounds) {
        m->attempt = *rounds, m->unsettled = 0;
        if ((bad = pm_values_from(m, plan, 0))) break;
        int changed = m->unsettled;
        for (int i = 0; i < n_reinit; i++) fresh[i] = C(value[i])[0];
        for (int i = 0; i < n_reinit; i++) {
            double *x = C(state[i]);
            if (C(active[i])[0] == 0.0 || x[0] == fresh[i] || (isnan(x[0]) && isnan(fresh[i]))) continue;
            x[0] = fresh[i], changed = 1;
        }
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

/* The orders 1 to top of some operations, one operation after the other: possible where nothing is integrated. */
static void series(Model *m, const int *list, int n, int top) {
    for (int q = 0; q < n; q++) {
        const int i = list[q];
        double *y = C(m->out[i]);
        const double *a = C(m->a[i]), *b = C(m->b[i]);
        switch (m->op[i]) {
        case ADD: for (int k = 1; k <= top; k++) y[k] = a[k] + b[k]; break;
        case SUB: for (int k = 1; k <= top; k++) y[k] = a[k] - b[k]; break;
        case NEG: for (int k = 1; k <= top; k++) y[k] = -a[k]; break;
        case COPY: for (int k = 1; k <= top; k++) y[k] = a[k]; break;
        case SCALE: for (int k = 1; k <= top; k++) y[k] = a[0] * b[k]; break;
        case DIVS: for (int k = 1; k <= top; k++) y[k] = a[k] / b[0]; break;
        case IF: {
            const double *z = a[0] != 0.0 ? b : C(m->x[i]);
            for (int k = 1; k <= top; k++) y[k] = z[k];
            break;
        }
        default:
            for (int k = 1; k <= top; k++) evalk(m, list + q, 1, k);
        }
    }
}

/* The orders 1 to top of the unknowns of linear equations whose matrix does not change with time, all at once. */
static void solve_orders(Model *m, Block *b, int top) {
    const Factor *f = &b->lu;
    const int n = b->n, K = m->orders;
    double *w = b->wide;
    for (int i = 0; i < n; i++) {
        double *u = C(b->unknown[i]);
        for (int k = 1; k <= top; k++) u[k] = 0.0;
    }
    series(m, b->opsk, b->nk, top);
    for (int i = 0; i < n; i++) {
        double *x = w + (size_t)i * K;
        const double *r = C(b->residual[f->row_of[i]]);
        for (int k = 1; k <= top; k++) x[k] = r[k];
        for (int e = f->start[i]; e < f->diag[i]; e++) {
            const double v = f->val[e], *y = w + (size_t)f->col[e] * K;
            for (int k = 1; k <= top; k++) x[k] -= v * y[k];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double *x = w + (size_t)i * K, *u = C(b->unknown[f->col_of[i]]);
        for (int e = f->diag[i] + 1; e < f->start[i + 1]; e++) {
            const double v = f->val[e], *y = w + (size_t)f->col[e] * K;
            for (int k = 1; k <= top; k++) x[k] -= v * y[k];
        }
        const double d = f->val[f->diag[i]];
        for (int k = 1; k <= top; k++) x[k] /= d;
        for (int k = 1; k <= top; k++) u[k] = -x[k];
    }
    series(m, b->opsd, b->nd, top);
}

/* the higher orders of a plan when those of the states are there */
static void higher(Model *m, Plan *p, int top) {
    for (int i = 0; i < p->steps; i++) {
        if (p->kind[i] == 0) series(m, p->listk[i], p->lenk[i], top);
        else if (p->kind[i] == 1) {
            double *y = C(p->arg[i]);
            const double *x = C(p->list0[i][0]);
            for (int k = 1; k <= top; k++) y[k] = x[k];
        } else {
            Block *b = &m->blocks[p->arg[i]];
            if (b->is_linear == 2 && b->lu.ready == 1) solve_orders(m, b, top);
            else
                for (int k = 1; k <= top; k++) solvek(m, b, k);
        }
    }
}

/* the higher orders, after pm_values */
API int pm_expand(Model *m, int plan, int top) {
    Plan *all = &m->plans[plan], *p = all->core < 0 ? all : &m->plans[all->core];
    if (top > 0) integrate(m, 0);
    for (int k = 1; k <= top; k++) {
        for (int i = 0; i < p->steps; i++) {
            if (p->kind[i] == 0) evalk(m, p->listk[i], p->lenk[i], k);
            else if (p->kind[i] == 1) C(p->arg[i])[k] = C(p->list0[i][0])[k];
            else solvek(m, &m->blocks[p->arg[i]], k);
        }
        if (k < top) integrate(m, k);
    }
    if (all->core >= 0) higher(m, &m->plans[all->tail], top);
    return 0;
}

/* All coefficients when those of the free states are given: no equation is integrated. */
API int pm_given(Model *m, int plan, int top) {
    int bad = pm_values_from(m, plan, 0);
    if (bad) return bad;
    higher(m, &m->plans[plan], top);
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
    Plan *p = &m->plans[m->plans[plan].core < 0 ? plan : m->plans[plan].core];
    double *base = raw((n + 1) * sizeof(double));
    if (!base) return;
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
        int op = m->op[i];
        const double *a = C(m->a[i]), *b = C(m->b[i]);
        if (!isnan(m->hint[r])) m->mode[r] = m->hint[r]; /* conditions used at events only are not evaluated in between */
        double f = 1.0, big = 0.0, moving = 0.0;
        if (op == FLOOR || op == CURVE || op == HISTORY || op == BELT) {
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
            else if (op == BELT) {
                const Belt *w = &m->belts[m->x[i]];
                lo = -INFINITY, hi = INFINITY;
                if (w->from_where < 3) { /* the positions at which it is the turn of another piece */
                    const double one = belt_place(m, w, 0), two = belt_place(m, w, 1);
                    if (w->far) hi = fmin(fmax(one, two), w->edge); /* it moves this way as long as it leaves here */
                    else lo = fmax(fmin(one, two), w->edge);
                }
            }
            else curve_data(&m->curves[m->x[i]], mode, &lo, &hi, &origin, q);
            double keep = p[0], up = 2.0, down = 2.0;
            const double tol = fmax(1e-13 * big, m->noise[r] * m->loose);
            if (isfinite(lo)) {
                p[0] = keep - lo;
                down = leaves(p, n, tol, room);
            }
            if (isfinite(hi)) {
                for (int k = 1; k < n; k++) p[k] = -p[k];
                p[0] = hi - keep;
                up = leaves(p, n, tol, room);
                if (up > 1.0 && fabs(p[0]) <= 1e-13 * big && n > 1 && p[1] == 0.0 && op == CURVE) up = 2.0;
            }
            when[r] = up < down ? up : down;
            if (when[r] <= 1.0) {
                if (op == BELT) next[r] = mode + 1.0;
                else if (op == FLOOR || op == HISTORY) next[r] = up < down ? mode + 1.0 : mode - 1.0;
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
            if (m->noise[r] < 0.0) { /* another condition has made it jump */
                double v = compares(op, a[0], b[0]);
                m->scale[r] = fabs(a[0]) + fabs(b[0]);
                if (v != m->mode[r]) when[r] = first = 0.0, next[r] = v;
                continue;
            }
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
            double least = 1e-13 * sum + 1e-15 * big;
            if (op == EQ || op == NE) { /* what is equal and moves is so for a moment only */
                double change = 0.0;
                for (int k = 1; k < n; k++) change += fabs(p[k]);
                if ((m->mode[r] != 0.0) == (op == EQ) && change > least && change > m->noise[r]) {
                    when[r] = first = 0.0;
                    next[r] = op == NE;
                }
                continue;
            }
            if (least < m->noise[r]) least = m->noise[r];
            if (least < 2.0 * moving) least = 2.0 * moving;
            when[r] = leaves(p, n, least, room);
            next[r] = m->mode[r] == 0.0;
        }
        if (when[r] < first) first = when[r];
    }
    return first;
}

/* ------------------------------------------------------------------------------------------- moving in time */

/* Whether the last terms of a series are rounding errors: they are as large as those a few orders below, while the terms of
 * a series that is worth something at this distance become smaller. Beyond `most` they are no rounding errors, but the
 * series diverges at this distance. */
static int is_noise(const double *x, int top, double s, double most) {
    double f = 1.0, low = 0.0, high = 0.0;
    for (int k = 1; k <= top; k++) {
        f *= s;
        if (k >= top - 5 && k < top - 1) low = fmax(low, fabs(x[k]) * f);
        if (k >= top - 1) high = fmax(high, fabs(x[k]) * f);
    }
    return top > 6 && low <= 10.0 * high && high <= most;
}

/* The series of something that is zero but for rounding errors, such as the length of a vector of zeros, says nothing: it is
 * constant then. A series that begins at zero is another matter: its first terms are not as small, or it holds for a part of
 * the step at least. Whether the choice was right is checked at the end of the step. */
static int is_nothing(Model *m, int i, int top, double s) {
    double *x = C(m->watch[i]);
    const double most = 1e-9 * fabs(m->rest[i]);
    if (!(fabs(x[0]) <= most) || !(fabs(x[1]) * s <= most) || !(fabs(x[2]) * s * s <= most)) return 0;
    if (!is_noise(x, top, s, INFINITY) || !is_noise(x, top, s / 64.0, INFINITY)) return 0;
    for (int k = 1; k <= top; k++) x[k] = 0.0;
    return 1;
}

/* `cap` limits this step, `whole` is the time that is left. */
static double step_size(Model *m, int top, double tol, double cap, double whole) {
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
    double brief = h; /* what results that nothing else needs would like to have */
    for (int i = 0; i < m->n_watch; i++) {
        const double *x = C(m->watch[i]);
        double v = fabs(x[0]);
        if (v > m->size[i] && isfinite(v)) m->size[i] = v;
        double allow = m->watch_tol * (m->size[i] + m->floor_[i]) + m->haze[i];
        for (int k = top - 1; k <= top && k > 0; k++) {
            v = fabs(x[k]);
            if (isnan(v) && isfinite(x[0]) && !m->lenient) return NAN;
            if (v > 0.0 && isfinite(v)) {
                const double now = m->shown[i] ? brief : h;
                double p = v, limit = allow; /* x h^k <= allow? the power is taken only if it matters */
                for (int j = 0; j < k; j++) p *= now;
                if (p > limit) {
                    if (is_nothing(m, i, top, now)) break;
                    double s = pow(allow / v, 1.0 / k);
                    if (s < now) {
                        if (m->shown[i]) brief = s;
                        else h = s;
                    }
                }
            }
        }
    }
    /* Such a result may be singular for a moment, like the angle of something that passes through zero. The steps become
     * shorter there, but not without end. */
    m->usual = h;
    if (brief < 0.01 * h) brief = 0.01 * h;
    if (brief < h) {
        h = brief;
        for (int i = 0; i < m->n_watch; i++) /* what has no series there keeps its value for this short time */
            if (m->shown[i]) {
                double *x = C(m->watch[i]), v = 0.0, f = 1.0;
                for (int k = 1; k <= top; k++) f *= h, v = fmax(v, k < top - 1 ? 0.0 : fabs(x[k]) * f);
                if (!(v <= 1e2 * m->watch_tol * (m->size[i] + m->floor_[i]) + m->haze[i]))
                    for (int k = 1; k <= top; k++) x[k] = 0.0;
            }
    }
    /* After a point where a quantity is singular the steps grow quickly. Near one that has a kink, or with rounding errors in
     * its high orders, they would stay short for ever: a limit that rises with each such step ends this soon. */
    if (h > 1e-3 * most) {
        m->coarse = m->last_cut = 0.0;
        return h;
    }
    if (h < 2.0 * m->last_cut) m->coarse = m->coarse == 0.0 ? 1e-9 : m->coarse < 1e-4 ? 30.0 * m->coarse : 1e-3;
    if (h < m->coarse * whole) h = fmin(m->coarse * whole, cap);
    double least = 4e-15 * (m->unit + fabs(C(m->clock)[0]));
    if (h < least) h = least < 1e-3 * most ? least : 1e-3 * most;
    m->last_cut = h;
    return h;
}

/* How much shorter (< 1) a step must be for the watched series about its middle to hold; `which` limits it most. */
static double watched(Model *m, int top, double half, int *which) {
    double worst = 0.0;
    *which = -1;
    for (int i = 0; i < m->n_watch; i++) {
        const double *x = C(m->watch[i]);
        double v = fabs(x[0]), f = 1.0;
        if (v > m->size[i] && isfinite(v)) m->size[i] = v;
        double large = m->size[i]; /* a small difference is not better known than its terms */
        for (int k = m->terms[i]; k < m->terms[i + 1]; k++) large = fmax(large, fabs(C(m->term[k])[0]));
        for (int k = 1; k < top; k++) f *= half;
        v = fabs(x[top - 1]) * f + fabs(x[top]) * f * half;
        double allow = m->watch_tol * (large + m->floor_[i]) + m->haze[i];
        /* What an error of the slope does to the variable itself, in such a short time, is far below its tolerance. */
        if (m->slope_of[i] >= 0) allow += 1e-12 * fabs(C(m->slope_of[i])[0]) / half;
        v /= allow;
        if (v > 1.0 && is_nothing(m, i, top, half)) continue;
        if (m->slaved[i] && m->rest[i] > 0.0) continue;
        if (isfinite(v) && v > worst) worst = v, *which = i;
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
API double pm_step_size(Model *m, int top, double tol, double cap) { return step_size(m, top, tol, cap, cap); }

/* What the series say of the watched quantities at the end of a step. */
static void foresee(Model *m, int top, double s) {
    for (int i = 0; i < m->n_watch; i++) m->guess[i] = horner(C(m->watch[i]), top + 1, s);
}

/* Whether something else has come true: a quantity may change so quickly within a step, for instance a smooth switch far
 * from its middle, that its series at the beginning shows nothing of it. What stays although the step has become much
 * shorter is a jump, or rounding errors; the latter are allowed for from then on. The values of the plan are there
 * afterwards. */
static int surprised(Model *m, int plan, double length) {
    const int last = m->tries >= 8;
    int found = 0;
    m->hazy = 0;
    for (int i = 0; i < m->n_watch; i++)
        if (!isfinite(m->guess[i])) return 0; /* something has no value already */
    if (pm_values_from(m, plan, 0)) return m->tries = 0;
    for (int i = 0; i < m->n_watch; i++) {
        const double v = C(m->watch[i])[0], d = fabs(v - m->guess[i]), most = 1e3 * m->watch_tol;
        if (!(d <= most * (fmax(m->size[i], fabs(v)) + m->floor_[i]))) m->hazy = 1;
        if (isfinite(v) && d <= most * (fmax(m->size[i], fabs(v)) + m->floor_[i]) + m->haze[i]) {
            if (m->haze[i] > 0.0) { /* less for some time: the vector may have become long enough to have an angle */
                m->jumps[i] = d > 1e-3 * m->haze[i] ? 0 : m->jumps[i] + 1;
                m->haze[i] *= m->jumps[i] < 10 ? 0.98 : m->haze[i] > 1e-3 * m->watch_tol ? 0.1 : 0.0;
            }
            continue;
        }
        if (m->shown[i]) {
            if (m->tries >= 4 && isfinite(d)) m->haze[i] = fmax(m->haze[i], 8.0 * d); /* no step is short enough */
            if (m->tries >= 4 || length <= 0.04 * m->usual) continue;
        }
        found = 1;
        if (isfinite(d) && d > m->off[i]) m->off[i] = d;
        if (!last) break;
        /* A jump of something that decides a condition counts only once; what jumps again and again is made of rounding
         * errors, such as the angle of a vector that is zero. */
        m->jumps[i] = m->jumps[i] + 1;
        if (isfinite(d) && (m->rest[i] > 0.0 || d <= 1e-3 * m->size[i] || m->jumps[i] > 3)) m->floor_[i] += 4.0 * m->off[i] / most;
    }
    if (!found || last) {
        if (m->tries) memset(m->off, 0, m->n_watch * sizeof(double));
        return m->tries = 0;
    }
    m->tries++;
    return 1;
}

/* Whether a change that is said to happen where the step begins contradicts the values there. */
static int untimely(const Model *m, const double *when, const double *next, double first) {
    for (int r = 0; r < m->n_rel; r++) {
        const int i = m->rel_op[r];
        if (i < 0 || !(when[r] <= first + 1e-12)) continue;
        const int op = m->op[i];
        const double a = C(m->a[i])[0], mode = m->mode[r];
        double left, size = fabs(a);
        if (op == FLOOR) left = next[r] > mode ? mode + 1.0 - a : a - mode;
        else if (op == LT || op == LE || op == GT || op == GE) {
            const double b = C(m->b[i])[0];
            left = (op == LT || op == LE) == (mode != 0.0) ? b - a : a - b;
            size += fabs(b);
        } else
            continue;
        if (left > 1e-12 * size + m->noise[r]) return 1;
    }
    return 0;
}

static void forget_last(Model *m) {
    for (int i = 0; i < m->n_history; i++) m->history[i].n = m->history[i].before, m->history[i].until = m->history[i].once;
}

/* The part of a step in which no function takes another course. */
static double course(Model *m, int top, double h, double back, double least) {
    double s = h;
    m->loud = 0;
    for (int i = 0; i < m->n_links; i++) {
        Link *l = &m->links[i];
        if (!l->sub || l->order < 1 || !l->sub->n_rel) continue;
        double first = pm_crossing(l->sub, l->order, h, back, l->when, l->next);
        if (first <= 1.0) { /* a little beyond the change, so that the next step takes the other course */
            l->beyond = first <= 1e-9 ? (l->beyond > 0.0 ? 32.0 * l->beyond : 1e-9) : 0.0;
            double t = (first + (l->beyond > 0.0 ? l->beyond : 1e-13)) * h;
            if (t < s) s = t, m->loud = l->loud;
        } else
            l->beyond = 0.0;
    }
    for (int i = 0; i < m->n_belts; i++) { /* the moment at which it came in must be right as well */
        const Belt *w = &m->belts[i];
        if (w->from_where != 1 && w->from_where != 2) continue;
        const double *r = C(w->out);
        for (int k = top - 1; k <= top; k++) {
            const double t = pow(1e-11 * (m->unit + fabs(r[0])) / fabs(r[k]), 1.0 / k) + back;
            if (t < s) s = t, m->loud = 0;
        }
    }
    return s < least ? least : s;
}

/* Whether the slopes of the states stay as they were when the steps began to shrink. Then a point where something like
 * x^(1/3) has no slope is crossed with straight lines. The slope of a state that grows without bound, or ends like the
 * square root of the time that is left, becomes larger and larger instead. */
static int across(Model *m, int top, double h) {
    for (int i = 0; i < m->n_chain; i++) {
        const double *x = C(m->chain_x[i]);
        if (!(fabs(x[1]) * h <= 1e-7 * (fabs(x[0]) + m->abs_tol[i]) || fabs(x[1]) <= 1.5 * fabs(m->first_slope[i]))) return 0;
    }
    for (int i = 0; i < m->n_chain; i++) m->left[i] = C(m->chain_x[i])[1];
    for (int i = 0; i < m->n_watch; i++) {
        double *x = C(m->watch[i]);
        for (int k = 1; k <= top; k++) x[k] = 0.0;
    }
    for (int i = 0; i < m->n_chain; i++) { /* some states are watched as well */
        double *x = C(m->chain_x[i]);
        x[1] = m->left[i];
        for (int k = 2; k <= top; k++) x[k] = 0.0;
    }
    return 1;
}

/* Steps until `stop`, a change of a condition, or `most` steps. For each step its start, its length and the
 * coefficients of the slots in `keep`. Returns the number of steps; `why`: 0 the end, 1 a condition, 2 no more room,
 * 3 no solution, 4 a step too small, 6 no series at this moment. */
API int pm_run(Model *m, int plan, int clock, double stop, int top, double tol, double cap, double least, int most, int n_keep,
               const int *keep, double *begin, double *length, double *store, double *when, double *next, int *why) {
    int done = 0, cut;
    double *t = C(clock), limit = INFINITY;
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
        m->brief = INFINITY;
        pm_expand(m, plan, top);
        double h = step_size(m, top, tol, fmin(fmin(cap, limit), left), fmin(cap, left));
        if (isnan(h)) { /* the values are there, their series is not: sqrt(x) where x begins to grow from 0 */
            *why = 6;
            break;
        }
        /* Shorter and shorter in a regular way: the series of the states tell of a singular point just ahead. */
        m->shrunk = h < 0.8 * m->last_h && h < 1e-10 * (m->unit + fabs(t[0])) ? m->shrunk + 1 : 0;
        m->last_h = h;
        if (m->shrunk == 1)
            for (int i = 0; i < m->n_chain; i++) m->first_slope[i] = C(m->chain_x[i])[1];
        double jump = 1e-10 * (m->unit + fabs(t[0]));
        const int over = m->shrunk >= 5 && jump < left && across(m, top, jump);
        if (over) h = jump, m->shrunk = 0;
        if (!(h > least * (m->unit + fabs(t[0]))) && h < left) {
            *why = 4;
            break;
        }
        if (left - h < 0.02 * h) h = left;
        cut = over, m->loud = 0;
        if (m->brief < h) h = m->brief, cut = 1;
        if (m->n_links + m->n_belts && !over) {
            double s = course(m, top, h, 0.0, 4e-16 * (m->unit + fabs(t[0])));
            if (s < h) h = s, cut = 1;
        }
        double first = over ? 2.0 : pm_crossing(m, top, h, 0.0, when, next);
        int hit = first <= 1.0;
        double taken = hit ? first * h : h;
        begin[done] = t[0], length[done] = taken;
        for (int i = 0; i < n_keep; i++) memcpy(store + ((size_t)done * n_keep + i) * (top + 1), C(keep[i]), (top + 1) * sizeof(double));
        if (hit) {
            for (int r = 0; r < m->n_rel; r++) when[r] = when[r] <= first + 1e-12 ? 1.0 : 0.0;
        }
        done++;
        if (taken > 0.0) remember(m, t[0], t[0], t[0] + taken);
        /* a change of a condition is believed if the series that predicts it says the truth there */
        const double tiny = 100.0 * least * (m->unit + fabs(t[0])); /* there is no use in steps below this */
        const int check = !cut && taken > tiny && (taken > 1e-9 * cap || (hit && m->coarse > 0.0));
        if (check) foresee(m, top, taken);
        for (int i = 0; i < m->n_chain; i++) m->left[i] = C(m->chain_x[i])[0];
        move(m, top, taken);
        t[0] = !hit && h == left ? stop : t[0] + taken;
        if (!hit && m->n_constraints && pm_project(m, 4)) {
            *why = 3;
            break;
        }
        const int wrong = check && surprised(m, plan, taken);
        if (hit && !wrong) {
            *why = 1;
            break;
        }
        if (wrong) {
            done--;
            for (int i = 0; i < m->n_chain; i++) C(m->chain_x[i])[0] = m->left[i];
            t[0] = begin[done], limit = fmax(0.25 * taken, tiny);
            forget_last(m);
        } else
            limit *= 4.0;
        if (cut && !wrong && m->loud) {
            *why = 8;
            break;
        }
    }
    return done;
}

/* ------------------------------------------------------------------------- the implicit method (see stiff.py) */

typedef struct {
    int s, top, n, all; /* degree, order of the right side, free states, all states */
    int *free, *slope, *state;
    double *usual; /* the usual sizes of all states */
    int *seen; /* places of the slopes among the watched quantities, or -1 */
    double *project, *full, *last, *abs; /* s by top + 1, top + 1 by s, top + 1, n */
    int *kind;                           /* of each eigenvalue: 0 real, 1 complex, 2 the conjugate of the one before */
    double *value, *vectors, *back;      /* complex numbers as pairs */
    double *jac, *lu;
    int *pivot;
    int have_jac;
    double lu_h;
    double *a, *coef, *f, *r, *w, *start, *before, *last_coef, *unit, *tmp;
    double *noise, *shift; /* rounding errors that Newton's method has met in each state, and its last correction */
    int stuck;
    int same, wait; /* steps of about equal length, and after how many a much longer one is tried */
    double probe;   /* the length before such a trial, or 0 */
    double first; /* the length of the first step that held after the last event */
    int shortened; /* how many times in succession for the sake of the watched series */
    int short_which; /* by which of them, */
    double short_half, short_worst; /* at which half length, and how much its last terms exceeded what is allowed */
    double last_middle, last_half; /* of the step before; last_half = 0: none */
    long long tried, taken, rounds, jacobians;
} Stiff;

API void pm_stiff_free(Stiff *q);

API Stiff *pm_stiff_new(int s, int top, int n, const int *free_, const int *slope, int all, const int *state, const double *usual, const double *abs_,
                        const double *project, const double *full, const double *last, const int *kind, const double *value,
                        const double *vectors, const double *back) {
    Stiff *q = zeros(1, sizeof(Stiff));
    if (!q) return NULL;
    q->s = s, q->top = top, q->n = n, q->all = all;
    q->free = ints(free_, n), q->slope = ints(slope, n), q->state = ints(state, all), q->usual = reals(usual, all);
    q->abs = reals(abs_, n), q->project = reals(project, s * (top + 1)), q->full = reals(full, s * (top + 1));
    q->last = reals(last, top + 1), q->kind = ints(kind, s), q->value = reals(value, 2 * s);
    q->vectors = reals(vectors, 2 * s * s), q->back = reals(back, 2 * s * s);
    q->jac = zeros((size_t)n * n + 1, sizeof(double)), q->lu = zeros((size_t)2 * s * n * n + 1, sizeof(double));
    q->pivot = zeros((size_t)s * n + 1, sizeof(int));
    int m = top + 1;
    q->a = zeros((size_t)s * n + 1, sizeof(double)), q->coef = zeros((size_t)m * n + 1, sizeof(double));
    q->f = zeros((size_t)m * n + 1, sizeof(double)), q->r = zeros((size_t)s * n + 1, sizeof(double));
    q->w = zeros((size_t)2 * s * n + 1, sizeof(double)), q->start = zeros(n + 1, sizeof(double));
    q->before = zeros(all + 1, sizeof(double)), q->last_coef = zeros((size_t)m * n + 1, sizeof(double));
    q->unit = zeros(m + 1, sizeof(double)), q->tmp = zeros(4 * (size_t)n + m + 1, sizeof(double));
    q->noise = zeros(n + 1, sizeof(double)), q->shift = zeros(n + 1, sizeof(double));
    q->lu_h = -1.0, q->wait = 3;
    q->seen = NULL;
    if (starved) {
        pm_stiff_free(q);
        return NULL;
    }
    return q;
}

API void pm_stiff_free(Stiff *q) {
    if (!q) return;
    free(q->free), free(q->slope), free(q->state), free(q->abs), free(q->project), free(q->full), free(q->last), free(q->kind);
    free(q->value), free(q->vectors), free(q->back), free(q->jac), free(q->lu), free(q->pivot), free(q->a), free(q->coef);
    free(q->f), free(q->r), free(q->w), free(q->start), free(q->before), free(q->last_coef), free(q->unit), free(q->tmp);
    free(q->noise), free(q->shift), free(q->seen), free(q->usual);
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
    if (pm_given(m, m->plans[plan].core < 0 ? plan : m->plans[plan].core, q->top)) return 1;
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
    for (int i = 0; i < m->n_blocks; i++) { /* a step that was too long may have left values without a meaning */
        Block *b = &m->blocks[i];
        for (int k = 0; k < b->n; k++) C(b->unknown[k])[0] = b->good[k];
    }
    C(clock)[0] = t;
}

static void keep_unknowns(Model *m) {
    for (int i = 0; i < m->n_blocks; i++) {
        Block *b = &m->blocks[i];
        for (int k = 0; k < b->n; k++) b->good[k] = C(b->unknown[k])[0];
    }
}

/* Whether the states that follow from the constraints go on where they were: the constraints may have other solutions. */
static int joined(Model *m, Stiff *q, double half, double tol) {
    for (int i = 0; i < q->all; i++) {
        const double d = fabs(horner(C(q->state[i]), q->top + 1, -half) - q->before[i]);
        if (!(d <= 1e5 * tol * (fabs(q->before[i]) + q->usual[i]))) return 0;
    }
    return 1;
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
        if (q->noise[i] > 0.0) scale[i] += q->noise[i] < 1e3 * scale[i] ? q->noise[i] : 1e3 * scale[i];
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
    int fresh = 0, slow = 0, why = 2, still = 0, stray = 0, bad;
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
            /* at values that may be far from the solution: it serves the rounds that follow, not another step */
            stray = round ? 2 * (before * tol > 1e-2) : q->last_half > 0.0;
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
            q->shift[i] = sum;
            sum /= scale[i];
            if (!(sum <= size)) size = sum;
        }
        if (!isfinite(size) || (size > 100.0 * before && size * tol > 1.0)) break;
        /* A pressure may follow from a mass of which the last digits count, so what is left of the error must be far below
         * the tolerance, or no longer become smaller. */
        if (size < 1e-4) { /* the series that are there are good enough */
            why = -1;
            break;
        }
        if (size < 0.3 && (size * (size / before) < 1e-3 && before < INFINITY || size > 0.3 * before)) {
            why = 0;
            break;
        }
        if (size > 0.3 * before) {
            slow++;
            if (slow > 3 && size < 30.0 && before < 30.0) still = 1;
            if ((size > 2.0 * before && fresh) || slow > 3) break;
        }
        before = size;
    }
    if (why > 0) {
        stiff_restore(m, q, clock, t);
        /* The corrections neither grow nor shrink, with a new Jacobian and in steps of different lengths: rounding errors, for
         * instance of a small difference of large quantities. Shorter steps do not help, a tolerance above them does. */
        if (still) q->stuck += 2;
        if (still && q->stuck >= 4) {
            for (int i = 0; i < n; i++)
                if (q->shift[i] > 0.1 * scale[i] && 5.0 * q->shift[i] > q->noise[i]) q->noise[i] = 5.0 * q->shift[i];
            q->stuck = 0;
            *proposal = h;
            return why;
        }
        if (!fresh && q->have_jac) {
            q->have_jac = 0;
            *proposal = h;
        } else {
            if (stray) q->have_jac = 0;
            *proposal = 0.25 * h;
        }
        return why;
    }
    if (stray == 2) q->have_jac = 0;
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
            /* The derivative of something very stiff follows each error of it, a million times larger, so that its series
             * never holds. What counts is the state, which was just examined. */
            if (part && q->seen[i] >= 0) m->slaved[q->seen[i]] = real >= 0 && 1e3 * v * scale[i] < half * fabs(q->f[q->top * n + i]);
        }
    }
    double factor = 0.85 * pow(1.0 / (size > 1e-12 ? size : 1e-12), 1.0 / (s + 1));
    if (!isfinite(size) || size > 1.0) {
        stiff_restore(m, q, clock, t);
        if (!(factor > 0.1)) factor = 0.1;
        *proposal = h * (factor < 0.8 ? factor : 0.8);
        return 1;
    }
    if (m->plans[plan].core >= 0 && pm_given(m, m->plans[plan].tail, q->top)) { /* what follows from the states */
        stiff_restore(m, q, clock, t);
        *proposal = 0.25 * h;
        return 3;
    }
    if (q->n < q->all && !joined(m, q, half, tol)) {
        stiff_restore(m, q, clock, t);
        q->have_jac = 0, q->last_half = 0.0;
        *proposal = 0.25 * h;
        return 2;
    }
    int which;
    double shorter = watched(m, q->top, half, &which);
    for (int round = 0; round < 100 && shorter < 1.3; round++) {
        /* what does not become smaller in much shorter steps either is made of rounding errors, however large it is */
        const double part = m->rest[which] < 0.0 ? 1e-7 : q->shortened < 8 ? 1e-6 : INFINITY;
        if (!is_noise(C(m->watch[which]), q->top, half, part * (m->size[which] + fabs(m->rest[which])))) break;
        const double *x = C(m->watch[which]);
        double f = 1.0;
        for (int k = 1; k < q->top; k++) f *= half;
        m->floor_[which] += 10.0 * f * (fabs(x[q->top - 1]) + half * fabs(x[q->top])) / m->watch_tol;
        shorter = watched(m, q->top, half, &which);
    }
    for (int round = 0; round < 20 && shorter < 0.9 && q->shortened; round++) {
        /* The last terms of a series become smaller by a high power of the length. If they do not, they are rounding errors. */
        const double worst = pow(0.9 / shorter, q->top), ratio = half / q->short_half;
        if (which != q->short_which || !(worst > q->short_worst * ratio * ratio * ratio)) break;
        m->floor_[which] += 3.0 * worst * (m->size[which] + m->floor_[which]);
        shorter = watched(m, q->top, half, &which);
    }
    if (shorter < 0.9 && q->shortened < (m->shown[which] ? 3 : 8)) {
        q->shortened++;
        q->short_half = half, q->short_which = which, q->short_worst = pow(0.9 / shorter, q->top);
        stiff_restore(m, q, clock, t);
        *proposal = h * (shorter > 0.1 ? shorter : 0.1);
        return 1;
    }
    q->shortened = 0;
    if (q->stuck > 0) q->stuck--;
    if (shorter < factor) factor = shorter > 0.9 ? shorter : 0.9;
    memcpy(q->last_coef, q->coef, (size_t)(s + 1) * n * sizeof(double));
    q->last_middle = t + half, q->last_half = half;
    q->taken++;
    *proposal = h * (factor < 10.0 ? factor : 10.0);
    /* A step that could grow a little keeps its length, and with it the factors. */
    if (*proposal > h && *proposal < 1.3 * h) *proposal = h;
    /* Near the time constant of something that decays quickly, the small errors that are allowed excite it again and again,
     * and the steps do not become longer. Much longer ones, which damp it, are tried from time to time. */
    if (q->probe > 0.0) q->wait = h > 3.0 * q->probe ? 3 : q->wait < 300 ? 4 * q->wait : 1000, q->probe = 0.0;
    if (*proposal < 1.3 * h && shorter > 1.3) {
        q->same++;
        if (q->same > q->wait) *proposal = 100.0 * h, q->same = 0, q->probe = h;
    } else
        q->same = 0;
    return 0;
}

static void find_slopes(Model *m, Stiff *q) {
    q->seen = zeros(q->n + 1, sizeof(int));
    if (!q->seen) return;
    for (int i = 0; i < q->n; i++) {
        q->seen[i] = -1;
        for (int j = 0; j < m->n_watch; j++)
            if (m->watch[j] == q->slope[i]) q->seen[i] = j;
    }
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
    if (!q->seen) find_slopes(m, q);
    if (!q->seen) return 0;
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
        const int again = q->last_half == 0.0; /* a new start, and what decays quickly after an event does so after each */
        if (again && !failures && q->first > 0.0 && *next_h > 100.0 * q->first) *next_h = 100.0 * q->first;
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
        if (!failures) keep_unknowns(m);
        int bad = stiff_step(m, q, plan, clock, now, h, tol, &proposal);
        if (bad) {
            *next_h = proposal;
            if (++failures > 60 || proposal < 1e-15 * (1e-9 * m->unit + fabs(now))) {
                *why = bad == 3 ? 3 : 4;
                break;
            }
            continue;
        }
        failures = 0;
        if (again) q->first = h;
        double first = pm_crossing(m, q->top, h, 0.5 * h, when, next);
        int hit = first <= 1.0, cut = 0;
        double taken = hit ? first * h : h;
        if (m->n_links + m->n_belts) {
            double s = course(m, q->top, h, 0.5 * h, 4e-16 * (m->unit + fabs(now)));
            if (s < taken) taken = s, hit = 0, cut = 1, q->last_half = 0.0;
        }
        begin[done] = now, length[done] = taken, whole[done] = h;
        double *out = store + (size_t)done * n_keep * m->orders;
        memset(out, 0, (size_t)n_keep * m->orders * sizeof(double));
        for (int i = 0; i < n_keep; i++) memcpy(out + (size_t)i * m->orders, C(keep[i]), K * sizeof(double));
        done++;
        if (taken > 0.0) remember(m, now, now + 0.5 * h, now + taken);
        foresee(m, q->top, taken - 0.5 * h);
        for (int i = 0; i < q->all; i++) {
            double *x = C(q->state[i]);
            double v = horner(x, K, taken - 0.5 * h);
            memset(x, 0, m->orders * sizeof(double));
            x[0] = v;
        }
        t[0] = !hit && !cut && h == left ? stop : now + taken;
        if (!(h == left && proposal > h) || proposal > *next_h) *next_h = proposal;
        int wrong = hit && h > 1e-13 * (m->unit + fabs(now)) && surprised(m, plan, INFINITY);
        /* The angle of a vector that is almost zero may turn so quickly that its series is of no use in a step that is
         * short enough for the states. Such a series does not tell when a condition changes. */
        if (hit && !wrong && m->doubts < 24 && (m->hazy || (taken <= 1e-6 * h && untimely(m, when, next, first)))) wrong = 1, m->doubts++;
        if (!wrong) m->doubts = 0;
        if (wrong) { /* the series that say so are wrong there */
            done--;
            stiff_restore(m, q, clock, now);
            q->last_half = 0.0, *next_h = 0.25 * h;
            forget_last(m);
            continue;
        }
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
        if (!cut && taken > 1e-9 * left && surprised(m, plan, INFINITY)) {
            done--;
            stiff_restore(m, q, clock, now);
            q->last_half = 0.0, *next_h = 0.25 * taken;
            forget_last(m);
            continue;
        }
        if (m->n_constraints && worn(m)) {
            *why = 7;
            break;
        }
        if (cut && m->loud) {
            *why = 8;
            break;
        }
    }
    if (m->n_links) freeze_links(m, 0);
    return done;
}

/* the steps of a plan after blocks that are solved first */
API int pm_plan_after(Model *m, int plan, int n, const int *blocks) {
    const int core = m->plans[plan].core < 0 ? -1 : pm_plan_after(m, m->plans[plan].core, n, blocks);
    if (starved) return -1;
    m->plans = longer(m->plans, m->n_plans, sizeof(Plan));
    if (starved) return -1;
    Plan *p = &m->plans[m->n_plans], *q = &m->plans[plan];
    const int steps = q->steps + n;
    p->steps = 0, p->core = core, p->tail = q->tail;
    p->kind = raw((steps + 1) * sizeof(int)), p->arg = raw((steps + 1) * sizeof(int));
    p->len0 = zeros(steps + 1, sizeof(int)), p->lenk = zeros(steps + 1, sizeof(int));
    p->list0 = zeros(steps + 1, sizeof(int *)), p->listk = zeros(steps + 1, sizeof(int *));
    m->n_plans++;
    if (starved) return -1;
    p->steps = steps;
    for (int i = 0; i < n; i++) p->kind[i] = 2, p->arg[i] = blocks[i], p->list0[i] = ints(NULL, 0), p->listk[i] = ints(NULL, 0);
    for (int i = 0; i < q->steps; i++) {
        int j = i + n;
        p->kind[j] = q->kind[i], p->arg[j] = q->arg[i], p->len0[j] = q->len0[i], p->lenk[j] = q->lenk[i];
        p->list0[j] = ints(q->list0[i], q->kind[i] == 1 ? 1 : q->len0[i]), p->listk[j] = ints(q->listk[i], q->lenk[i]);
    }
    return m->n_plans - 1;
}

API int pm_version(void) { return 12; }

#ifdef PM_PYTHON
/* An empty module, so that the usual tools build this file; `kernel.py` opens it with ctypes. */
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_kernel", NULL, -1, NULL, NULL, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__kernel(void) { return PyModule_Create(&module); }
#endif
