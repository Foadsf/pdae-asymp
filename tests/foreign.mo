package F
  function inc input Integer x; output Integer y; external "C" y = iincr(x) annotation(Include="int iincr(int x) { return x + 1; }"); end inc;
  function scale input Real a[:]; input Real f; output Real b[size(a, 1)];
    external "C" scale_it(a, size(a, 1), f, b) annotation(Include="static void scale_it(const double *a, size_t n, double f, double *b) { for (size_t i = 0; i < n; i++) b[i] = f*a[i]; }"); end scale;
  function hello input String s; output String t; external "C" t = hello(s) annotation(Include="#include \"ModelicaUtilities.h\"
#include <string.h>
static const char *hello(const char *s) { char *t = ModelicaAllocateString(strlen(s) + 6); strcpy(t, \"hello \"); return strcat(t, s); }"); end hello;
  function dsum input Real m[:,:]; output Real s; external "C" annotation(Include="double dsum(const double *m, size_t a, size_t b) { return m[1]*a + b; }"); end dsum;
  function bad input Real x; output Real y; external "C" y = bad(x) annotation(Include="#include \"ModelicaUtilities.h\"
static double bad(double x) { if (x > 0) ModelicaFormatError(\"%s: %g\", \"too large\", x); return x; }"); end bad;
  class Table extends ExternalObject;
    function constructor input Real v[:]; output Table t; external "C" t = open_it(v, size(v, 1)) annotation(Include="#include <stdlib.h>
static void *open_it(const double *v, size_t n) { double *p = malloc((n + 1)*sizeof(double)); p[0] = n; for (size_t i = 0; i < n; i++) p[i + 1] = v[i]; return p; }"); end constructor;
    function destructor input Table t; external "C" close_it(t) annotation(Include="#include <stdlib.h>
static void close_it(void *t) { free(t); }"); end destructor;
  end Table;
  function get input Table t; input Integer k; output Real y; external "C" y = get_it(t, k) annotation(Include="static double get_it(void *t, int k) { return ((double *)t)[k]; }"); end get;
  model T
    parameter Integer p = inc(111);
    Table table = Table({5, 3, 1});
    Real a[2] = scale({1, 2}, 3);
    Real s = dsum([1, 10; 3, 4; 5, 6]);
    Boolean ok = hello("you") == "hello you";
    Real q(start = 0, fixed = true);
    parameter Real level = 0;
    Real z = bad(level);
  equation
    when sample(0.1, 0.1) then q = pre(q) + get(table, 2); end when;
  end T;
end F;
