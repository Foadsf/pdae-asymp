connector Pin Real v; flow Real i; end Pin;
model R Pin p; Pin n; parameter Real R = 1; equation p.v - n.v = R*p.i; p.i + n.i = 0; end R;
model C Pin p; Pin n; Real v(start = 0, fixed = true); equation v = p.v - n.v; der(v) = p.i; p.i + n.i = 0; end C;
model Ground Pin p; equation p.v = 0; end Ground;
model Source Pin p; Pin n; equation p.v - n.v = 1; p.i + n.i = 0; end Source;
partial model Ladder
  parameter Integer n = 15;
  Source s; R r[n]; C c[n]; Ground g;
equation
  connect(s.p, r[1].p); connect(s.n, g.p);
  for k in 1:n loop connect(r[k].n, c[k].p); connect(c[k].n, g.p); end for;
  for k in 1:n - 1 loop connect(r[k].n, r[k + 1].p); end for;
end Ladder;

model Ladder15 extends Ladder(n = 15); end Ladder15;
model Ladder200 extends Ladder(n = 200); end Ladder200;
model Ladder1000 extends Ladder(n = 1000); end Ladder1000;
