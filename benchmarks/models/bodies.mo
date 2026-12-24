model ThreeBodies "a periodic orbit of the restricted problem of three bodies (Arenstorf)"
  parameter Real m = 0.012277471; parameter Real M = 1 - m;
  Real x[1](start = {0.994}, each fixed = true); Real y[1](start = {0}, each fixed = true);
  Real u(start = 0, fixed = true); Real v(start = -2.00158510637908252240537862224, fixed = true);
  Real a = ((x[1] + m)^2 + y[1]^2)^1.5; Real b = ((x[1] - M)^2 + y[1]^2)^1.5;
equation
  der(x[1]) = u; der(y[1]) = v;
  der(u) = x[1] + 2*v - M*(x[1] + m)/a - m*(x[1] - M)/b;
  der(v) = y[1] - 2*u - M*y[1]/a - m*y[1]/b;
end ThreeBodies;
