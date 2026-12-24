model Pendulum "in Cartesian coordinates, index 3"
  parameter Real L = 1; parameter Real g = 9.81;
  Real x(start = 0.6); Real y(start = -0.8, fixed = true); Real u(start = 0, fixed = true); Real v; Real f;
  Real energy = (u^2 + v^2)/2 + g*y;
equation
  der(x) = u; der(y) = v; der(u) = -f*x; der(v) = -f*y - g;
  x^2 + y^2 = L^2;
end Pendulum;
