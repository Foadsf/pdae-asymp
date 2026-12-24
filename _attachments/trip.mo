model Trip
  parameter Real L(unit = "m") = 200;
  parameter Real v(unit = "m/s", max = 30) = 40;
  Real duration(unit = "s");
  Real x(unit = "m", start = 0, fixed = true);
equation
  duration = L*v;
  der(x) = v;
end Trip;
