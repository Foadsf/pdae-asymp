model Sampled "A computer brings a cart back to its place. It looks only every h seconds"
  parameter Real h = 0.5 "time between two looks";
  Real x(start = 1, fixed = true) "position";
  Real v(start = 0, fixed = true) "velocity";
  discrete Real u(start = 0) "force / mass";
equation
  der(x) = v;
  der(v) = u;
algorithm
  when sample(0, h) then
    u := -x - v;
  end when;
  annotation(experiment(StopTime = 20));
end Sampled;
