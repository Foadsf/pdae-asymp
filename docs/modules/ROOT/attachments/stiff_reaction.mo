model StiffReaction "Robertson's reaction: a slow, a fast and a very fast step"
  Real a(start = 1, fixed = true);
  Real b(start = 0, fixed = true);
  Real c(start = 0, fixed = true);
equation
  der(a) = -0.04*a + 1e4*b*c;
  der(b) = 0.04*a - 1e4*b*c - 3e7*b^2;
  der(c) = 3e7*b^2;
  annotation(experiment(StopTime = 40));
end StiffReaction;
