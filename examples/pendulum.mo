model Pendulum "Index-3 DAE: Cartesian pendulum with rod force"
  parameter Real g = 9.81;
  parameter Real L = 1.0;
  Real x(start=1), y(start=0);
  Real vx(start=0), vy(start=0);
  Real lam "rod force per unit mass and length";
equation
  der(x) = vx;
  der(y) = vy;
  der(vx) = -lam * x;
  der(vy) = -lam * y - g;
  x^2 + y^2 = L^2;
  annotation(experiment(StopTime=3));
end Pendulum;
