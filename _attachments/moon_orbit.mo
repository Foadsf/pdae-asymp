model MoonOrbit "A periodic path around the Earth and the Moon"
  parameter Real mu = 0.012277471 "mass of the Moon / total mass";
  Real x(start = 0.994, fixed = true);
  Real y(start = 0, fixed = true);
  Real vx(start = 0, fixed = true);
  Real vy(start = -2.00158510637908252240537862224, fixed = true);
  Real earth = sqrt((x + mu)^2 + y^2) "distance to the Earth";
  Real moon = sqrt((x - 1 + mu)^2 + y^2) "distance to the Moon";
equation
  der(x) = vx;
  der(y) = vy;
  der(vx) = x + 2*vy - (1 - mu)*(x + mu)/earth^3 - mu*(x - 1 + mu)/moon^3;
  der(vy) = y - 2*vx - (1 - mu)*y/earth^3 - mu*y/moon^3;
annotation(experiment(StopTime = 17.0652165601579625588917206249));
end MoonOrbit;
