model Crane "Which forces move the load along this path without swinging?"
  parameter Real mt = 10 "mass of the trolley";
  parameter Real m = 100 "mass of the load";
  parameter Real J = 0.1 "inertia of the winch";
  parameter Real R = 0.1 "radius of the winch";
  parameter Real g = 9.81;
  parameter Real T = 6 "duration of the move";
  Real p "progress along the path, from 0 to 1";
  Real x, y "position of the load, y downwards";
  Real s "position of the trolley";
  Real l "length of the rope";
  Real S "force in the rope";
  Real F "force on the trolley";
  Real M "torque of the winch";
equation
  p = (time/T)^5*(126 - 420*(time/T) + 540*(time/T)^2 - 315*(time/T)^3 + 70*(time/T)^4);
  x = 5*p;
  y = 4 - 8*p*(1 - p);
  m*der(der(x)) = -S*(x - s)/l;
  m*der(der(y)) = m*g - S*y/l;
  (x - s)^2 + y^2 = l^2;
  mt*der(der(s)) = F + S*(x - s)/l;
  J/R*der(der(l)) = M - S*R;
annotation(experiment(StopTime = 6));
end Crane;
