model TriplePendulum "Three rods, written with nothing but Newton and Pythagoras"
  parameter Integer n = 3;
  parameter Real g = 9.81;
  Real x[n], y[n], vx[n], vy[n];
  Real f[n] "rod force per unit length";
equation
  for i in 1:n loop
    der(x[i]) = vx[i];
    der(y[i]) = vy[i];
  end for;
  // Newton's law for every mass, with the forces of the rods above and below it
  der(vx[1]) = -f[1]*x[1] + f[2]*(x[2] - x[1]);
  der(vy[1]) = -f[1]*y[1] + f[2]*(y[2] - y[1]) - g;
  der(vx[2]) = -f[2]*(x[2] - x[1]) + f[3]*(x[3] - x[2]);
  der(vy[2]) = -f[2]*(y[2] - y[1]) + f[3]*(y[3] - y[2]) - g;
  der(vx[3]) = -f[3]*(x[3] - x[2]);
  der(vy[3]) = -f[3]*(y[3] - y[2]) - g;
  // the rods have length 1
  x[1]^2 + y[1]^2 = 1;
  (x[2] - x[1])^2 + (y[2] - y[1])^2 = 1;
  (x[3] - x[2])^2 + (y[3] - y[2])^2 = 1;
initial algorithm
  x[1] := 1;  x[2] := 2;  x[3] := 3;
  y[1] := 0;  y[2] := 0;  y[3] := 0;
  vx[1] := 0; vx[2] := 0; vx[3] := 0;
  vy[1] := 0; vy[2] := 0; vy[3] := 0;
  annotation(experiment(StopTime=8));
end TriplePendulum;
