model Chain "Arrays and for-loops: heat conduction through five cells"
  parameter Real G = 10;
  Real T[5](each start=0, each fixed=true);
equation
  der(T[1]) = G * (1 - T[1]) + G * (T[2] - T[1]);
  for i in 2:4 loop
    der(T[i]) = G * (T[i-1] - 2*T[i] + T[i+1]);
  end for;
  der(T[5]) = G * (T[4] - T[5]);
  annotation(experiment(StopTime=2));
end Chain;
