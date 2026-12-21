model Decay "Plain Modelica: no domain declaration needed"
  parameter Real k(unit="1/s") = 2.0 "decay rate";
  Real x(start=1.0, fixed=true);
equation
  der(x) = -k * x;
  annotation(experiment(StopTime=3));
end Decay;
