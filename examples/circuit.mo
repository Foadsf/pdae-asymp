// A circuit put together from components, as in the Modelica Standard Library.
connector Pin
  Real v "potential";
  flow Real i "current into the component";
end Pin;

partial model TwoPin
  Pin p, n;
  Real v, i;
equation
  v = p.v - n.v;
  i = p.i;
  p.i + n.i = 0;
end TwoPin;

model Resistor
  extends TwoPin;
  parameter Real R = 1;
equation
  v = R*i;
end Resistor;

model Inductor
  extends TwoPin;
  parameter Real L = 1;
equation
  L*der(i) = v;
end Inductor;

model Capacitor
  extends TwoPin;
  parameter Real C = 1;
equation
  C*der(v) = i;
end Capacitor;

model StepVoltage
  extends TwoPin;
  parameter Real V = 1;
equation
  v = V;
end StepVoltage;

model Ground
  Pin p;
equation
  p.v = 0;
end Ground;

model Circuit "Resistor, inductor and capacitor in series: a damped oscillation"
  Resistor r(R = 0.4);
  Inductor l(L = 1, i(start = 0, fixed = true));
  Capacitor c(C = 0.25, v(start = 0, fixed = true));
  StepVoltage source(V = 1);
  Ground ground;
equation
  connect(source.p, r.p);
  connect(r.n, l.p);
  connect(l.n, c.p);
  connect(c.n, source.n);
  connect(source.n, ground.p);
  annotation(experiment(StopTime = 10));
end Circuit;
