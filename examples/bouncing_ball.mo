model BouncingBall "A ball loses a fifth of its speed at every bounce"
  parameter Real e = 0.8 "speed after a bounce divided by the speed before";
  Real h(start = 1, fixed = true) "height";
  Real v(start = 0, fixed = true) "velocity, upwards";
  discrete Integer bounces(start = 0);
equation
  der(h) = v;
  der(v) = -9.81;
  when h <= 0 then
    reinit(v, -e*pre(v));
    bounces = pre(bounces) + 1;
  end when;
  annotation(experiment(StopTime = 3));
end BouncingBall;
