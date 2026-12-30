model HeatDiffusion "Heat conduction in OpenModelica's PDE syntax"
  constant Real pi = Modelica.Constants.pi;
  parameter Real D = 4 "diffusivity";
  parameter DomainLineSegment1D rod(L = 1, N = 50);
  field Real u(domain = rod) "temperature";
initial algorithm
  u := 20*sin(pi/2*rod.x) .+ 300;
equation
  der(u) - D*pder(u, x, x) = 0 indomain rod;
  u = 20*sin(pi/12*time) + 300 indomain rod.left;
  pder(u, x) = 0 indomain rod.right;
end HeatDiffusion;
