model Thermostat "A room is kept between 19 and 21 degrees; times in hours"
  parameter Real power = 2 "heater, kW";
  parameter Real loss = 0.06 "through walls and windows, kW/K";
  parameter Real capacity = 0.5 "of the room, kWh/K";
  parameter Real outside = 5;
  Real T(start = 15, fixed = true) "temperature";
  Boolean heating(start = true);
equation
  capacity*der(T) = (if heating then power else 0) - loss*(T - outside);
  when T > 21 then
    heating = false;
  elsewhen T < 19 then
    heating = true;
  end when;
  annotation(experiment(StopTime = 12));
end Thermostat;
