What is known about the larger distances:

- Many belong to single moments at which several switches change, for example in the converters with thyristors or with pulse width modulation. Which of the values at such a moment is written differs from tool to tool. The line "at all moments of the reference" contains more of them, because the reference has about ten times as many moments.
- In `Blocks.Examples.DemoSignalCharacteristic` and `Clocked.Examples.Elementary.ClockSignals.LogicalSample` both tools differ from the reference in the same way. In the second one rounding decides which of two simultaneous conditions comes first.
- The temperature of an empty tank (`Fluid.Examples.AST_BatchPlant.Test`) is hardly determined by the equations; both tools agree with each other there and not with the reference.
- In `Electrical.Batteries.Examples.CCCV_StackRC` the open-circuit voltage of OpenModelica stays constant, and in `Electrical.Digital.Examples.Counter` its counter stays undefined.
- The other cases in which OpenModelica is far from the reference were not examined one by one, so they may come from the comparison and not from the tool.
