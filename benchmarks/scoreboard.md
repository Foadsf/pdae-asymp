# Scoreboard of the Modelica engine

Written by `benchmarks/scoreboard.py`; do not edit. It covers models that depend on time only. The language for fields (partial differential equations) is an extension of its own and is not counted here.

## Modelica Language Specification 3.7

Of 112 sections that ask something of a tool, **93 are supported**, 18 partly and 1 not; 189 small models test them. What is not supported is refused with a message, except where the note says that it is ignored.

| Section | Subject | State | Cases | Note |
|---|---|---|--:|---|
| 1 | Introduction | nothing to do |  |  |
| 2.1 | Character set | supported |  | UTF-8 in comments and strings |
| 2.2 | Comments | supported | 2 |  |
| 2.3 | Identifiers, names, and keywords | supported | 1 |  |
| 2.4 | Literals | supported | 2 |  |
| 2.5 | Operator symbols | supported |  | tested with 3.4 |
| 3.1 | Expressions | supported |  | tested with 3.2 |
| 3.2 | Operator precedence and associativity | supported | 1 |  |
| 3.3 | Evaluation order | supported | 1 |  |
| 3.4 | Arithmetic operators | supported | 1 |  |
| 3.5 | Equality, relational, and logical operators | supported | 1 |  |
| 3.6 | Miscellaneous operators and variables | supported | 3 |  |
| 3.7.1 | Numeric functions and conversion operators | supported | 1 |  |
| 3.7.2 | Event-triggering mathematical functions | supported | 2 |  |
| 3.7.3 | Elementary mathematical functions | supported | 1 |  |
| 3.7.4 | Derivative and special purpose operators | supported | 7 |  |
| 3.7.5 | Event-related operators | supported | 3 |  |
| 3.8 | Variability of expressions | partly | 1 | discrete expressions in functions without events are not checked |
| 4.1 | Access control: public and protected elements | supported | 1 |  |
| 4.2 | Double declaration not allowed | supported | 1 |  |
| 4.3 | Declaration order | supported | 1 |  |
| 4.4 | Component declarations | supported | 5 |  |
| 4.5 | Component variability | supported | 1 |  |
| 4.6 | Class declarations | supported | 4 |  |
| 4.7 | Specialized classes | supported | 2 | `operator` and `operator record`: chapter 14 |
| 4.8 | Balanced models | partly | 2 | the whole model and every connector are counted, single components are not |
| 4.9 | Predefined types and classes | supported | 4 | a violation of `min` or `max` is a warning, judged by one value in each step |
| 5.1 | Flattening context | supported |  | tested with 5.3.2 |
| 5.2 | Enclosing classes | supported |  | tested with 5.3.1 |
| 5.3 | Static name lookup | supported | 4 |  |
| 5.4 | Inner declarations: instance hierarchy name lookup | partly | 4 | an `outer` element inside a package of a component is not found |
| 5.5 | Simultaneous inner/outer declarations | supported | 1 |  |
| 5.6 | Flattening process | supported |  | tested with 7.2.3 |
| 6.1 | Interface terminology | nothing to do |  |  |
| 6.2 | The concepts of type, interface and subtype | nothing to do |  |  |
| 6.3 | Interface or type | supported |  | tested with 6.4 |
| 6.4 | Interface compatibility or subtyping | supported | 2 |  |
| 6.5 | Plug-compatibility or restricted subtyping | supported |  | tested with 7.3 |
| 6.6 | Function-compatibility | supported | 1 |  |
| 6.7 | Type compatible expressions | supported | 1 |  |
| 7.1 | Inheritance: extends clause | supported | 2 |  |
| 7.2 | Modifications | supported | 5 |  |
| 7.3 | Redeclaration | partly | 4 | the number of dimensions of a constraining type is not compared |
| 7.4 | Selective model extension | supported | 1 |  |
| 8.1 | Equation categories | nothing to do |  |  |
| 8.2 | Flattening and lookup in equations | supported | 1 |  |
| 8.3.1 | Simple equality equations | supported | 1 |  |
| 8.3.2 | For-equations | supported | 1 |  |
| 8.3.3 | Connect-equations | supported | 1 |  |
| 8.3.4 | If-equations | supported | 2 |  |
| 8.3.5 | When-equations | supported | 1 |  |
| 8.3.6 | reinit | supported | 1 |  |
| 8.3.7 | assert | supported | 5 |  |
| 8.3.8 | terminate | supported | 1 |  |
| 8.4 | Synchronous data-flow principle and single assignment | supported | 1 |  |
| 8.5 | Events and synchronization | supported | 2 |  |
| 8.6 | Initialization | supported | 5 |  |
| 9.1 | Connect-equations and connectors | partly | 3 | arrays of unknown size in expandable connectors are refused |
| 9.2 | Generation of connection equations | supported | 1 |  |
| 9.3 | Restrictions of connections and connectors | supported | 1 |  |
| 9.4 | Overconstrained connections | supported | 1 |  |
| 10.1 | Array declarations | supported | 1 |  |
| 10.2 | Flexible array sizes | supported | 1 |  |
| 10.3 | Built-in array operators and functions | supported | 5 |  |
| 10.4 | Vector, matrix and array constructors | supported | 1 |  |
| 10.5 | Indexing | supported | 3 |  |
| 10.6 | Scalar, vector, matrix, and array operator functions | supported | 4 |  |
| 10.7 | Empty arrays | supported | 1 |  |
| 11.1 | Algorithm sections | supported | 2 |  |
| 11.2 | Statements | partly | 6 | a loop whose end depends on variables is refused if its algorithm contains `when` |
| 12.1 | Function declaration | supported | 1 |  |
| 12.2 | Function as a specialized class | supported | 1 |  |
| 12.3 | Pure Modelica functions | partly | 3 | impure calls in continuous equations are refused, those hidden in functions without a mark are not found |
| 12.4 | Function call | supported | 7 |  |
| 12.5 | Built-in functions | supported |  | tested with 3.7.3 |
| 12.6 | Record constructor functions | supported | 1 |  |
| 12.7 | Derivatives and inverses of functions | partly | 2 | derivatives always come from the algorithm; the annotations `derivative` and `inverse` are ignored |
| 12.8 | Function inlining and event generation | partly | 1 | functions are written out where possible, large ones with branches and those with loops over changing values are followed along their course; `GenerateEvents` is ignored |
| 12.9 | External function interface | partly | 2 | the external functions of the standard library are written again in Python, files are written and deleted below the current directory only, and no programs are started; other C code runs only with `--foreign-code`, and where no derivatives are needed; each of its functions becomes a library of its own, so static variables, and in Windows open files, are not shared between them; no Fortran, no records as arguments |
| 13.1 | Package as a specialized class | supported | 1 |  |
| 13.2 | Importing definitions from a package | supported | 1 |  |
| 13.3 | The library path MODELICAPATH | supported |  | tested with tests/test_modelica_engine.py::test_libraries_in_directories |
| 13.4 | File system mapping | supported | 1 | tested with tests/test_modelica_engine.py::test_libraries_in_directories |
| 13.5 | Stored definitions containing multiple classes | supported | 1 |  |
| 13.6 | External resources | partly |  | `loadResource` finds files, downloads and foreign libraries are not used; examples of the library |
| 13.7 | Multilingual descriptions | ignored, as allowed |  |  |
| 14.1 | Overview of overloaded operators | nothing to do |  |  |
| 14.2 | Matching function | supported |  | tested with 14.5 |
| 14.3 | Overloaded constructors | supported |  | tested with 14.5 |
| 14.4 | Overloaded string conversions | supported | 1 |  |
| 14.5 | Overloaded binary operations | supported | 1 |  |
| 14.6 | Overloaded unary operations | supported | 1 |  |
| 14.7 | Example: complex numbers | supported |  | tested with 14.5 |
| 15.1 | Definition of stream connectors | supported |  | tested with 15.2 |
| 15.2 | inStream and connection equations | supported | 1 |  |
| 15.3 | actualStream | supported | 1 |  |
| 16.1 | Rationale for clocked semantics | nothing to do |  |  |
| 16.2 | Definitions: clocks and clocked variables | supported | 1 |  |
| 16.3 | Clock constructors | supported | 6 |  |
| 16.4 | Clocked state variables | supported |  | tested with 16.3 |
| 16.5 | Partitioning operators | supported | 3 |  |
| 16.6 | Clocked when-clause | supported | 2 |  |
| 16.7 | Clock partitioning | supported | 1 |  |
| 16.8 | Discretized sub-partition | partly | 2 | explicit and implicit Euler and the trapezoidal rule are the only solver methods |
| 16.9 | Initialization of clocked partitions | supported |  | tested with 16.3 |
| 16.10 | Other operators | supported | 1 |  |
| 17.1 | Transitions | supported | 6 |  |
| 17.2 | State machine graphics | ignored, as allowed |  |  |
| 17.3 | State machine semantics | supported | 4 |  |
| 18.1-18.4 | Notation, restrictions and expressions of annotations | partly |  | annotations are read when they are needed, others are not checked |
| 18.5 | Documentation | ignored, as allowed |  |  |
| 18.6 | Symbolic processing | partly | 1 | `Evaluate` and `Inline` change nothing here, others are ignored |
| 18.7 | Simulations | partly | 1 | `experiment` gives the times; its tolerance and interval are not used, `TestCase` neither |
| 18.8 | Usage restrictions | partly |  | ignored without a message |
| 18.9 | Graphical objects | ignored, as allowed |  |  |
| 18.10 | Graphical user interface | ignored, as allowed |  |  |
| 18.11 | Versions | partly |  | directories with a version in the name are found; `uses` asking for another version is a warning, and nothing is converted |
| 18.12 | Access control to protect intellectual property | missing |  | encrypted libraries cannot be read |
| 18.13-18.15 | Licence texts, functions, choices | ignored, as allowed |  |  |
| 19 | Unit expressions | supported | 9 | numbers with units are converted or refused as 19.2 says; `--check` lists contradictions between units |
| 20 | The Modelica Standard Library | partly |  | see the counts below |
| A | Modelica concrete syntax | supported |  | all of 3.7; every file of the standard library is read |
| B | Modelica DAE representation | supported |  | tested with 8.4 |
| C | Derivation of stream equations | supported |  | tested with 15.2 |

## Modelica compliance tests

The suite of the Modelica Association (github.com/modelica/Modelica-Compliance, not part of this repository): models that must run without a failed assertion, and models that must be refused.

| Chapter | pdae-asymp: must run | pdae-asymp: must be refused | OpenModelica: must run | OpenModelica: must be refused |
|---|--:|--:|--:|--:|
| 2 | 1 / 2 |  | 1 / 2 |  |
| 3 | 88 / 89 | 32 / 33 | 87 / 89 | 29 / 33 |
| 4 | 78 / 79 | 136 / 140 | 76 / 79 | 108 / 140 |
| 5 | 35 / 36 | 33 / 36 | 36 / 36 | 25 / 36 |
| 7 | 52 / 52 | 69 / 72 | 50 / 52 | 20 / 72 |
| 8 | 54 / 54 | 31 / 31 | 52 / 54 | 31 / 31 |
| 9 | 31 / 32 | 44 / 46 | 31 / 32 | 31 / 46 |
| 10 | 155 / 155 | 19 / 20 | 154 / 155 | 20 / 20 |
| 11 | 51 / 51 | 25 / 25 | 47 / 51 | 25 / 25 |
| 12 | 41 / 51 | 19 / 19 | 47 / 51 | 18 / 19 |
| 13 | 7 / 7 | 10 / 10 | 7 / 7 | 7 / 10 |
| 14 | 11 / 11 | 5 / 5 | 10 / 11 | 5 / 5 |
| 15 | 4 / 4 | 5 / 5 | 4 / 4 | 4 / 5 |
| 17 | 1 / 1 | 2 / 2 | 1 / 1 | 2 / 2 |
| **all** | 591 / 605 | 418 / 432 | 587 / 605 | 313 / 432 |

A test may belong to several chapters, whose numbers are those of the version of the specification that the test names.

## Modelica Standard Library 4.1.0

All classes with a stop time in their `experiment` annotation.

| Part | Models | Run to their end |
|---|--:|--:|
| Blocks | 31 | 31 |
| Clocked | 77 | 77 |
| ComplexBlocks | 2 | 2 |
| Electrical.Analog | 55 | 55 |
| Electrical.Batteries | 8 | 8 |
| Electrical.Digital | 23 | 23 |
| Electrical.Machines | 43 | 43 |
| Electrical.Polyphase | 5 | 5 |
| Electrical.PowerConverters | 47 | 47 |
| Electrical.QuasiStatic | 11 | 11 |
| Electrical.Spice3 | 14 | 13 |
| Fluid | 23 | 19 |
| Magnetic | 69 | 69 |
| Math | 4 | 4 |
| Mechanics.MultiBody | 42 | 42 |
| Mechanics.Rotational | 17 | 17 |
| Mechanics.Translational | 16 | 16 |
| Media | 21 | 21 |
| StateGraph | 7 | 7 |
| Thermal.FluidHeatFlow | 12 | 12 |
| Thermal.HeatTransfer | 4 | 4 |
| Utilities | 3 | 3 |
| **all** | 534 | 529 |

The others end with: TimeoutError (2), NoSolution (1), NoStart (1), TimeLimit (1).

### Comparison with the results of the Modelica Association

The association keeps one result for every example and names the signals that count (computed with Dymola, mostly at a tolerance of 1e-6; github.com/modelica/MAP-LIB_ReferenceResults, version 4.1.0). Of 529 models, 529 were compared. The distance of the worst signal is relative to its range, and a jump may come 0.2 % of the simulated time earlier or later. Both tools are measured in the same way, at the moments of OpenModelica's results (tolerance 1e-10), for the models that both of them run. Below about 1e-5 the reference's own error decides.

| Distance of the worst signal | Models | ≤ 1e-06 | ≤ 1e-05 | ≤ 1e-04 | ≤ 1e-03 | ≤ 1e-02 |
|---|--:|--:|--:|--:|--:|--:|
| this package | 516 | 313 | 392 | 452 | 497 | 505 |
| OpenModelica | 516 | 307 | 382 | 435 | 473 | 479 |
| this package, at all moments of the reference | 529 | 302 | 390 | 452 | 485 | 498 |

This package above 1e-2: Magnetic.FluxTubes.Examples.MovingCoilActuator.ForceCurrentBehaviour (4e+00), Blocks.Examples.DemoSignalCharacteristic (1e+00), Clocked.Examples.Elementary.ClockSignals.LogicalSample (1e+00), Mechanics.Rotational.Examples.LossyGearDemo2 (1e+00), Electrical.Analog.Examples.OpAmps.SignalGenerator (5e-01), Fluid.Examples.AST_BatchPlant.Test.TwoTanks (4e-01), Magnetic.QuasiStatic.FundamentalWave.Examples.BasicMachines.InductionMachines.IMC_Transformer (7e-02), Fluid.Examples.AST_BatchPlant.Test.TankWithEmptyingPipe1 (7e-02), Magnetic.QuasiStatic.FundamentalWave.Examples.BasicMachines.InductionMachines.IMC_Initialize (6e-02), Magnetic.QuasiStatic.FundamentalWave.Examples.BasicMachines.InductionMachines.IMC_YD (4e-02), Blocks.Examples.Noise.ActuatorWithNoise (1e-02).

OpenModelica above 1e-2: Mechanics.MultiBody.Examples.Systems.RobotR3.OneAxis (1e+09), Mechanics.Rotational.Examples.HeatLosses (1e+09), Electrical.Machines.Examples.InductionMachines.IMC_DCBraking (3e+08), Magnetic.QuasiStatic.FundamentalWave.Examples.BasicMachines.InductionMachines.IMC_YD (2e+01), Magnetic.FluxTubes.Examples.MovingCoilActuator.ForceCurrentBehaviour (4e+00), Electrical.Digital.Examples.Counter (2e+00), Electrical.Batteries.Examples.CCCV_StackRC (1e+00), Blocks.Examples.DemoSignalCharacteristic (1e+00), Electrical.PowerConverters.Examples.DCAC.SinglePhaseTwoLevel.SinglePhaseTwoLevel_R (1e+00), Clocked.Examples.Elementary.ClockSignals.LogicalSample (1e+00), Clocked.Examples.Elementary.ClockSignals.RotationalSample (1e+00), Electrical.Analog.Examples.OpAmps.Multivibrator (1e+00), Electrical.Analog.Examples.OpAmps.SignalGenerator (1e+00), Electrical.Digital.Examples.FlipFlop (1e+00), Fluid.Examples.PumpingSystem (1e+00), Mechanics.Rotational.Examples.Friction (1e+00), Mechanics.Rotational.Examples.LossyGearDemo2 (1e+00), Mechanics.Translational.Examples.Friction (1e+00), Mechanics.Translational.Examples.HeatLosses (1e+00), Electrical.PowerConverters.Examples.DCAC.PolyphaseTwoLevel.PolyphaseTwoLevel_RL (1e+00), Electrical.PowerConverters.Examples.DCAC.SinglePhaseTwoLevel.SinglePhaseTwoLevel_RL (1e+00), Electrical.PowerConverters.Examples.DCAC.PolyphaseTwoLevel.PolyphaseTwoLevel_R (1e+00), Magnetic.QuasiStatic.FundamentalWave.Examples.BasicMachines.SynchronousMachines.SMEE_Generator (9e-01), Magnetic.QuasiStatic.FundamentalWave.Examples.BasicMachines.InductionMachines.IMC_Conveyor (5e-01), Fluid.Examples.TraceSubstances.RoomCO2WithControls (5e-01), Electrical.Analog.Examples.Lines.CompareLosslessLines (5e-01), Magnetic.FundamentalWave.Examples.BasicMachines.SynchronousMachines.SMPM_Braking (5e-01), Fluid.Examples.AST_BatchPlant.Test.TwoTanks (4e-01), Mechanics.MultiBody.Examples.Elementary.PointGravityWithPointMasses2 (2e-01), Fluid.Examples.Tanks.EmptyTanks (2e-01), Magnetic.QuasiStatic.FundamentalWave.Examples.BasicMachines.InductionMachines.IMC_Transformer (7e-02), Fluid.Examples.AST_BatchPlant.Test.TankWithEmptyingPipe1 (7e-02), Magnetic.QuasiStatic.FundamentalWave.Examples.BasicMachines.InductionMachines.IMC_Initialize (6e-02), Electrical.Batteries.Examples.ShowImpedance (4e-02), Electrical.Analog.Examples.Lines.SmoothStep (2e-02), Blocks.Examples.Noise.ActuatorWithNoise (1e-02).

What is known about the larger distances:

- Many belong to single moments at which several switches change, for example in the converters with thyristors or with pulse width modulation. Which of the values at such a moment is written differs from tool to tool. The line "at all moments of the reference" contains more of them, because the reference has about ten times as many moments.
- In `Blocks.Examples.DemoSignalCharacteristic` and `Clocked.Examples.Elementary.ClockSignals.LogicalSample` both tools differ from the reference in the same way. In the second one rounding decides which of two simultaneous conditions comes first.
- The temperature of an empty tank (`Fluid.Examples.AST_BatchPlant.Test`) is hardly determined by the equations; both tools agree with each other there and not with the reference.
- In `Electrical.Batteries.Examples.CCCV_StackRC` the open-circuit voltage of OpenModelica stays constant, and in `Electrical.Digital.Examples.Counter` its counter stays undefined.
- The other cases in which OpenModelica is far from the reference were not examined one by one, so they may come from the comparison and not from the tool.

## Times and errors

### The library

Processor time of all threads and processes for every eighth model of the library in the order of the names (67; not run: 1 by this package, 1 by OpenModelica, both left out), each measured once on a machine in use, in a new process that has read nothing before. Tolerances: here 1e-10 for the states (1e-9 for implicit steps) and 1e-8 for all other variables, there that of the model, mostly 1e-6. Translating includes reading the library, for OpenModelica also the C compiler. Its simulation times contain the start of the program (about 0.05 s), and no results are written.

| | Median | 90 % below | Largest | Sum |
|---|--:|--:|--:|--:|
| everything from the start of Python, this package | 1.97 s | 5.05 s | 31 s | 202 s |
| everything from the start of the compiler, OpenModelica | 47.1 s | 57.8 s | 179 s | 3370 s |
| solve only, this package | 0.0104 s | 0.923 s | 14.3 s | 39.77 s |
| solve only, OpenModelica | 0.141 s | 0.5 s | 25.4 s | 51.34 s |

OpenModelica solves 12 of these 66 models faster once they are translated: Electrical.Machines.Examples.SynchronousMachines.SMEE_LoadDump (14 s here, 0.83 s there), Electrical.Machines.Examples.SynchronousMachines.SMR_DOL (3.8 s here, 0.19 s there), Fluid.Examples.Tanks.ThreeTanks (2.4 s here, 0.23 s there), Media.Examples.ReferenceAir.Inverse_sh_TX (2.1 s here, 0.95 s there), Magnetic.QuasiStatic.FundamentalWave.Examples.BasicMachines.SynchronousMachines.SMPM_CurrentSource (1 s here, 0.28 s there), Math.FastFourierTransform.Examples.RealFFT1 (0.73 s here, 0.094 s there), Mechanics.MultiBody.Examples.Rotational3DEffects.BevelGear1D (0.92 s here, 0.5 s there), Electrical.Machines.Examples.InductionMachines.IMC_Steinmetz (0.44 s here, 0.27 s there), Electrical.Spice3.Examples.Spice3BenchmarkDifferentialPair (0.27 s here, 0.16 s there), Electrical.PowerConverters.Examples.ACDC.Rectifier1Pulse.Thyristor1Pulse_R_Characteristic (0.73 s here, 0.69 s there), Magnetic.FluxTubes.Examples.Hysteresis.InductorWithHysteresis (0.14 s here, 0.11 s there), Magnetic.FundamentalWave.Examples.BasicMachines.InductionMachines.IMC_Steinmetz (0.23 s here, 0.2 s there).

### Single models, with their errors

| Model | Translate | Tolerance | Run | Error | Translate (OM) | Tolerance (OM) | Run (OM) | Error (OM) |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| ladder 1000 | 4.6 s | 1e-06 | 0.21 s | 2e-11 | 49 s | 1e-06 | 1.2 s | 9e-06 |
|  | 4.6 s | 1e-10 | 0.21 s | 9e-13 | 49 s | 1e-10 | 1.6 s | 5e-09 |
| Cauer low pass | 0.36 s | 1e-06 | 0.0024 s | 7e-11 | 85 s | 1e-06 | 0.072 s | 7e-06 |
|  | 0.36 s | 1e-10 | 0.0024 s | 3e-12 | 85 s | 1e-10 | 0.089 s | 1e-08 |
| rectifier | 0.53 s | 1e-06 | 0.062 s | 1e-07 | 26 s | 1e-06 | 0.41 s | 9e-06 |
|  | 0.53 s | 1e-10 | 0.087 s | 2e-10 | 26 s | 1e-10 | 0.52 s | 6e-09 |
| PID controller | 0.54 s | 1e-06 | 0.0039 s | 4e-12 | 28 s | 1e-06 | 0.062 s | 6e-06 |
|  | 0.54 s | 1e-10 | 0.0035 s | 6e-14 | 28 s | 1e-10 | 0.065 s | 1e-09 |
| double pendulum | 0.65 s | 1e-06 | 0.007 s | 3e-09 | 33 s | 1e-06 | 0.19 s | 4e-05 |
|  | 0.64 s | 1e-10 | 0.0088 s | 2e-10 | 33 s | 1e-10 | 0.19 s | 3e-08 |

Processor time of one thread, the best of several runs, on Intel64 Family 6 Model 141 Stepping 1, GenuineIntel (Windows, Python 3.13.11, OpenModelica v1.26.3 (64-bit)). The error is the largest deviation from a reference at about 100 moments, relative to the range of the variable. For OpenModelica, translating includes the C compiler, and its own times contain the start of its program (about 0.05 s).
