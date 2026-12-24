# Parallel and GPU computing: what was measured, and what follows

State of December 2026. The question was where threads, several processes, MPI or a graphics processor make this package faster on real models, without a dependency on one vendor and without loss of accuracy. In short: better algorithms and a compiled kernel gave factors of ten to a hundred, several processes pay for parameter studies, and a GPU does not pay on the hardware at hand. The numbers that decide are below, so that the answer can be checked again when the hardware or the models change.

The machine: 8 cores with 16 threads (Intel, 11th generation), 32 GB, an Intel UHD graphics unit and an NVIDIA RTX A2000. Processor times are of one thread; the machine was in use by other programs.

## Where the time goes

A model that depends on time only is solved with Taylor series: each step computes the orders 0 to 14 of all variables one after the other, since order k needs the orders below. Between two steps the length is chosen and the conditions are searched for events. The implicit method (degree 7) solves equations for all orders of a step together.

| Model of the Modelica Standard Library | Unknowns | Steps | Solving | One step |
|---|--:|--:|--:|--:|
| Electrical.Analog.Examples.CauerLowPassSC | 195 | 38 591 | 11 s | 0.3 ms |
| Mechanics.MultiBody.Examples.Loops.EngineV6 | 1012 | 2 017 | 5.1 s | 2.5 ms |
| Electrical.Analog.Examples.Lines.LightningSegmentedTransmissionLine | 2625 | 14 709 | 28 s | 1.9 ms |

So the largest of these models have 2 to 3 ms of work in a step, divided into at least 15 parts that must follow each other: less than 0.2 ms each, or some 10⁵ operations. Everything that is started and waited for once per part has to cost much less than that.

## What was done first

| Change | Before | After |
|---|--:|--:|
| Recurrences in C instead of SymPy and NumPy (fallback in Python kept): ladder of resistors and capacitors | 10 s for 15 stages | 0.2 s for 1000 stages |
| Results that nothing depends on are computed by formula afterwards: Rectifier12pulseFFT, preparation | 98 s | 10 s |
| Constant blocks are factorised once, all orders of a linear block at once: IMC_DOL | 8.5 s | 0.9 s |
| Stationary parts are recognised: SMPM_FieldWeakening | 8.4 s | 0.09 s |
| SymPy and SciPy are loaded only where they are needed: importing the engine | 3.1 s | 1.0 s |

None of these needs more hardware, and each works on every machine.

## Several processes: yes, for parameter studies

`simulate --vary` and `study(...)` translate a model once for each process and share the cases among `processes`. The cases are independent, so nothing but the start of a process is lost: the import and the translation. Measured with ChuaCircuit (0.05 s for one case) while other programs kept all cores busy:

| Cases | One process | Four processes |
|--:|--:|--:|
| 8 | 1.9 s | 5.7 s |
| 32 | 1.9 s | 5.3 s |
| 128 | 6.5 s | 4.6 s |

So four processes pay as soon as all cases together take more than about five seconds, and `processes` stays 1 unless the user says otherwise.

MPI would do the same across machines; the cases can be divided by hand or by a job queue, since each run only needs its own list of parameters. It is not built in, because no example has asked for it.

## Threads inside one simulation: no

A step of 0.3 to 3 ms in 15 or more parts leaves 20 to 200 µs for each parallel region, and starting and joining an OpenMP region costs some µs on a quiet machine and far more on a busy one. Only the largest models would gain, by less than a factor of two, and wheels would need an OpenMP runtime on three systems. The vector instructions that the compiler uses by itself are kept. For partial differential equations the time is spent in the dense least squares of LAPACK, which uses threads already (`OPENBLAS_NUM_THREADS`).

## A graphics processor: not now

The coefficients need 64-bit numbers: series of order 14 and least-squares problems with condition numbers far above 10⁷ have no correct digit left with 32 bits, and iterative refinement converges only while the condition number is below about 10⁷.

| Device | 64-bit numbers | Speed with them |
|---|---|--:|
| one thread of the processor, matrix product (measured, loaded machine) | yes | 39 GFLOPS |
| one thread, QR factorisation (measured, loaded machine) | yes | 13 to 14 GFLOPS |
| NVIDIA RTX A2000 (peak by its data sheet, 1/64 of the speed with 32 bits) | yes | 125 GFLOPS |
| Intel UHD of the 11th generation (Xe-LP) | no | – |

Eight cores together already come near the peak of this GPU or exceed it, before the transfer over the bus and the start of each program on the device (tens of µs, once for each of the orders) are counted. For studies with thousands of small cases, published work with 32-bit numbers sees a GPU overtake 16 threads at 100 to 1000 cases; with 1/64 of that speed for 64 bits this advantage is gone on such cards. On processors for data centres, whose 64-bit speed is one half of the 32-bit one, the answer would be different, and batched studies would be the place to begin.

No GPU program was run for this comparison: the arithmetic above already rules out a gain on this machine.

### Which interface, if it comes to that

| Way | Vendors | 64 bits | Remarks |
|---|---|---|---|
| OpenCL with PyOpenCL | all large ones, processors through PoCL | optional (`cl_khr_fp64`) | actively maintained, wheels for the three systems; deprecated by Apple |
| Vulkan compute with SPIR-V | all large ones; macOS through MoltenVK | optional (`shaderFloat64`), not on Apple | much code for little arithmetic; the Python layer kompute rests |
| wgpu and WebGPU | all | not in the language WGSL; an extension with Vulkan only | easy to install |
| SYCL (DPC++, AdaptiveCpp) | Intel, NVIDIA, AMD | optional | no wheels for the three systems, a compiler of its own |
| OpenGL compute shaders | not macOS (stops at 4.1, needs 4.3) | optional | made for drawing; not considered further |
| CUDA, Metal | one each | yes / no | excluded, since no solution may depend on one vendor |

The choice would be OpenCL through PyOpenCL: the only one with maintained Python packages, 64-bit numbers where the device has them, and a fallback on processors. The kernel in C is written so that most of it could be reused there.

## When to look again

* a device with at least one quarter of its speed for 64-bit numbers, or
* studies with more than some thousand cases of the same model, or
* models with more than about 10⁵ unknowns in one step.
