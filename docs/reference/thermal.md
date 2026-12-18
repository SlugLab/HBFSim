# Thermal interface in the daemon

HBFSim has an interface through which a thermal model sees the media work of a run and can slow later requests, and a default implementation of that interface. Both are built by default (`HBFSIM_ENABLE_THERMAL=ON`) and are active only on the MQSim reference path of `hbfsimd`, and only when the environment variable `HBFSIM_THERMAL_CONFIG` names a configuration file. Without that variable the daemon behaves exactly as before.

## The interface

- `hbfsim::eq3_thermal::ActivityObserver` (`include/hbfsim/eq3_thermal/observer.hpp`) receives `ObservedEvent` records (arrival, issue, start, end, complete) in simulated nanoseconds. Each started operation carries a power per thermal component; the observer integrates power over the time the operation is active into energy per component and, in `shadow` mode, advances a lumped RC network (`ThermalModel`, `include/hbfsim/eq3_thermal/thermal.hpp`) with that energy. `ActivityObserver::advise` turns the hottest temperature of chosen components into a derating level: 0 below the light threshold, 1 light, 2 severe, 3 shutdown.
- `hbfsim::eq3_thermal::MqsimObserverAdapter` (`include/hbfsim/eq3_thermal/mqsim_observer.hpp`) turns the MQSim engine's request observations into those events: arrival, admission (reported as issue and start), media end, and the reported completion.
- `hbfsim::eq3_thermal::IDeratingPolicy` (`include/hbfsim/eq3_thermal/derating.hpp`) maps a derating level to the arrival time handed to MQSim. A policy acts before submission only; it never changes how MQSim serves a request that has arrived.
- `hbfsim::host_service::ThermalHook` (`src/host_service/thermal_hook.hpp`) connects these to the daemon: before each MQSim submission it brings the observer to the engine's clock, asks for the derating level, applies the policy, and registers the request's operation and power; after each MQSim completion it brings the observer to the engine's clock again.

## The default implementation

`configs/eq3_thermal/daemon_default.json` is the default configuration. Every number in it is an uncalibrated assumption chosen to exercise the interface:

- RC network: an HBF stack node (0.5 J/K) connected (1.0 W/K) to a heat-sink node (20 J/K) that loses heat to a 318.15 K boundary (2.0 W/K); both start at 318.15 K. `initial_temperature_k`, when present, overrides the initial temperature of every node.
- Power while an MQSim request is in service (admission to media end): 0.06 W for a page read, 0.25 W for a page program.
- Derating thresholds on the HBF stack node: light 358.15 K, severe 368.15 K, shutdown 378.15 K.
- Policy `MinimumGapDerating`: at level L > 0, consecutive admitted arrivals are at least 20 us, 100 us or 1 ms apart (L = 1, 2, 3); at level 0 the arrival is not changed.

At shutdown the daemon writes `thermal-report.json` to its report directory: started operations and their energy per operation type, the observer's energy per component, initial, final and maximum temperatures, how many requests were admitted at each derating level, and the arrival delay the policy added.

## Scope

- Events come from MQSim requests only: page reads and page programs. Link transfers and refresh emit no events.
- Energy is configured power times MQSim request occupancy, not a NAND command-level measurement.
- The GPU-local FAST path (used by the architecture-pool study) has no host MQSim and is not covered.
- The UCIe backend is not covered; the daemon refuses `HBFSIM_THERMAL_CONFIG` with it, and a daemon built without the thermal hook refuses the variable instead of ignoring it.
- The derating level is evaluated at the MQSim clock when a request is submitted, which can be earlier than the request's arrival.
- The observer keeps every event of the run in memory, so memory grows linearly with the number of requests.

## Tests

`ctest -R 'thermal_daemon|eq3'` runs the daemon test (`tests/integration/thermal_daemon_test.cpp`: one start event with non-zero energy per page read and program; a cold run is bit-identical to a run without the variable; a run that starts above the light threshold has lower modeled read throughput; an unreadable configuration stops the daemon), the policy test (`tests/eq3_thermal/derating_tests.cpp`), and the four EQ3 library tests.
