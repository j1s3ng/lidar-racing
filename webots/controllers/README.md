# Webots controller source

These Python files preserve the base local controller sources: the tournament
racer and director, hot-lap and race recorders, a backmarker driver, and a
stationary obstacle. The director records race progress and scoring; the racer
uses the project's perception, policy, guard, and vehicle-control modules.

The tournament racer and director match the SHA-256 identities recorded in the
private original-study evidence inventory:

| Source | SHA-256 |
| --- | --- |
| `tournament_racer/tournament_racer.py` | `5b355c5baf42705de2b410e4b73cc2c1aea6bcebfc85806f2246e4e66443b625` |
| `tournament_director/tournament_director.py` | `ecd3d828116014d2dc9bd974a740503076e6705b889fe4c3e3139698f51f5969` |

The other four files are retained local controller sources; this inventory does
not assert that each was used in every formal study run. Later engineering
chases used different controller versions in the [experiment overlays](../../experiments/README.md).

These files alone do not reproduce a physical race. They require Webots and its
`controller`/`vehicle` Python modules, NumPy, the project source and appropriate
worlds, vehicle assets, configurations, reference data, and model weights. Some
recording paths additionally use Pillow or OpenCV. Machine-specific runtime
configuration is not included. See [setup](../../docs/setup.md) and the
[artifact catalog](../../artifacts/README.md) for current availability and
limitations; compact saved-result reproductions are available separately in
the [CPU reproduction index](../../reproduction/README.md).
