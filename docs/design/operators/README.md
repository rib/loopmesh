# loopmesh's own operators

An operator BMesh has is specified in `bmesh-guides` (`bmesh-guides/operators/`), and loopmesh follows
that specification. This directory is only for operators and geometric functions that are loopmesh's
own, where BMesh has no counterpart.

Each document here has the sections [the design README](../README.md) asks of a spec, and also says
why no BMesh operator serves. The exact contract of a function is its rustdoc.

There are no `_STATUS.md` files here. A requirement that no test holds says so where it is stated.

| Function | Spec |
|---|---|
| `constrained_delaunay` | [CONSTRAINED_DELAUNAY.md](CONSTRAINED_DELAUNAY.md) |
