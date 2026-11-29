# Changelog

Notable changes to `@tangent.to/opt`. This file starts at 0.2.0; for earlier
releases see the [git history](https://github.com/tangent-to/opt/commits/main)
and the [release tags](https://github.com/tangent-to/opt/releases).

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- Bounded minimization applies the chain rule to objectives returning
  `{ value, gradient }`, including compiled Grad objectives.
- An option set to 0 is used, not replaced by its default: `momentum: 0`,
  `beta1: 0`, `decay: 0`, `tol: 0` and the like in the minimizers and the
  optimizer classes.

### Added
- **Update rules as steps.** `gradientStep`, `momentumStep`, `rmspropStep`
  and `adamStep`, each `state = step(x, gradient, state, options)`: moves `x`
  in place (a plain or typed array), creates its state on the first call,
  reads `learningRate` and the rule's constants on every call. For a loop
  that owns its own sampling, a mini-batch training loop being the case. The
  drivers `gradientDescent`, `momentumDescent`, `rmsprop` and `adam` are now
  built from them and follow the same trajectories as before.
- Objectives may return `{ value, gradient }`, the form `@tangent.to/grad`'s
  `valueAndGrad` and `compile` return, alongside `{ loss, gradient }`.
- Type definitions, generated from the JSDoc.
- `help(name)` returns an export's documentation, for notebooks and coding
  assistants; `llms.txt` and `llms-full.txt` ship with the package.
