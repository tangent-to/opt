# tangent/opt

Numerical optimization for JavaScript (ESM): minimization in one or many
variables, scalar root-finding and nonlinear least squares. Zero
dependencies; runs in browsers, Node.js and Deno.

- **Multivariate**: L-BFGS with strong Wolfe line search (the default for
  smooth problems), Nelder-Mead (derivative-free), gradient descent (optional
  backtracking line search) and Adam
- **Scalar**: Brent and golden-section minimization with auto-bracketing;
  Brent and bisection root-finding
- **Least squares**: Levenberg-Marquardt, and `curveFit` with covariance and
  standard errors; robust losses `huber`, `soft_l1`, `cauchy`
- **Box bounds** for `minimize`, `leastSquares` and `curveFit`
  (`bounds: [[0, 10], [null, 5]]`), by MINUIT-style parameter transforms

## Install

```bash
npm install @tangent.to/opt     # npm
deno add jsr:@tangent/opt       # Deno / JSR
```

Types ship with the package. In a notebook, `await help('minimize')` returns
an export's documentation; `llms-full.txt` in the package holds all of it.

## Usage

```javascript
import { minimize } from '@tangent.to/opt';

// Derivative-free (default method: Nelder-Mead)
const result = minimize({
  f: ([a, b]) => (1 - a) ** 2 + 100 * (b - a * a) ** 2,
  x0: [-1.2, 1],
});
// { x: ≈ [1, 1], fx: 5.4e-11, iterations: 89, fevals: 168, converged: true, method: 'neldermead', ... }

// L-BFGS: use this for smooth objectives
const fit = minimize({
  f: (x) => x[0] ** 2 + x[1] ** 2,
  grad: (x) => [2 * x[0], 2 * x[1]], // optional; finite differences otherwise
  x0: [3, -2],
  method: 'lbfgs',
});
// fit.x: [0, 0]
```

Methods for `minimize`: `'neldermead'`, `'lbfgs'`, `'gd'`, `'adam'` (aliases
in `methods()`). Other keys of the spec (`maxIter`, `tol`, `learningRate`,
`history`, ...) are passed to the method.

Scalar optimization, root-finding and curve fitting:

```javascript
import { curveFit, minimizeScalar, rootScalar } from '@tangent.to/opt';

minimizeScalar(Math.cos, { bracket: [2, 4] }).x;  // 3.14159265441603
rootScalar(Math.cos, { bracket: [1, 2] }).x;      // 1.5707963267948966

const { params, stdErr } = curveFit({
  model: (t, [a, b, c]) => a * Math.exp(-b * t) + c,
  x: [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4],
  y: [3.02, 1.80, 1.17, 0.85, 0.66, 0.59, 0.55, 0.52, 0.51],
  p0: [1, 1, 0],
  bounds: [[0, null], [0, null], [null, null]], // optional
});
// params ≈ [2.524, 1.322, 0.496], stdErr ≈ [0.0078, 0.0100, 0.0043]
```

`curveFit` and `leastSquares` take `loss: 'huber' | 'soft_l1' | 'cauchy'`
with a residual scale `fScale`. With a robust loss, `cov` and `stdErr` are
`NaN`: the Gaussian covariance formula does not apply.

### Objectives

An objective returns a number, `{ loss, gradient }` or `{ value, gradient }`.
The last is what `@tangent.to/grad`'s `valueAndGrad` and `compile` return,
so either can be passed to `lbfgs` or `adam` as it is. Without a returned
gradient or a `grad` option, gradient methods use central finite
differences.

### One step at a time

For a training loop that samples its own mini-batches, each update rule is
also a step function. It moves `x` in place (an array or `Float64Array`),
keeps its moments in a state created on the first call, and reads its options
on every call, so a learning-rate schedule is a number changed between steps.

```javascript
import { adamStep } from '@tangent.to/opt';

const params = [3, -2];
const opts = { learningRate: 0.1 };
let state = null;
for (let i = 0; i < 500; i++) {
  const gradient = [2 * params[0], 2 * params[1]]; // from a mini-batch, in practice
  state = adamStep(params, gradient, state, opts);
}
// params ≈ [0, 0]
```

`gradientStep`, `momentumStep`, `rmspropStep` and `adamStep` share this
signature. Keep one state per parameter tensor.

### Result shape

Minimizers return `{ x, fx, iterations, converged, ... }`. `fevals` is
reported by Nelder-Mead, L-BFGS, the scalar methods and `leastSquares`;
`history` by L-BFGS and the gradient methods always, by Nelder-Mead and
`leastSquares` with `history: true`. `curveFit` returns
`{ params, cov, stdErr, fx, iterations, converged }`.

## API

| export | purpose |
| --- | --- |
| `minimize(spec)`, `methods()` | multivariate minimization by method name |
| `nelderMead`, `lbfgs`, `gradientDescent`, `adam`, `momentumDescent`, `rmsprop` | the methods, as `(f, x0, options)` |
| `gradientStep`, `momentumStep`, `rmspropStep`, `adamStep` | single update steps |
| `minimizeScalar(f, options)`, `rootScalar(f, options)` | scalar minimization and root-finding |
| `leastSquares(spec)`, `curveFit(spec)` | nonlinear least squares |
| `numericalGradient`, `numericalJacobian`, `numericalHessian` | central finite differences |
| `strongWolfeLineSearch`, `backtrackingLineSearch`, `makeBoundsTransform`, `solve` | building blocks |
| `GradientDescent`, `MomentumOptimizer`, `RMSProp`, `AdamOptimizer`, `createOptimizer` | class interface used by `tangent/ds`: `minimize(lossFn, x0)` returns `{ x, history }` |

## Validation

`npm run test:scipy` (needs [uv](https://docs.astral.sh/uv/) and Node)
checks each method against `scipy.optimize`: Nelder-Mead, L-BFGS against
`L-BFGS-B` (also with bounds), `minimizeScalar` against `minimize_scalar`,
`rootScalar` against `brentq`, `curveFit` parameters and standard errors
against `curve_fit`, robust losses against `least_squares`, gradient methods
against a BFGS optimum, and `numericalGradient` against `approx_fprime`.

## Scope

General constrained optimization, LP/QP and global optimization are out of
scope.

## License

MIT. The Nelder-Mead implementation is ported from
[fmin](https://github.com/benfred/fmin) (BSD-3-Clause); see
[THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
