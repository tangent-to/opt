/**
 * Declarative minimization front-end.
 *
 * A single entry point in the tangent/ds options-object style:
 *
 *   const result = minimize({
 *     f: (x) => (x[0] - 1) ** 2 + (x[1] + 2) ** 2,
 *     x0: [0, 0],
 *     method: 'neldermead',        // default
 *     maxIter: 500,
 *   });
 *   // result: {x, fx, iterations, converged, method, ...}
 *
 * Gradient-based methods use a gradient returned by the objective or a
 * separate `grad` callback, with central finite differences as the fallback.
 */

import { nelderMead } from './neldermead.js';
import { lbfgs } from './lbfgs.js';
import { adam, gradientDescent } from './gradient.js';
import { makeBoundsTransform, wrapObjective } from './bounds.js';

/**
 * The curated roster: textbook-intuitive plus modern best practice.
 * - neldermead: derivative-free, geometric intuition
 * - lbfgs: the modern default for smooth objectives
 * - gd: the teaching baseline for gradient descent
 * - adam: the modern default for stochastic/ML-style objectives
 * momentumDescent and rmsprop remain importable (and in the ds compat
 * layer) but are deliberately not part of the declarative roster.
 */
const METHODS = {
  neldermead: nelderMead,
  'nelder-mead': nelderMead,
  lbfgs: lbfgs,
  'l-bfgs': lbfgs,
  gd: gradientDescent,
  sgd: gradientDescent,
  gradient_descent: gradientDescent,
  adam: adam,
};

/**
 * List the method names `minimize` accepts, aliases included.
 * @returns {Array<string>} `['neldermead', 'nelder-mead', 'lbfgs', 'l-bfgs', 'gd', 'sgd', 'gradient_descent', 'adam']`
 */
export function methods() {
  return Object.keys(METHODS);
}

/**
 * Minimize a scalar function of one or more variables.
 *
 * The other keys of `spec` go to the method; each method's defaults are on
 * `nelderMead`, `lbfgs`, `gradientDescent` and `adam`.
 *
 * @param {Object} spec
 * @param {(x: number[]) => number | {loss: number, gradient: number[]|Float64Array} | {value: number, gradient: number[]|Float64Array}} spec.f
 *   - Objective: a number, `{loss, gradient}` or `{value, gradient}` (what
 *   `@tangent.to/grad`'s `valueAndGrad` and `compile` return)
 * @param {number[]} spec.x0 - Initial parameters
 * @param {'neldermead'|'nelder-mead'|'lbfgs'|'l-bfgs'|'gd'|'sgd'|'gradient_descent'|'adam'} [spec.method='neldermead']
 *   - Case-insensitive; `'lbfgs'` for smooth objectives
 * @param {(x: number[]) => number[]} [spec.grad] - Gradient, for the
 *   gradient methods when `f` returns a number; central differences otherwise
 * @param {Array<[number|null, number|null]|null>} [spec.bounds] - `[lo, hi]`
 *   per parameter, `null` or ±Infinity for an open side; works with every method
 * @param {number} [spec.maxIter] - Iteration cap
 * @param {number} [spec.tol] - Gradient-norm tolerance; for Nelder-Mead, the
 *   default of `fTol`
 * @param {number} [spec.fTol] - Function tolerance (Nelder-Mead, L-BFGS)
 * @param {number} [spec.xTol] - Simplex-size tolerance (Nelder-Mead)
 * @param {number} [spec.learningRate] - Step size (gd, adam)
 * @param {boolean} [spec.lineSearch] - Backtracking line search (gd)
 * @param {number} [spec.memory] - Curvature pairs kept (L-BFGS)
 * @param {number} [spec.c1] - Line-search constant (L-BFGS)
 * @param {number} [spec.c2] - Line-search constant (L-BFGS)
 * @param {number} [spec.beta1] - Adam constant
 * @param {number} [spec.beta2] - Adam constant
 * @param {number} [spec.epsilon] - Adam constant
 * @param {number} [spec.rho] - Nelder-Mead reflection coefficient
 * @param {number} [spec.chi] - Nelder-Mead expansion coefficient
 * @param {number} [spec.psi] - Nelder-Mead contraction coefficient
 * @param {number} [spec.sigma] - Nelder-Mead shrink coefficient
 * @param {number} [spec.nonZeroDelta] - Nelder-Mead initial simplex scale
 * @param {number} [spec.zeroDelta] - Nelder-Mead initial simplex offset
 * @param {number} [spec.h] - Finite-difference step for the gradient
 * @param {boolean} [spec.history] - Nelder-Mead: record the simplex per
 *   iteration (the other methods always return a history)
 * @param {boolean} [spec.verbose] - Log progress (gradient methods)
 * @returns {{x: number[], fx: number, iterations: number, nfev: number, converged: boolean, success: boolean, method: string, bounded?: boolean, fevals?: number, history?: any}}
 *   `method` is the name as given, lowercased; `bounded` is set with
 *   `bounds`; `history` is the method's (with bounds, its points and
 *   gradient norms are in internal coordinates); `fevals` (Nelder-Mead,
 *   L-BFGS) is a deprecated alias of `nfev`
 * @example
 * const r = minimize({
 *   f: ([a, b]) => (1 - a) ** 2 + 100 * (b - a * a) ** 2,
 *   x0: [-1.2, 1],
 *   method: 'lbfgs',
 * });
 * r.x;         // ≈ [1, 1]
 * r.converged; // true
 */
export function minimize(spec = {}) {
  const { f, x0, method = 'neldermead', bounds, ...options } = spec;

  if (typeof f !== 'function') {
    throw new Error('minimize: spec.f must be a function');
  }
  if (!Array.isArray(x0) || x0.length === 0 || x0.some((v) => typeof v !== 'number')) {
    throw new Error('minimize: spec.x0 must be a non-empty array of numbers');
  }

  const key = String(method).toLowerCase();
  const minimizer = METHODS[key];
  if (!minimizer) {
    throw new Error(
      `minimize: unknown method '${method}'. Available: ${Object.keys(METHODS).join(', ')}`,
    );
  }

  // Box bounds: run the method in MINUIT-transformed internal space.
  // history/gradNorm are then reported in internal coordinates.
  const T = bounds ? makeBoundsTransform(bounds, x0.length) : null;
  if (T) {
    const wrapped = wrapObjective(f, options.grad, T);
    const result = minimizer(wrapped.f, T.toInternal(x0), { ...options, grad: wrapped.grad });
    result.x = T.toExternal(result.x);
    result.method = key;
    result.bounded = true;
    return result;
  }

  const result = minimizer(f, x0, options);
  result.method = key;
  return result;
}
