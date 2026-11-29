/**
 * tangent/ds compatibility layer.
 *
 * Drop-in equivalents of the classes formerly in ds.core.optimize, so that
 * tangent/ds can re-export this module unchanged:
 *
 *   optimizer.minimize(lossFn, x0, options) => {x, history}
 *
 * where lossFn is the combined form (x) => {loss, gradient}. New code should
 * prefer the declarative minimize() or the functional methods directly.
 */

import { adam, gradientDescent, momentumDescent, rmsprop } from './gradient.js';

class Optimizer {
  /**
   * @param {Object} [options]
   * @param {number} [options.learningRate=0.01] - Step size
   * @param {number} [options.maxIter=1000] - Maximum iterations
   * @param {number} [options.tol=1e-6] - Convergence tolerance on the gradient norm
   * @param {boolean} [options.verbose=false] - Log progress every 100 iterations
   */
  constructor(options = {}) {
    this.learningRate = options.learningRate || 0.01;
    this.maxIter = options.maxIter || 1000;
    this.tol = options.tol || 1e-6;
    this.verbose = options.verbose || false;
  }

  /**
   * Minimize a loss function
   * @param {Function} lossFn - Function that returns {loss, gradient}
   * @param {Array<number>} x0 - Initial parameters
   * @param {Object} options - Additional options
   * @returns {Object} {x, history}
   */
  minimize(_lossFn, _x0, _options = {}) {
    throw new Error('minimize() must be implemented by subclass');
  }

  _options(options) {
    return {
      learningRate: this.learningRate,
      maxIter: options.maxIter || this.maxIter,
      tol: options.tol || this.tol,
      verbose: this.verbose,
    };
  }
}

/**
 * Batch gradient descent, with optional backtracking line search, as a `tangent/ds`-style optimizer object: `minimize(lossFn, x0)` returns `{x, history}`.
 *
 * New code can call `gradientDescent` or `minimize` directly.
 */
export class GradientDescent extends Optimizer {
  /**
   * @param {Object} [options]
   * @param {number} [options.learningRate=0.01] - Step size
   * @param {number} [options.maxIter=1000] - Maximum iterations
   * @param {number} [options.tol=1e-6] - Convergence tolerance on the gradient norm
   * @param {boolean} [options.verbose=false] - Log progress every 100 iterations
   * @param {boolean} [options.lineSearch=false] - Backtracking line search in place of the fixed step
   * @param {boolean} [options.stochastic=false] - Stored, unused
   * @param {number} [options.batchSize=32] - Stored, unused
   */
  constructor(options = {}) {
    super(options);
    this.stochastic = options.stochastic || false;
    this.batchSize = options.batchSize || 32;
    this.lineSearch = options.lineSearch || false;
  }

  /**
   * Minimize `lossFn` from `x0`.
   * @param {(x: number[]) => number | {loss: number, gradient: number[]|Float64Array} | {value: number, gradient: number[]|Float64Array}} lossFn
   *   - Objective; usually `{loss, gradient}`, finite differences for a number
   * @param {number[]} x0 - Initial parameters
   * @param {Object} [options] - Overrides for this call
   * @param {number} [options.maxIter] - Maximum iterations
   * @param {number} [options.tol] - Gradient-norm tolerance
   * @returns {{x: number[], history: {loss: number[], gradNorm: number[], learningRate: number[]}}}
   */
  minimize(lossFn, x0, options = {}) {
    const { x, history } = gradientDescent(lossFn, x0, {
      ...this._options(options),
      lineSearch: this.lineSearch,
    });
    return { x, history };
  }
}

/**
 * Gradient descent with momentum as a `tangent/ds`-style optimizer object: `minimize(lossFn, x0)` returns `{x, history}`.
 *
 * New code can call `momentumDescent` or `minimize` directly.
 */
export class MomentumOptimizer extends Optimizer {
  /**
   * @param {Object} [options]
   * @param {number} [options.learningRate=0.01] - Step size
   * @param {number} [options.maxIter=1000] - Maximum iterations
   * @param {number} [options.tol=1e-6] - Convergence tolerance on the gradient norm
   * @param {boolean} [options.verbose=false] - Log progress every 100 iterations
   * @param {number} [options.momentum=0.9] - Momentum coefficient
   */
  constructor(options = {}) {
    super(options);
    this.momentum = options.momentum || 0.9;
  }

  /**
   * Minimize `lossFn` from `x0`.
   * @param {(x: number[]) => number | {loss: number, gradient: number[]|Float64Array} | {value: number, gradient: number[]|Float64Array}} lossFn
   *   - Objective; usually `{loss, gradient}`, finite differences for a number
   * @param {number[]} x0 - Initial parameters
   * @param {Object} [options] - Overrides for this call
   * @param {number} [options.maxIter] - Maximum iterations
   * @param {number} [options.tol] - Gradient-norm tolerance
   * @returns {{x: number[], history: {loss: number[], gradNorm: number[]}}}
   */
  minimize(lossFn, x0, options = {}) {
    const { x, history } = momentumDescent(lossFn, x0, {
      ...this._options(options),
      momentum: this.momentum,
    });
    return { x, history: { loss: history.loss, gradNorm: history.gradNorm } };
  }
}

/**
 * RMSProp as a `tangent/ds`-style optimizer object: `minimize(lossFn, x0)` returns `{x, history}`.
 *
 * New code can call `rmsprop` or `minimize` directly.
 */
export class RMSProp extends Optimizer {
  /**
   * @param {Object} [options]
   * @param {number} [options.learningRate=0.01] - Step size
   * @param {number} [options.maxIter=1000] - Maximum iterations
   * @param {number} [options.tol=1e-6] - Convergence tolerance on the gradient norm
   * @param {boolean} [options.verbose=false] - Log progress every 100 iterations
   * @param {number} [options.decay=0.9] - Decay of the running mean of squared gradients
   * @param {number} [options.epsilon=1e-8] - Added to the denominator
   */
  constructor(options = {}) {
    super(options);
    this.decay = options.decay || 0.9;
    this.epsilon = options.epsilon || 1e-8;
  }

  /**
   * Minimize `lossFn` from `x0`.
   * @param {(x: number[]) => number | {loss: number, gradient: number[]|Float64Array} | {value: number, gradient: number[]|Float64Array}} lossFn
   *   - Objective; usually `{loss, gradient}`, finite differences for a number
   * @param {number[]} x0 - Initial parameters
   * @param {Object} [options] - Overrides for this call
   * @param {number} [options.maxIter] - Maximum iterations
   * @param {number} [options.tol] - Gradient-norm tolerance
   * @returns {{x: number[], history: {loss: number[], gradNorm: number[]}}}
   */
  minimize(lossFn, x0, options = {}) {
    const { x, history } = rmsprop(lossFn, x0, {
      ...this._options(options),
      decay: this.decay,
      epsilon: this.epsilon,
    });
    return { x, history: { loss: history.loss, gradNorm: history.gradNorm } };
  }
}

/**
 * Adam as a `tangent/ds`-style optimizer object: `minimize(lossFn, x0)` returns `{x, history}`.
 *
 * New code can call `adam` or `minimize` directly.
 */
export class AdamOptimizer extends Optimizer {
  /**
   * @param {Object} [options]
   * @param {number} [options.learningRate=0.01] - Step size
   * @param {number} [options.maxIter=1000] - Maximum iterations
   * @param {number} [options.tol=1e-6] - Convergence tolerance on the gradient norm
   * @param {boolean} [options.verbose=false] - Log progress every 100 iterations
   * @param {number} [options.beta1=0.9] - First-moment decay
   * @param {number} [options.beta2=0.999] - Second-moment decay
   * @param {number} [options.epsilon=1e-8] - Added to the denominator
   */
  constructor(options = {}) {
    super(options);
    this.beta1 = options.beta1 || 0.9;
    this.beta2 = options.beta2 || 0.999;
    this.epsilon = options.epsilon || 1e-8;
  }

  /**
   * Minimize `lossFn` from `x0`.
   * @param {(x: number[]) => number | {loss: number, gradient: number[]|Float64Array} | {value: number, gradient: number[]|Float64Array}} lossFn
   *   - Objective; usually `{loss, gradient}`, finite differences for a number
   * @param {number[]} x0 - Initial parameters
   * @param {Object} [options] - Overrides for this call
   * @param {number} [options.maxIter] - Maximum iterations
   * @param {number} [options.tol] - Gradient-norm tolerance
   * @returns {{x: number[], history: {loss: number[], gradNorm: number[]}}}
   */
  minimize(lossFn, x0, options = {}) {
    const { x, history } = adam(lossFn, x0, {
      ...this._options(options),
      beta1: this.beta1,
      beta2: this.beta2,
      epsilon: this.epsilon,
    });
    return { x, history: { loss: history.loss, gradNorm: history.gradNorm } };
  }
}

/**
 * Create a `tangent/ds`-style optimizer by name.
 *
 * @param {'gd'|'gradient_descent'|'sgd'|'momentum'|'rmsprop'|'adam'} name - Case-insensitive;
 *   `'gd'`, `'gradient_descent'` and `'sgd'` all give a `GradientDescent`
 * @param {Object} [options] - The class's constructor options
 * @returns {GradientDescent|MomentumOptimizer|RMSProp|AdamOptimizer}
 * @throws {Error} for an unknown name
 * @example
 * const opt = createOptimizer('adam', { learningRate: 0.1 });
 * opt.minimize((x) => ({ loss: x[0] ** 2, gradient: [2 * x[0]] }), [3]).x; // ≈ [0]
 */
export function createOptimizer(name, options = {}) {
  const optimizers = {
    gd: GradientDescent,
    gradient_descent: GradientDescent,
    sgd: GradientDescent,
    momentum: MomentumOptimizer,
    rmsprop: RMSProp,
    adam: AdamOptimizer,
  };

  const OptimizerClass = optimizers[name.toLowerCase()];
  if (!OptimizerClass) {
    throw new Error(
      `Unknown optimizer: ${name}. Available: ${Object.keys(optimizers).join(', ')}`,
    );
  }

  return new OptimizerClass(options);
}
