/**
 * Gradient-based minimizers: gradient descent, momentum, RMSProp, Adam.
 *
 * Moved from tangent/ds (ds.core.optimize). The update rules themselves are
 * in steps.js, exported one step at a time for loops this file cannot run
 * (a mini-batch training loop owns its own sampling); the drivers here wrap
 * them in the shared descent loop. All methods share the evaluator contract
 * from evaluate.js, so objectives may be (x) => number with an optional
 * separate gradient, or the combined (x) => {loss, gradient} form.
 */

import { makeEvaluator } from './evaluate.js';
import { adamStep, gradientStep, momentumStep, rmspropStep } from './steps.js';

function gradNorm(gradient) {
  let sum = 0;
  for (let i = 0; i < gradient.length; i++) {
    sum += gradient[i] * gradient[i];
  }
  return Math.sqrt(sum);
}

/**
 * Find a step size along the negative gradient by backtracking until the Armijo condition holds.
 *
 * Starts at step 1 and multiplies it by 0.8 until
 * `f(x - t * g) <= f(x) - 0.3 * t * |g|^2`, trying 20 steps; returns 0.8^20
 * if none passes.
 *
 * @param {(x: number[]) => {loss: number}} evaluate - Objective, as `{loss}`
 * @param {number[]} x - Current point
 * @param {ArrayLike<number>} gradient - Gradient at x
 * @param {number} currentLoss - Loss at x
 * @returns {number} Step size
 */
export function backtrackingLineSearch(evaluate, x, gradient, currentLoss) {
  const alpha = 0.3; // Armijo condition constant
  const beta = 0.8; // Reduction factor
  let t = 1.0;

  let gradNormSq = 0;
  for (let i = 0; i < gradient.length; i++) {
    gradNormSq += gradient[i] * gradient[i];
  }

  for (let i = 0; i < 20; i++) {
    const xNew = x.map((xi, j) => xi - t * gradient[j]);
    const { loss: newLoss } = evaluate(xNew);
    if (newLoss <= currentLoss - alpha * t * gradNormSq) {
      return t;
    }
    t *= beta;
  }

  return t;
}

/**
 * Shared descent loop.
 *
 * @param {Object} spec
 * @param {Function} spec.step - (x, gradient, state, lr) => state; one update
 *   rule from steps.js, moving x in place
 * @param {boolean} [spec.trackLearningRate] - Record per-iteration step sizes
 * @param {Function} f - Objective
 * @param {Array<number>} x0 - Initial parameters
 * @param {Object} options
 * @returns {Object} {x, fx, iterations, converged, history}
 */
function descend(spec, f, x0, options = {}) {
  const learningRate = options.learningRate ?? 0.01;
  const maxIter = options.maxIter ?? 1000;
  const tol = options.tol ?? 1e-6;
  const verbose = options.verbose ?? false;
  const lineSearch = options.lineSearch ?? false;

  const evaluateRaw = makeEvaluator(f, options.grad, options);
  let nfev = 0;
  const evaluate = (xx) => {
    nfev++;
    return evaluateRaw(xx);
  };

  const x = [...x0];
  let state = null;

  const history = { loss: [], gradNorm: [] };
  if (spec.trackLearningRate) {
    history.learningRate = [];
  }

  let converged = false;
  let iteration = 0;
  let lastLoss = NaN;

  for (; iteration < maxIter; iteration++) {
    const { loss, gradient } = evaluate(x);
    lastLoss = loss;

    history.loss.push(loss);
    const norm = gradNorm(gradient);
    history.gradNorm.push(norm);

    if (norm < tol) {
      converged = true;
      if (verbose) {
        console.log(`Converged at iteration ${iteration}, loss: ${loss.toFixed(6)}`);
      }
      break;
    }

    let lr = learningRate;
    if (lineSearch && spec.trackLearningRate) {
      lr = backtrackingLineSearch(evaluate, x, gradient, loss);
    }
    if (spec.trackLearningRate) {
      history.learningRate.push(lr);
    }

    state = spec.step(x, gradient, state, lr);

    if (verbose && iteration % 100 === 0) {
      console.log(`Iter ${iteration}: loss=${loss.toFixed(6)}, grad_norm=${norm.toFixed(6)}`);
    }
  }

  const fx = converged ? lastLoss : evaluate(x).loss;

  return { x, fx, iterations: iteration, nfev, converged, success: converged, history };
}

/**
 * Minimize a function by plain gradient descent, with optional backtracking line search.
 *
 * @param {(x: number[]) => number | {loss: number, gradient: number[]|Float64Array} | {value: number, gradient: number[]|Float64Array}} f
 *   - Objective: a number, or with its gradient as `{loss, gradient}` or
 *   `{value, gradient}`
 * @param {number[]} x0 - Initial parameters
 * @param {Object} [options]
 * @param {(x: number[]) => number[]} [options.grad] - Gradient when `f` returns
 *   a number; central differences otherwise
 * @param {number} [options.learningRate=0.01] - Step size
 * @param {number} [options.maxIter=1000] - Maximum iterations
 * @param {number} [options.tol=1e-6] - Convergence tolerance on the gradient norm
 * @param {boolean} [options.lineSearch=false] - Backtracking (Armijo) line search
 *   in place of the fixed learning rate
 * @param {number} [options.h=1e-6] - Finite-difference step, without a gradient
 * @param {boolean} [options.verbose=false] - Log progress every 100 iterations
 * @returns {{x: number[], fx: number, iterations: number, nfev: number, converged: boolean, success: boolean, history: {loss: number[], gradNorm: number[], learningRate: number[]}}}
 *   `history.learningRate` holds the step size used at each iteration
 */
export function gradientDescent(f, x0, options = {}) {
  return descend(
    {
      step: (x, gradient, state, lr) => gradientStep(x, gradient, state, { learningRate: lr }),
      trackLearningRate: true,
    },
    f,
    x0,
    options,
  );
}

/**
 * Minimize a function by gradient descent with momentum.
 *
 * @param {(x: number[]) => number | {loss: number, gradient: number[]|Float64Array} | {value: number, gradient: number[]|Float64Array}} f
 *   - Objective: a number, or with its gradient as `{loss, gradient}` or
 *   `{value, gradient}`
 * @param {number[]} x0 - Initial parameters
 * @param {Object} [options]
 * @param {(x: number[]) => number[]} [options.grad] - Gradient when `f` returns
 *   a number; central differences otherwise
 * @param {number} [options.learningRate=0.01] - Step size
 * @param {number} [options.maxIter=1000] - Maximum iterations
 * @param {number} [options.tol=1e-6] - Convergence tolerance on the gradient norm
 * @param {number} [options.momentum=0.9] - Momentum coefficient
 * @param {number} [options.h=1e-6] - Finite-difference step, without a gradient
 * @param {boolean} [options.verbose=false] - Log progress every 100 iterations
 * @returns {{x: number[], fx: number, iterations: number, nfev: number, converged: boolean, success: boolean, history: {loss: number[], gradNorm: number[]}}}
 */
export function momentumDescent(f, x0, options = {}) {
  const momentum = options.momentum ?? 0.9;
  return descend(
    {
      step: (x, gradient, state, lr) =>
        momentumStep(x, gradient, state, { learningRate: lr, momentum }),
    },
    f,
    x0,
    options,
  );
}

/**
 * Minimize a function with RMSProp.
 *
 * @param {(x: number[]) => number | {loss: number, gradient: number[]|Float64Array} | {value: number, gradient: number[]|Float64Array}} f
 *   - Objective: a number, or with its gradient as `{loss, gradient}` or
 *   `{value, gradient}`
 * @param {number[]} x0 - Initial parameters
 * @param {Object} [options]
 * @param {(x: number[]) => number[]} [options.grad] - Gradient when `f` returns
 *   a number; central differences otherwise
 * @param {number} [options.learningRate=0.01] - Step size
 * @param {number} [options.maxIter=1000] - Maximum iterations
 * @param {number} [options.tol=1e-6] - Convergence tolerance on the gradient norm
 * @param {number} [options.decay=0.9] - Decay of the running mean of squared gradients
 * @param {number} [options.epsilon=1e-8] - Added to the denominator
 * @param {number} [options.h=1e-6] - Finite-difference step, without a gradient
 * @param {boolean} [options.verbose=false] - Log progress every 100 iterations
 * @returns {{x: number[], fx: number, iterations: number, nfev: number, converged: boolean, success: boolean, history: {loss: number[], gradNorm: number[]}}}
 */
export function rmsprop(f, x0, options = {}) {
  const decay = options.decay ?? 0.9;
  const epsilon = options.epsilon ?? 1e-8;
  return descend(
    {
      step: (x, gradient, state, lr) =>
        rmspropStep(x, gradient, state, { learningRate: lr, decay, epsilon }),
    },
    f,
    x0,
    options,
  );
}

/**
 * Minimize a function with Adam (adaptive moment estimation).
 *
 * @param {(x: number[]) => number | {loss: number, gradient: number[]|Float64Array} | {value: number, gradient: number[]|Float64Array}} f
 *   - Objective: a number, or with its gradient as `{loss, gradient}` or
 *   `{value, gradient}`
 * @param {number[]} x0 - Initial parameters
 * @param {Object} [options]
 * @param {(x: number[]) => number[]} [options.grad] - Gradient when `f` returns
 *   a number; central differences otherwise
 * @param {number} [options.learningRate=0.01] - Step size
 * @param {number} [options.maxIter=1000] - Maximum iterations
 * @param {number} [options.tol=1e-6] - Convergence tolerance on the gradient norm
 * @param {number} [options.beta1=0.9] - First-moment decay
 * @param {number} [options.beta2=0.999] - Second-moment decay
 * @param {number} [options.epsilon=1e-8] - Added to the denominator
 * @param {number} [options.h=1e-6] - Finite-difference step, without a gradient
 * @param {boolean} [options.verbose=false] - Log progress every 100 iterations
 * @returns {{x: number[], fx: number, iterations: number, nfev: number, converged: boolean, success: boolean, history: {loss: number[], gradNorm: number[]}}}
 */
export function adam(f, x0, options = {}) {
  const beta1 = options.beta1 ?? 0.9;
  const beta2 = options.beta2 ?? 0.999;
  const epsilon = options.epsilon ?? 1e-8;
  return descend(
    {
      step: (x, gradient, state, lr) =>
        adamStep(x, gradient, state, { learningRate: lr, beta1, beta2, epsilon }),
    },
    f,
    x0,
    options,
  );
}
