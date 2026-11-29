// Type-checked by tests/docs.test.js against types/, through the package's
// own name, as a TypeScript user would import it.
import {
  adamStep, createOptimizer, curveFit, help, leastSquares, lbfgs, minimize, minimizeScalar,
  rootScalar, version,
} from '@tangent.to/opt';

const rosen = (x: number[]) => (1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2;
const r = minimize({ f: rosen, x0: [-1.2, 1], method: 'lbfgs', maxIter: 500, bounds: [[-2, 2], [null, null]] });
const x: number[] = r.x;
const ok: boolean = r.converged;
const lb = lbfgs((p) => ({ value: p[0] ** 2, gradient: [2 * p[0]] }), [3], { tol: 1e-8 });
const loss: number[] = lb.history.loss;

const fit = curveFit({
  model: (t, [a, b]) => a * Math.exp(-b * t),
  x: [0, 1, 2],
  y: [2, 0.7, 0.3],
  p0: [1, 1],
  loss: 'huber',
});
const se: number[] = fit.stdErr;
const ls = leastSquares({ residuals: ([a, b]) => [10 * (b - a * a), 1 - a], x0: [-1.2, 1] });
const cost: number = ls.fx;

const xmin: number = minimizeScalar(Math.cos, { bracket: [2, 4], method: 'golden' }).x;
const root: number = rootScalar(Math.cos, { bracket: [1, 2] }).x;

const params = new Float64Array([3, -2]);
let state = adamStep(params, [6, -4], null, { learningRate: 0.1 });
state = adamStep(params, [5, -3], state, { learningRate: 0.1 });
const steps: number = state.t;

const opt = createOptimizer('adam', { learningRate: 0.1 });
const fromClass: number[] = opt.minimize((p) => ({ loss: p[0] ** 2, gradient: [2 * p[0]] }), [3]).x;

const text: Promise<string> = help('minimize');
const s: string = version;
// @ts-expect-error: 'bfgs' is not one of minimize's methods
minimize({ f: rosen, x0: [0, 0], method: 'bfgs' });
export { x, ok, loss, se, cost, xmin, root, steps, fromClass, text, s };
