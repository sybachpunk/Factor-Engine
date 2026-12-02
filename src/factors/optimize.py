"""Monthly mean-variance optimizer, compiled once and re-solved with new data.

    maximize   expected'w - lambda_risk * risk(w) - lambda_turnover * |w - current|_1
    subject to sum(w) = 1 (or 0 when dollar neutral), |w|_1 <= gross cap,
               |w_i| <= cap_i, and optionally sector weights = target sector weights.

Risk is expressed through factor exposures: with y = B-transpose w and the
factor covariance F = L L-transpose, risk is ||L-transpose y||^2 plus the
diagonal specific term. Passing L (not F) keeps the problem DPP-compliant, so
cvxpy compiles it once and later solves only refresh parameter values.

The universe changes every month, so the problem is sized to ``n_stocks``
slots: a month with fewer stocks fills the rest with empty slots whose cap is
zero. Sector constraints likewise use up to ``n_sectors`` rows.
"""
import time
import warnings
from dataclasses import dataclass

import cvxpy as cp
import numpy as np


@dataclass(frozen=True)
class SolveResult:
    weights: np.ndarray
    elapsed_ms: float      # wall time of problem.solve, including any compilation
    solver_ms: float       # time reported by the solver itself
    status: str
    max_violation: float   # largest constraint violation at the returned point


def psd_sqrt(matrix: np.ndarray) -> np.ndarray:
    """Return L with L @ L.T == matrix, tolerating rank-deficient PSD input."""
    symmetric = (matrix + matrix.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    return eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))


def sector_matrix(labels, n_slots: int, n_sectors: int) -> tuple[np.ndarray, list]:
    """One-hot rows per sector (padded to n_sectors rows and n_slots columns)."""
    names = sorted(set(labels), key=str)
    if len(names) > n_sectors:
        raise ValueError(f"{len(names)} sectors but the optimizer was built for {n_sectors}")
    matrix = np.zeros((n_sectors, n_slots))
    for column, label in enumerate(labels):
        matrix[names.index(label), column] = 1.0
    return matrix, names


class MonthlyOptimizer:
    def __init__(self, n_stocks: int, n_factors: int, lambda_risk: float = 1.0,
                 lambda_turnover: float = 0.001, position_cap: float = 0.05,
                 gross_cap: float = 1.6, dollar_neutral: bool = False, n_sectors: int = 0,
                 solver: str = cp.CLARABEL):
        self.n_stocks, self.n_factors, self.n_sectors = n_stocks, n_factors, n_sectors
        self.position_cap = position_cap
        self.solver = solver
        self.w = cp.Variable(n_stocks, name="weights")
        self.y = cp.Variable(n_factors, name="factor_exposure")
        self.expected = cp.Parameter(n_stocks, name="expected")
        self.exposures = cp.Parameter((n_stocks, n_factors), name="exposures")
        self.factor_cov_sqrt = cp.Parameter((n_factors, n_factors), name="factor_cov_sqrt")
        self.specific_variance = cp.Parameter(n_stocks, nonneg=True, name="specific_variance")
        self.current = cp.Parameter(n_stocks, name="current")
        self.caps = cp.Parameter(n_stocks, nonneg=True, name="caps")

        risk = (cp.sum_squares(self.factor_cov_sqrt.T @ self.y)
                + cp.sum(cp.multiply(self.specific_variance, cp.square(self.w))))
        objective = cp.Maximize(
            self.expected @ self.w
            - lambda_risk * risk
            - lambda_turnover * cp.norm1(self.w - self.current)
        )
        self.constraints = [
            self.y == self.exposures.T @ self.w,
            cp.norm1(self.w) <= gross_cap,
            cp.abs(self.w) <= self.caps,
            cp.sum(self.w) == (0.0 if dollar_neutral else 1.0),
        ]
        if n_sectors:
            self.sectors = cp.Parameter((n_sectors, n_stocks), name="sectors")
            self.sector_target = cp.Parameter(n_sectors, name="sector_target")
            self.constraints.append(self.sectors @ self.w == self.sector_target)
        self.problem = cp.Problem(objective, self.constraints)

    def _pad(self, values, fill: float, shape_tail=()) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        padded = np.full((self.n_stocks,) + shape_tail, fill, dtype=float)
        padded[: len(values)] = values
        return padded

    def solve(self, expected, exposures, factor_cov, specific_variance, current,
              caps=None, sectors=None, sector_benchmark=None) -> SolveResult:
        """Solve for the first len(expected) slots; the rest are held at zero.

        caps:             per-stock limits on |w| (default: position_cap for every stock)
        sectors:          one sector label per stock; requires n_sectors > 0
        sector_benchmark: weights whose sector totals w must match (default: zero,
                          i.e. sector-neutral long-short when dollar neutral)
        Returns weights for the active stocks only.
        """
        n_active = len(expected)
        if n_active > self.n_stocks:
            raise ValueError(f"{n_active} stocks but the optimizer has {self.n_stocks} slots")
        caps = np.full(n_active, self.position_cap) if caps is None else np.asarray(caps, float)
        self.expected.value = self._pad(expected, 0.0)
        self.exposures.value = self._pad(exposures, 0.0, (self.n_factors,))
        self.factor_cov_sqrt.value = psd_sqrt(np.asarray(factor_cov, dtype=float))
        self.specific_variance.value = self._pad(specific_variance, 1.0)
        self.current.value = self._pad(current, 0.0)
        self.caps.value = self._pad(caps, 0.0)
        if self.n_sectors:
            if sectors is None:
                raise ValueError("This optimizer was built with sector constraints; pass sectors")
            matrix, _ = sector_matrix(list(sectors), self.n_stocks, self.n_sectors)
            benchmark = (np.zeros(n_active) if sector_benchmark is None
                         else np.asarray(sector_benchmark, dtype=float))
            self.sectors.value = matrix
            self.sector_target.value = matrix @ self._pad(benchmark, 0.0)

        start = time.perf_counter()
        self.problem.solve(solver=self.solver, warm_start=True)
        elapsed_ms = (time.perf_counter() - start) * 1000

        status = self.problem.status
        if self.w.value is None or status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            raise RuntimeError(f"Optimizer failed with status {status!r}")
        if status == cp.OPTIMAL_INACCURATE:
            warnings.warn("Optimizer returned an inaccurate solution", RuntimeWarning)

        solver_time = self.problem.solver_stats.solve_time
        max_violation = max(float(np.max(c.violation())) for c in self.constraints)
        return SolveResult(
            weights=self.w.value[:n_active].copy(),
            elapsed_ms=elapsed_ms,
            solver_ms=float(solver_time) * 1000 if solver_time is not None else float("nan"),
            status=status,
            max_violation=max_violation,
        )


def benchmark_risk_forms(expected, exposures, factor_cov, specific_variance, repeats: int = 3,
                         lambda_risk: float = 1.0, position_cap: float = 0.05,
                         gross_cap: float = 1.6) -> dict:
    """Time the factor-form, parametrized problem against the textbook full-covariance form.

    Textbook: quad_form(w, Sigma) with the N x N covariance, rebuilt every month.
    Factor form: this module's MonthlyOptimizer, compiled once.
    Both solve the same problem; the weights are compared to confirm it.
    """
    n, k = exposures.shape
    covariance = exposures @ factor_cov @ exposures.T + np.diag(specific_variance)
    covariance = (covariance + covariance.T) / 2

    textbook_ms, textbook_solver_ms, textbook_w = [], [], None
    for _ in range(repeats):
        start = time.perf_counter()
        w = cp.Variable(n)
        problem = cp.Problem(
            cp.Maximize(expected @ w - lambda_risk * cp.quad_form(w, cp.psd_wrap(covariance))),
            [cp.sum(w) == 1, cp.norm1(w) <= gross_cap, cp.abs(w) <= position_cap])
        problem.solve(solver=cp.CLARABEL)
        textbook_ms.append((time.perf_counter() - start) * 1000)
        textbook_solver_ms.append(problem.solver_stats.solve_time * 1000)
        textbook_w = w.value

    optimizer = MonthlyOptimizer(n, k, lambda_risk=lambda_risk, lambda_turnover=0.0,
                                 position_cap=position_cap, gross_cap=gross_cap)
    factor_ms, factor_solver_ms, factor_w = [], [], None
    for _ in range(repeats):
        result = optimizer.solve(expected, exposures, factor_cov, specific_variance, np.zeros(n))
        factor_ms.append(result.elapsed_ms)
        factor_solver_ms.append(result.solver_ms)
        factor_w = result.weights
    steady = float(np.median(factor_ms[1:])) if repeats > 1 else factor_ms[0]
    textbook_solver = float(np.median(textbook_solver_ms))
    factor_solver = float(np.median(factor_solver_ms))
    return {
        "n_stocks": n, "n_factors": k,
        "covariance_entries": n * (n + 1) // 2,
        "factor_parameters": n * k + k * (k + 1) // 2 + n,
        # Wall time per month. The textbook form is rebuilt each month, so its
        # time includes cvxpy compilation; the factor form is compiled once.
        "textbook_ms": float(np.median(textbook_ms)),
        "factor_first_ms": factor_ms[0],
        "factor_steady_ms": steady,
        "speedup": float(np.median(textbook_ms)) / steady,
        # Solver time only: isolates the effect of the risk representation.
        "textbook_solver_ms": textbook_solver,
        "factor_solver_ms": factor_solver,
        "solver_speedup": textbook_solver / factor_solver,
        "max_weight_difference": float(np.max(np.abs(textbook_w - factor_w))),
    }
