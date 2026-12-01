import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass


@dataclass
class LARResult:
    """Holds the results of a LAR computation."""

    lar: float
    area_model: float
    area_oracle: float
    N: int
    B: int
    event_rate: float
    lift_model: pd.DataFrame
    lift_oracle: pd.DataFrame


class LiftAreaRatio:
    """
    Lift Area Ratio (LAR) — a population-independent measure of model
    discrimination power, defined as:

        LAR = Area under model lift curve / Area under oracle lift curve

    Where:
        - Oracle  = perfect model (all bads ranked first)
        - Random  = flat line at err = 1
        - LAR = 0 → model has no skill (= random)
        - LAR = 1 → model is perfect (= oracle)

    Parameters
    ----------
    n_percentiles : int
        Number of quantile bins (default: 100).

    Example
    -------
    >>> lar = LiftAreaRatio()
    >>> result = lar.fit(scores, labels)
    >>> print(result.lar)
    >>> lar.plot(result)
    """

    def __init__(self, n_percentiles: int = 100):
        if (
            not isinstance(n_percentiles, int)
            or isinstance(n_percentiles, bool)
            or n_percentiles < 2
        ):
            raise ValueError("n_percentiles must be an integer >= 2.")
        self.n_percentiles = n_percentiles

    def fit(self, scores, labels) -> LARResult:
        """
        Compute LAR given scores and binary labels.

        Parameters
        ----------
        scores : array-like  — model risk scores (higher = riskier)
        labels : array-like  — binary labels (1 = bad, 0 = good)

        Returns
        -------
        LARResult dataclass
        """
        scores, labels = self._validate_inputs(scores, labels)
        N = len(scores)
        B = int(labels.sum())
        ER = B / N

        df = pd.DataFrame(
            {"scores": scores.astype(float), "labels": labels.astype(int), "obs": 1}
        )

        # --- bin into percentiles ---
        cuts, bin_edges = pd.qcut(
            df["scores"], self.n_percentiles, retbins=True, duplicates="drop"
        )
        actual_bins = len(bin_edges) - 1
        if actual_bins != self.n_percentiles:
            warnings.warn(
                f"Duplicate edges detected — using {actual_bins} bins "
                f"instead of {self.n_percentiles}."
            )
        if actual_bins == 0:
            # All scores are identical: assign all observations to a single bin.
            df["bin"] = 0
        else:
            df["bin"] = cuts

        # --- model lift (real scores) ---
        lift_model = self._compute_lift(df, N, ER)

        # --- oracle lift (all positives ranked first, independent of model scores) ---
        # Assign artificial scores: top B positions = positives, rest = negatives
        oracle_scores = pd.Series(np.arange(N, 0, -1, dtype=float))
        oracle_target = pd.Series([1] * B + [0] * (N - B), dtype=int)
        df_oracle = pd.DataFrame(
            {"scores": oracle_scores, "labels": oracle_target, "obs": 1}
        )
        df_oracle["bin"] = pd.qcut(
            df_oracle["scores"], self.n_percentiles, duplicates="drop"
        )
        lift_oracle = self._compute_lift(df_oracle, N, ER)

        # --- compute the area under ERR curve ---
        area_model = self._trapezoid_area(lift_model)
        area_oracle = self._trapezoid_area(lift_oracle)
        lar = round(area_model / area_oracle, 4)

        return LARResult(
            lar=lar,
            area_model=round(area_model, 4),
            area_oracle=round(area_oracle, 4),
            N=N,
            B=B,
            event_rate=round(ER, 4),
            lift_model=lift_model,
            lift_oracle=lift_oracle,
        )

    def plot(
        self,
        result: LARResult,
        title: str = "Lift Area Ratio",
        figsize: tuple[int, int] = (9, 5),
        save: bool = False,
        file_name: str = "",
        show: bool = True,
    ) -> None:
        """
        Plot oracle, model, and random lift curves with shaded areas.

        Parameters
        ----------
        result      : LARResult from .fit()
        title       : plot title
        figsize     : figure size
        save        : store plot
        file_name   : file name (required when save=True)
        show        : whether to call plt.show()
        """
        if save and not file_name:
            raise ValueError("file_name must be provided when save=True.")

        _COLOR_ORACLE = "#A0F2EA"
        _COLOR_ORACLE_LINE = "#71A39F"
        _COLOR_MODEL = "#2c6fad"
        _COLOR_MODEL_LINE = "#3362C4"
        
        fig, ax = plt.subplots(figsize=figsize)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

        pct_o = result.lift_oracle.percentile
        pct_m = result.lift_model.percentile
        eer_o = result.lift_oracle.err
        eer_m = result.lift_model.err

        # shaded areas
        ax.fill_between(
            pct_o, 1, eer_o, alpha=0.15, color=_COLOR_ORACLE, label="_nolegend_"
        )
        ax.fill_between(
            pct_m, 1, eer_m, alpha=0.30, color=_COLOR_MODEL, label="_nolegend_"
        )

        # annotate O and A
        ax.text(
            pct_o.iloc[len(pct_o) // 4],
            eer_o.iloc[len(eer_o) // 4] * 0.6,
            "O",
            fontsize=20,
            color=_COLOR_ORACLE_LINE,
            alpha=0.6,
            ha="center",
        )
        ax.text(
            pct_m.iloc[len(pct_m) // 3],
            eer_m.iloc[len(eer_m) // 3] * 0.55,
            "A",
            fontsize=20,
            color=_COLOR_MODEL_LINE,
            alpha=0.9,
            ha="center",
        )

        # lines
        ax.plot(
            pct_o,
            eer_o,
            color=_COLOR_ORACLE_LINE,
            linewidth=2,
            label=f"Oracle (area={result.area_oracle})",
        )
        ax.plot(
            pct_m,
            eer_m,
            color=_COLOR_MODEL_LINE,
            linewidth=2,
            label=f"Model  (area={result.area_model})",
        )
        ax.axhline(
            1, color="red", linewidth=1.0, linestyle="--", label="Random (err=1)"
        )

        # labels & formatting
        ax.set_xlabel("Percentile (%)", color="black")
        ax.set_ylabel("Event Rate Ratio (err)", color="black")
        ax.set_title(
            f"{title}\nLAR = A/O = {result.lar}  |  "
            f"N={result.N}, B={result.B}, ER={result.event_rate:.1%}",
            color="black",
            fontsize=11,
        )
        ax.tick_params(colors="black")
        ax.legend(
            facecolor="white",
            labelcolor="black",
            fontsize=9,
            framealpha=1,
            edgecolor="black",
        )
        for spine in ax.spines.values():
            spine.set_edgecolor("black")

        plt.tight_layout()
        if save:
            plt.savefig(
                file_name,
                dpi=150,
                bbox_inches="tight",
                facecolor="white",
            )
        if show:
            plt.show()
        else:
            plt.close(fig)

    def summary(self, result: LARResult) -> None:
        """Print a readable summary of the LAR result."""
        print("=" * 45)
        print("  Lift Area Ratio — Summary")
        print("=" * 45)
        print(f"  N (observations) : {result.N}")
        print(f"  B (positives)    : {result.B}")
        print(f"  Event rate (ER)  : {result.event_rate:.2%}")
        print(f"  Max err (oracle) : {1/result.event_rate:.2f}")
        print("-" * 45)
        print(f"  Area model       : {result.area_model}")
        print(f"  Area oracle      : {result.area_oracle}")
        print(f"  LAR  = A / O     : {result.lar}")
        print("-" * 45)
        print(
            f"  Interpretation   : model achieves "
            f"{result.lar*100:.1f}% of perfect discrimination"
        )
        print("=" * 45)

    @staticmethod
    def _validate_inputs(scores, labels) -> tuple[pd.Series, pd.Series]:
        scores = (
            scores.reset_index(drop=True)
            if isinstance(scores, pd.Series)
            else pd.Series(scores)
        )
        labels = (
            labels.reset_index(drop=True)
            if isinstance(labels, pd.Series)
            else pd.Series(labels)
        )

        if len(scores) != len(labels):
            raise ValueError(
                f"scores and labels must have the same length "
                f"(got {len(scores)} and {len(labels)})."
            )
        if len(scores) == 0:
            raise ValueError("scores and labels must not be empty.")
        if scores.isna().any() or labels.isna().any():
            raise ValueError("scores and labels must not contain NaN values.")

        try:
            scores_float = scores.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError("scores must be numeric.") from exc
        if not np.isfinite(scores_float).all():
            raise ValueError("scores must contain only finite values.")

        unique_labels = set(labels.unique())
        if not unique_labels.issubset({0, 1}):
            raise ValueError(
                f"labels must be binary ({{0, 1}}), got {sorted(unique_labels, key=str)}."
            )

        labels_int = labels.astype(int)
        n_pos = int(labels_int.sum())
        if n_pos == 0 or n_pos == len(labels_int):
            raise ValueError(
                "labels must contain both positive (1) and negative (0) examples."
            )

        return scores_float, labels_int

    @staticmethod
    def _compute_lift(df: pd.DataFrame, N: int, ER: float) -> pd.DataFrame:
        """Sort by scores descending, compute cumulative err at each quantile bin."""
        dt = df.sort_values("scores", ascending=False).copy()
        dt["cum_bads"] = dt["labels"].cumsum()
        dt["cum_obs"] = dt["obs"].cumsum()
        dt["percentile"] = (dt["cum_obs"] / N * 100).round(2)
        dt["er"] = (dt["cum_bads"] / dt["cum_obs"]).round(4)
        dt["err"] = (dt["er"] / ER).round(4)

        # downsample to bin-level (keep last row per quantile bin)
        dt = dt.groupby("bin", observed=True, sort=False).last().reset_index(drop=True)

        # prepend origin
        first_err = dt["err"].iloc[0]
        origin = pd.DataFrame({"percentile": [0.0], "er": [ER], "err": [first_err]})
        dt = pd.concat([origin, dt[["percentile", "er", "err"]]], ignore_index=True)

        return dt

    @staticmethod
    def _trapezoid_area(lift: pd.DataFrame) -> float:
        """Area between lift curve and random line (err=1) using trapezoid rule."""
        pct = lift["percentile"].values
        err = lift["err"].values - 1  # subtract random baseline
        return float(np.trapezoid(err, pct))
