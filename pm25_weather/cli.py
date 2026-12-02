"""CLI for PM2.5-weather ML pipeline (`pm25 backfill | train | drift | plots | predict`)."""
from __future__ import annotations

import logging
from pathlib import Path

import typer

from . import __version__
from .config import DEFAULT_DATA_DIR, DEFAULT_MODELS_DIR, DEFAULT_REPORTS_DIR, HORIZONS

app = typer.Typer(
    help="Multi-horizon PM2.5 forecasting & seasonal drift monitoring, powered by crawlkit.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode=None,
)


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if not verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)


@app.command("version")
def version_cmd() -> None:
    typer.echo(f"pm25-weather {__version__}")


@app.command("backfill")
def backfill_cmd(
    start: str = typer.Option("2023-01-01", help="Start date YYYY-MM-DD."),
    end: str = typer.Option(None, help="End date YYYY-MM-DD (default: today - 5 days)."),
    data_dir: Path = typer.Option(DEFAULT_DATA_DIR, "--data-dir", "-d"),
    verbose: bool = typer.Option(False, "-v"),
) -> None:
    """Backfill historical air-quality & weather Parquet using the crawlkit adapters."""
    from .backfill import backfill_all

    _setup_logging(verbose)
    out = backfill_all(start_date=start, end_date=end, data_dir=data_dir)
    for name, path in out.items():
        typer.echo(f"wrote {name:<12} -> {path}")


@app.command("train")
def train_cmd(
    data_dir: Path = typer.Option(DEFAULT_DATA_DIR, "--data-dir", "-d"),
    models_dir: Path = typer.Option(DEFAULT_MODELS_DIR, "--models-dir", "-m"),
    reports_dir: Path = typer.Option(DEFAULT_REPORTS_DIR, "--reports-dir", "-r"),
    folds: int = typer.Option(6, help="Number of purged walk-forward folds."),
    val_days: int = typer.Option(60, help="Validation window length in days per fold."),
    verbose: bool = typer.Option(False, "-v"),
) -> None:
    """Run purged walk-forward CV, benchmark baselines, and fit final LightGBM models."""
    from .train import train_all

    _setup_logging(verbose)
    res = train_all(
        data_dir=data_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        horizons=HORIZONS,
        n_folds=folds,
        val_days=val_days,
    )
    for h, hr in res["horizons"].items():
        p = hr["overall"]["persistence"]["mae"]
        l_m = hr["overall"]["lightgbm"]
        typer.echo(
            f"+{h:>2}h  Persistence MAE={p:.2f}  LightGBM MAE={l_m['mae']:.2f}  "
            f"R2={l_m['r2']:.3f}  SpikeF1={l_m['usg_f1']:.3f}  "
            f"Cov80={100 * l_m['interval_coverage_80']:.1f}%"
        )
    typer.echo(f"reports -> {reports_dir / 'evaluation.md'}")


@app.command("drift")
def drift_cmd(
    data_dir: Path = typer.Option(DEFAULT_DATA_DIR, "--data-dir", "-d"),
    reports_dir: Path = typer.Option(DEFAULT_REPORTS_DIR, "--reports-dir", "-r"),
    horizon: int = typer.Option(24, help="Horizon for cross-season concept drift test."),
) -> None:
    """Compute seasonal PSI & cross-season concept drift report for Hanoi."""
    from .drift import run_drift_analysis

    _setup_logging(False)
    rep = run_drift_analysis(data_dir=data_dir, reports_dir=reports_dir, horizon=horizon)
    cs = rep.get("cross_season_experiment")
    if cs:
        typer.echo(
            f"Hanoi Winter Holdout (+{horizon}h): "
            f"Wet-only MAE={cs['wet_only_model']['mae']:.2f} vs "
            f"Multi-season MAE={cs['all_seasons_model']['mae']:.2f}"
        )
    typer.echo(f"report -> {reports_dir / 'drift.md'}")


@app.command("plots")
def plots_cmd(
    data_dir: Path = typer.Option(DEFAULT_DATA_DIR, "--data-dir", "-d"),
    reports_dir: Path = typer.Option(DEFAULT_REPORTS_DIR, "--reports-dir", "-r"),
) -> None:
    """Generate evaluation and drift figures into reports/figures/."""
    from .plots import generate_all_plots

    for p in generate_all_plots(data_dir=data_dir, reports_dir=reports_dir):
        typer.echo(f"figure -> {p}")


@app.command("predict")
def predict_cmd(
    data_dir: Path = DEFAULT_DATA_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    alert: bool = typer.Option(False, "--alert", help="Send Telegram alert if PM2.5 >= 55.5."),
) -> None:
    """Generate live +6h/+12h/+24h PM2.5 forecasts for Hanoi, HCMC, and Da Nang."""
    from .predict import predict_latest

    _setup_logging(False)
    rows = predict_latest(
        data_dir=data_dir, models_dir=models_dir, reports_dir=reports_dir, alert=alert
    )
    typer.echo(
        f"{'City':<9} {'Horizon':>7}  {'Target Time':<19}  {'Now':>5}  "
        f"{'Pred':>5}  {'P10–P90':<11}  {'OpenMeteo':>9}  {'EPA'}"
    )
    for r in rows:
        om = f"{r['openmeteo_pm2_5']:.1f}" if r["openmeteo_pm2_5"] is not None else "—"
        band = f"{r['p10']:.1f}–{r['p90']:.1f}"
        typer.echo(
            f"{r['city_label']:<9} +{r['horizon_h']:>5}h  {r['target_ts']:<19}  "
            f"{r['current_pm2_5']:>5.1f}  {r['pred_pm2_5']:>5.1f}  {band:<11}  "
            f"{om:>9}  {r['epa_level']}"
        )


if __name__ == "__main__":
    app()
